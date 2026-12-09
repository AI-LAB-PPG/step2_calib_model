#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
4_train_calib_classifier.py
calibration 90초 feature 4개로 good / bad calibration 분류기를 학습하고, 사람 단위로 검증한다.

feature (beat / chunk Absolute 라벨 모두에서 '유효'였던 4개)
  FO_SP_s__mean  : 상승 시간(FO->SP) 90초 평균        (good이 큼)
  Amp_SP__mean   : 맥파 진폭 90초 평균                 (good이 큼)
  FO_SP_s__cv    : 상승 시간의 90초 동안 흔들림 (cv)   (bad가 큼)
  SP_DN_s__cv    : SP->DN 시간의 90초 동안 흔들림 (cv) (bad가 큼)

모델 (모두 같은 방식으로 검증해서 비교)
  majority : 전부 bad라고 찍기 (바닥선)
  single   : feature 1개(--single_feature)만 쓴 로지스틱
  score2   : 모양 점수(mean 2개) + 흔들림 점수(cv 2개) 두 개로 줄인 로지스틱
  logreg   : 4개 feature 로지스틱 (L2 규제, class_weight=balanced)  <- 최종 모델
  전처리: 결측은 학습 데이터 중앙값으로 채움 -> 표준화. 규제 강도 C는 학습 데이터 안에서 다시 사람 단위 CV로 고름.

검증: Leave-One-Person-Out (사람 한 명의 calibration 전부를 빼고 학습 -> 그 사람으로 테스트, 사람 수만큼 반복)
  같은 사람이 학습/테스트에 동시에 들어가면 성능이 부풀려지기 때문.
  주의: 4개 feature는 같은 데이터로 골랐으므로 여기 나오는 성능은 실제보다 약간 좋게 나올 수 있다.

threshold (p_good >= threshold -> good)
  --threshold_mode balanced   : balanced accuracy 최대 (기본)
                   catch_bad  : bad 검출률 >= --target 을 만족하는 가장 낮은 threshold (bad 걸러서 재측정 요청용)
                   trust_good : good 정밀도 >= --target 을 만족하는 가장 낮은 threshold (good 판정을 믿고 쓰는 용도)
  --threshold 0.6 처럼 직접 줄 수도 있음. 어느 쪽이든 threshold_table.csv 에서 다른 값의 성능을 볼 수 있다.

입력
  --labels_csv  : subject, calib_base, 라벨 컬럼(--label_col, good/bad 이외 값은 제외)
  feature는 둘 중 하나
    --features_csv          : 1123_calib_feature_goodbad.py 가 만든 calib_features.csv (같은 계산 코드)
    --segments_data_root + --test_module : 여기서 raw/baseN.csv 로 직접 계산

출력 (--outdir)
  calib_classifier.joblib   : 최종 모델 (predict_calib.py 가 읽음)
  cv_predictions.csv        : calibration별 검증 예측 (모델별 p_good)
  metrics.csv               : 모델별 AUC(+사람 bootstrap 95% CI), balanced acc, bad 검출률, good 정밀도/재현율
  threshold_table.csv       : 최종 모델의 threshold별 성능
  plots/roc.png, plots/coefficients.png, plots/scores.png, plots/threshold_curves.png

실행 예시
  python train_calib_classifier.py ^
      --labels_csv 1123_cali_label_outputs_only_part1/chunk_only_abs/TTA/calib_labels.csv --label_col final_label ^
      --features_csv 1123_feature_screen_absolute_chunk_tta/calib_features.csv ^
      --test_module test_code_v1.py --outdir 1123_calib_classifier_chunk
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_features as cf  # noqa: E402

DEFAULT_FEATURES = ["FO_SP_s__mean", "FO_SP_s__cv", "SP_DN_s__cv", "Amp_SP__mean"]
FEATURE_NAME_KO = {
    "FO_SP_s__mean": "상승 시간 평균",
    "Amp_SP__mean": "진폭 관련",
    "FO_SP_s__cv": "상승 시간 흔들림(cv)",
    "SP_DN_s__cv": "SP->DN 시간 흔들림(cv)",
}
MODEL_ORDER = ["majority", "single", "score2", "logreg"]
COLORS = {"logreg": "#2a78d6", "single": "#eb6834", "score2": "#1baf7a"}
C_GOOD, C_BAD = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


# ============================================================
# 데이터
# ============================================================

def load_data(args) -> pd.DataFrame:
    lab = pd.read_csv(args.labels_csv, encoding="utf-8-sig")
    miss = [c for c in ("subject", "calib_base", args.label_col) if c not in lab.columns]
    if miss:
        raise ValueError(f"{args.labels_csv} 에 {miss} 컬럼이 없습니다. 있는 컬럼: {list(lab.columns)}")
    lab["person_id"] = lab["subject"].astype(str).str.split("_").str[:2].str.join("_")
    lab["label"] = lab[args.label_col].astype(str).str.strip().str.lower()
    lab = lab[lab["label"].isin(["good", "bad"])].drop_duplicates(["subject", "calib_base"])
    lab = lab[["subject", "person_id", "calib_base", "label"]].reset_index(drop=True)

    if args.features_csv:
        fe = pd.read_csv(args.features_csv, encoding="utf-8-sig")
        miss = [c for c in ["subject", "calib_base"] + args.features if c not in fe.columns]
        if miss:
            raise ValueError(f"{args.features_csv} 에 {miss} 컬럼이 없습니다.")
        df = lab.merge(fe[["subject", "calib_base"] + args.features], on=["subject", "calib_base"], how="inner")
        print(f"[DATA] feature: {args.features_csv} 에서 읽음 ({len(df)}/{len(lab)} 매칭)")
    else:
        if not args.segments_data_root:
            raise ValueError("--features_csv 또는 --segments_data_root 중 하나는 필요합니다.")
        mod = cf.load_module(args.test_module)
        raw_dirs = cf.find_segment_raw_dirs(args.segments_data_root)
        rows = []
        for _, r in lab.iterrows():
            p = raw_dirs.get(str(r["subject"]))
            path = p / f"{r['calib_base']}.csv" if p is not None else None
            if path is None or not path.is_file():
                rows.append({})
                continue
            feats, log = cf.compute_features(mod, cf.read_cut(path), min_beats=args.min_beats)
            rows.append(feats if log["n_beats"] >= args.min_beats else {})
        df = pd.concat([lab, pd.DataFrame(rows).reindex(columns=args.features)], axis=1)
        print(f"[DATA] feature: {args.segments_data_root} 에서 직접 계산 ({args.test_module})")

    n_all_nan = int(df[args.features].isna().all(axis=1).sum())
    if n_all_nan:
        print(f"[DATA] feature 전부 결측 {n_all_nan}개 제외 (beat 부족 / 파일 없음)")
        df = df[~df[args.features].isna().all(axis=1)].reset_index(drop=True)
    df["y"] = (df["label"] == "good").astype(int)
    return df


# ============================================================
# 모델
# ============================================================

def make_pipe(C: float) -> Pipeline:
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=5000))])


def choose_C(X: np.ndarray, y: np.ndarray, groups: np.ndarray, grid: List[float]) -> float:
    """학습 데이터 안에서 사람 단위 GroupKFold로 AUC가 가장 좋은 C. 동률이면 규제가 강한(작은) C."""
    n_g = len(np.unique(groups))
    k = min(5, n_g)
    if k < 2:
        return 1.0
    best_c, best_auc = grid[0], -1.0
    for C in sorted(grid):
        ps, ys = [], []
        for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            m = make_pipe(C).fit(X[tr], y[tr])
            ps.append(m.predict_proba(X[te])[:, 1])
            ys.append(y[te])
        if not ps:
            continue
        yy, pp = np.concatenate(ys), np.concatenate(ps)
        if len(np.unique(yy)) < 2:
            continue
        auc = roc_auc_score(yy, pp)
        if auc > best_auc + 1e-9:
            best_c, best_auc = C, auc
    return best_c


def cliffs_sign(x: np.ndarray, y: np.ndarray) -> float:
    """good 쪽 값이 크면 +1, bad 쪽이 크면 -1 (학습 데이터에서만 계산)."""
    x, y = x[np.isfinite(x)], y[np.isfinite(x)]
    g, b = x[y == 1], x[y == 0]
    if len(g) < 2 or len(b) < 2:
        return 1.0
    r = rankdata(np.concatenate([g, b]))
    auc = (r[:len(g)].sum() - len(g) * (len(g) + 1) / 2) / (len(g) * len(b))
    return 1.0 if auc >= 0.5 else -1.0


class Score2:
    """모양 점수 = mean feature들의 (부호 맞춘) z 평균, 흔들림 점수 = cv feature들의 (부호 맞춘) z 평균
    -> 두 점수로 로지스틱. 부호/평균/표준편차는 학습 데이터에서만 계산."""

    def __init__(self, features: List[str], C: float = 1.0):
        self.features = features
        self.C = C
        self.groups = {"shape": [i for i, f in enumerate(features) if f.endswith("__mean")],
                       "stability": [i for i, f in enumerate(features) if not f.endswith("__mean")]}
        self.groups = {k: v for k, v in self.groups.items() if v}

    def _scores(self, X):
        Z = (self.imp.transform(X) - self.mu) / self.sd * self.sign
        return np.column_stack([Z[:, idx].mean(axis=1) for idx in self.groups.values()])

    def fit(self, X, y):
        self.imp = SimpleImputer(strategy="median").fit(X)
        Xi = self.imp.transform(X)
        self.mu, self.sd = Xi.mean(axis=0), Xi.std(axis=0) + 1e-12
        self.sign = np.array([cliffs_sign(X[:, j], y) for j in range(X.shape[1])])
        self.lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000).fit(self._scores(X), y)
        return self

    def predict_proba(self, X):
        return self.lr.predict_proba(self._scores(X))


def lopo_predictions(df: pd.DataFrame, args) -> pd.DataFrame:
    X = df[args.features].to_numpy(dtype=float)
    y = df["y"].to_numpy()
    g = df["person_id"].to_numpy()
    j_single = args.features.index(args.single_feature)
    out = df[["subject", "person_id", "calib_base", "label", "y"]].copy()
    for m in MODEL_ORDER:
        out[f"p_{m}"] = np.nan
    out["C_logreg"] = np.nan

    folds = list(LeaveOneGroupOut().split(X, y, g))
    for k, (tr, te) in enumerate(folds, start=1):
        if len(np.unique(y[tr])) < 2:
            continue
        out.loc[out.index[te], "p_majority"] = y[tr].mean()
        C = choose_C(X[tr], y[tr], g[tr], args.C_grid)
        out.loc[out.index[te], "C_logreg"] = C
        out.loc[out.index[te], "p_logreg"] = make_pipe(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        Xs = X[:, [j_single]]
        Cs = choose_C(Xs[tr], y[tr], g[tr], args.C_grid)
        out.loc[out.index[te], "p_single"] = make_pipe(Cs).fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
        out.loc[out.index[te], "p_score2"] = Score2(args.features).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        if k % 5 == 0 or k == len(folds):
            print(f"  ... LOPO {k}/{len(folds)} 명")
    return out


# ============================================================
# 평가
# ============================================================
def at_threshold(y: np.ndarray, p: np.ndarray, thr: float) -> Dict:
    pred = (p >= thr).astype(int)
    tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
    tn, fp = int(((pred == 0) & (y == 0)).sum()), int(((pred == 1) & (y == 0)).sum())
    good_recall = tp / (tp + fn) if tp + fn else np.nan
    bad_recall = tn / (tn + fp) if tn + fp else np.nan
    return {"threshold": thr, "bal_acc": np.nanmean([good_recall, bad_recall]),
            "bad_recall": bad_recall, "good_recall": good_recall,
            "good_precision": tp / (tp + fp) if tp + fp else np.nan,
            "bad_precision": tn / (tn + fn) if tn + fn else np.nan,
            "n_pred_good": tp + fp, "TP": tp, "FN": fn, "TN": tn, "FP": fp}


def auc_person_ci(y, p, person, n_boot, seed) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    persons = np.unique(person)
    idx_by = {q: np.flatnonzero(person == q) for q in persons}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by[q] for q in rng.choice(persons, len(persons), replace=True)])
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def threshold_table(y, p) -> pd.DataFrame:
    return pd.DataFrame([at_threshold(y, p, t) for t in np.round(np.arange(0.05, 0.951, 0.01), 2)])


def pick_threshold(tab: pd.DataFrame, args) -> Tuple[float, str]:
    if args.threshold is not None:
        return float(args.threshold), f"직접 지정 {args.threshold}"
    if args.threshold_mode == "catch_bad":
        ok = tab[tab["bad_recall"] >= args.target]
        if len(ok):
            return float(ok["threshold"].min()), f"bad 검출률 >= {args.target:.0%} 중 가장 낮은 threshold"
        return float(tab.loc[tab["bad_recall"].idxmax(), "threshold"]), "bad 검출률 목표 미달 -> 최대치"
    if args.threshold_mode == "trust_good":
        ok = tab[(tab["good_precision"] >= args.target) & (tab["n_pred_good"] >= 3)]
        if len(ok):
            return float(ok["threshold"].min()), f"good 정밀도 >= {args.target:.0%} 중 가장 낮은 threshold"
        t2 = tab[tab["n_pred_good"] >= 3]
        return float(t2.loc[t2["good_precision"].idxmax(), "threshold"]), "good 정밀도 목표 미달 -> 최대치"
    best = tab["bal_acc"].max()
    t = tab[tab["bal_acc"] >= best - 1e-9]["threshold"]
    return float(t.iloc[len(t) // 2]), "balanced accuracy 최대"


def evaluate(cv: pd.DataFrame, thr: float, args) -> pd.DataFrame:
    y, person = cv["y"].to_numpy(), cv["person_id"].to_numpy()
    rows = []
    for m in MODEL_ORDER:
        p = cv[f"p_{m}"].to_numpy(dtype=float)
        ok = np.isfinite(p)
        rec = {"model": m, "n": int(ok.sum())}
        if m == "majority":
            rec.update({"auc": 0.5, "auc_ci_low": np.nan, "auc_ci_high": np.nan,
                        "pr_auc_good": float(y[ok].mean())})
            rec.update({k: v for k, v in at_threshold(y[ok], np.zeros(ok.sum()), 0.5).items() if k != "threshold"})
        else:
            lo, hi = auc_person_ci(y[ok], p[ok], person[ok], args.n_boot, args.seed)
            rec.update({"auc": roc_auc_score(y[ok], p[ok]), "auc_ci_low": lo, "auc_ci_high": hi,
                        "pr_auc_good": average_precision_score(y[ok], p[ok])})
            rec.update({k: v for k, v in at_threshold(y[ok], p[ok], 0.5).items() if k != "threshold"})
        rows.append(rec)
    return pd.DataFrame(rows)


# ============================================================
# 플롯
# ============================================================

def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8)


def plot_roc(cv: pd.DataFrame, met: pd.DataFrame, out_png: str):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    fig.patch.set_facecolor(SURF)
    y = cv["y"].to_numpy()
    for m in ("logreg", "score2", "single"):
        p = cv[f"p_{m}"].to_numpy(dtype=float)
        ok = np.isfinite(p)
        fpr, tpr, _ = roc_curve(y[ok], p[ok])
        r = met.set_index("model").loc[m]
        ax.plot(fpr, tpr, color=COLORS[m], linewidth=2.2 if m == "logreg" else 1.6,
                label=f"{m}  AUC {r['auc']:.2f} [{r['auc_ci_low']:.2f}, {r['auc_ci_high']:.2f}]")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="chance / majority (0.50)")
    ax.set_xlabel("1 - bad recall  (bad judged as good)", fontsize=8.5, color=INK2)
    ax.set_ylabel("good recall", fontsize=8.5, color=INK2)
    ax.set_title("Leave-one-person-out ROC (AUC with person-bootstrap 95% CI)", fontsize=9.5, color=INK)
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    ax.grid(color=GRID, linewidth=0.6)
    _style(ax)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


def plot_coef(final: Pipeline, features: List[str], out_png: str):
    coef = final.named_steps["lr"].coef_[0]
    order = np.argsort(coef)
    fig, ax = plt.subplots(figsize=(6.2, 0.55 * len(features) + 1.4))
    fig.patch.set_facecolor(SURF)
    ax.barh(range(len(order)), coef[order], color=[C_GOOD if c > 0 else C_BAD for c in coef[order]], height=0.55)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([features[i] for i in order], fontsize=8.5, color=INK)
    ax.axvline(0, color="#c3c2b7", linewidth=1)
    lim = max(float(np.max(np.abs(coef))), 1e-6) * 1.35          # 계수 크기에 맞춘 좌우 대칭 범위 + 라벨 여백
    ax.set_xlim(-lim, lim)
    pad = lim * 0.03
    for i, c in enumerate(coef[order]):
        ax.text(c + (pad if c >= 0 else -pad), i, f"{c:+.2f}", va="center", ha="left" if c >= 0 else "right",
                fontsize=8, color=INK2)
    ax.set_xlabel("standardized coefficient  (+ pushes to good / - pushes to bad, per 1 SD)", fontsize=8, color=INK2)
    ax.set_title("Final model: what each feature contributes", fontsize=9.5, color=INK)
    _style(ax)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


def plot_scores(cv: pd.DataFrame, thr: float, out_png: str):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    fig.patch.set_facecolor(SURF)
    rng = np.random.default_rng(0)
    for i, (lab, c) in enumerate((("good", C_GOOD), ("bad", C_BAD))):
        p = cv.loc[cv["label"] == lab, "p_logreg"].dropna().to_numpy()
        ax.boxplot([p], positions=[i], widths=0.45, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": c + "33", "edgecolor": c}, medianprops={"color": INK})
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(p)), p, s=13, color=c, alpha=0.8, edgecolor=SURF,
                   linewidth=0.4, zorder=3)
    ax.axhline(thr, color=INK, linestyle="--", linewidth=1)
    ax.text(1.45, thr, f" threshold {thr:.2f}", va="center", fontsize=8, color=INK2)
    n_g, n_b = int((cv["label"] == "good").sum()), int((cv["label"] == "bad").sum())
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"good (n={n_g})", f"bad (n={n_b})"], fontsize=8.5, color=INK2)
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("p_good (held-out person)", fontsize=8.5, color=INK2)
    ax.set_title("Predicted p_good by true label", fontsize=9.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    _style(ax)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


def plot_threshold_curves(tab: pd.DataFrame, thr: float, out_png: str):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    fig.patch.set_facecolor(SURF)
    series = [("bad_recall", "bad recall (bad caught)", "#eb6834"),
              ("good_recall", "good recall (good kept)", "#2a78d6"),
              ("good_precision", "good precision (judged good is good)", "#1baf7a")]
    for col, name, c in series:
        ax.plot(tab["threshold"], tab[col], color=c, linewidth=2, label=name)
    ax.axvline(thr, color=INK, linestyle="--", linewidth=1)
    ax.text(thr, 1.02, f"chosen {thr:.2f}", ha="center", fontsize=8, color=INK2)
    ax.set_xlabel("threshold on p_good  (p_good >= threshold -> good)", fontsize=8.5, color=INK2)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.set_title("Final model: trade-off by threshold (held-out predictions)", fontsize=9.5, color=INK)
    ax.grid(color=GRID, linewidth=0.6)
    _style(ax)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


# ============================================================
# main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="calibration good/bad 분류기 학습 + 사람 단위 검증")
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--label_col", default="final_label")
    ap.add_argument("--features_csv", default=None, help="1123_calib_feature_goodbad.py 의 calib_features.csv")
    ap.add_argument("--segments_data_root", default=None, help="features_csv 대신 raw/baseN.csv 에서 직접 계산할 때")
    ap.add_argument("--test_module", default="test_code_v1.py", help="feature 계산 모듈 (predict 때도 같은 것을 씀)")
    ap.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    ap.add_argument("--single_feature", default="FO_SP_s__cv", help="비교용 feature 1개 모델")
    ap.add_argument("--C_grid", nargs="+", type=float, default=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
    ap.add_argument("--threshold_mode", choices=["balanced", "catch_bad", "trust_good"], default="balanced")
    ap.add_argument("--target", type=float, default=0.8, help="catch_bad / trust_good 목표치")
    ap.add_argument("--threshold", type=float, default=None, help="threshold 직접 지정")
    ap.add_argument("--min_beats", type=int, default=20)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="1123_calib_classifier_outputs")
    args = ap.parse_args()
    if args.single_feature not in args.features:
        ap.error("--single_feature 는 --features 안에 있어야 합니다.")

    out = Path(args.outdir)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)

    df = load_data(args)
    n_g, n_b, n_p = int(df["y"].sum()), int((df["y"] == 0).sum()), df["person_id"].nunique()
    print(f"[DATA] good {n_g} / bad {n_b} (사람 {n_p}명), feature {args.features}")
    if n_g < 5 or n_b < 5:
        raise RuntimeError("good 또는 bad가 5개 미만이라 학습할 수 없습니다.")

    # ---- 1. 사람 단위 검증 ----
    print(f"[CV] Leave-One-Person-Out ({n_p}회) ...")
    cv = lopo_predictions(df, args)
    cv.to_csv(out / "cv_predictions.csv", index=False, encoding="utf-8-sig")
    tab = threshold_table(cv["y"].to_numpy(), cv["p_logreg"].to_numpy(dtype=float))
    tab.to_csv(out / "threshold_table.csv", index=False, encoding="utf-8-sig")
    thr, thr_why = pick_threshold(tab, args)
    met = evaluate(cv, thr, args)
    met.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")

    # ---- 2. 최종 모델 (전체 데이터) ----
    X, y, g = df[args.features].to_numpy(dtype=float), df["y"].to_numpy(), df["person_id"].to_numpy()
    C_final = choose_C(X, y, g, args.C_grid)
    final = make_pipe(C_final).fit(X, y)
    train_vals = {f: np.sort(df[f].dropna().to_numpy(dtype=float)) for f in args.features}
    bundle = {
        "pipeline": final, "features": args.features, "threshold": thr, "threshold_rule": thr_why,
        "C": C_final, "min_beats": args.min_beats, "test_module": args.test_module,
        "label_source": f"{args.labels_csv}:{args.label_col}", "n_good": n_g, "n_bad": n_b, "n_persons": n_p,
        "train_sorted_values": train_vals,
        "train_range": {f: (float(v.min()), float(v.max())) for f, v in train_vals.items()},
        "good_medians": {f: float(df.loc[df["y"] == 1, f].median()) for f in args.features},
        "bad_medians": {f: float(df.loc[df["y"] == 0, f].median()) for f in args.features},
        "cv_metrics": met.set_index("model").to_dict("index"),
    }
    joblib.dump(bundle, out / "calib_classifier.joblib")

    plot_roc(cv, met, str(out / "plots" / "roc.png"))
    plot_coef(final, args.features, str(out / "plots" / "coefficients.png"))
    plot_scores(cv, thr, str(out / "plots" / "scores.png"))
    plot_threshold_curves(tab, thr, str(out / "plots" / "threshold_curves.png"))
    with open(out / "train_config.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in vars(args).items()}, f, ensure_ascii=False, indent=2)

    # ---- 3. 요약 ----
    print("\n" + "=" * 100)
    print("[CV 결과] 사람 한 명씩 빼고 학습 -> 그 사람으로 테스트한 예측 기준")
    show = met.copy()
    show["AUC [95% CI]"] = [f"{a:.2f}" if m == "majority" else f"{a:.2f} [{l:.2f}, {h:.2f}]"
                            for m, a, l, h in zip(show["model"], show["auc"], show["auc_ci_low"], show["auc_ci_high"])]
    cols = ["model", "AUC [95% CI]", "bal_acc", "bad_recall", "good_recall", "good_precision", "n_pred_good"]
    print(show[cols].round(3).to_string(index=False))
    print("   bad_recall = bad를 bad로 잡은 비율 / good_recall = good을 good으로 살린 비율 / "
          "good_precision = good이라 판정한 것 중 진짜 good 비율")
    print("   (모델 비교가 공정하도록 모두 threshold 0.5 기준. class_weight=balanced라 0.5가 기본 기준점)")

    r = met.set_index("model")
    lr, base = r.loc["logreg"], r.loc[["single", "score2"]]["auc"].max()
    print("-" * 100)
    print(f"[최종 모델] logreg, C={C_final}, threshold {thr:.2f} ({thr_why})")
    tr = tab.iloc[(tab["threshold"] - thr).abs().argmin()]
    print(f"  이 threshold에서: balAcc {tr['bal_acc']:.2f}, bad 검출률 {tr['bad_recall']:.2f}, "
          f"good 재현율 {tr['good_recall']:.2f}, good 정밀도 {tr['good_precision']:.2f} "
          f"(threshold를 검증 예측으로 골랐으므로 약간 낙관적)")
    if np.isfinite(lr["auc_ci_low"]) and lr["auc_ci_low"] > 0.5:
        print(f"  AUC {lr['auc']:.2f}, 95% CI 하한 {lr['auc_ci_low']:.2f} > 0.5 -> 우연보다는 확실히 나은 분류기")
    else:
        print(f"  AUC {lr['auc']:.2f}, 95% CI 하한 {lr['auc_ci_low']:.2f} <= 0.5 -> 우연과 구분되지 않음. 실사용 전 데이터 보강 필요")
    if lr["auc"] < base + 0.02:
        print(f"  4개 feature 모델이 단순 모델(최고 AUC {base:.2f})보다 거의 낫지 않음 -> 더 단순한 모델을 써도 됨")
    coef = final.named_steps["lr"].coef_[0]
    print("  feature 기여 (표준화 계수, + good 쪽 / - bad 쪽):  "
          + ", ".join(f"{f} {c:+.2f}" for f, c in zip(args.features, coef)))
    print("  주의: 4개 feature를 같은 데이터로 골랐으므로 위 성능은 실제보다 약간 낙관적일 수 있음.")
    print("=" * 100)
    print(f"Saved: {out / 'calib_classifier.joblib'}  (predict_calib.py --model 로 사용)")
    print(f"Saved: {out / 'metrics.csv'}, {out / 'threshold_table.csv'}, {out / 'cv_predictions.csv'}, {out / 'plots'}")


if __name__ == "__main__":
    main()