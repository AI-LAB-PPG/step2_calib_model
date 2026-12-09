#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
2_cali_label.py
Calibration good / bad 자동 라벨링 (코드 2 — 분류기 학습 전 단계)

입력
- 코드 1(1_cali_sweep_test*.py)이 만든 calib_sweep_all.csv (1줄 = subject x calib_base)
- 여러 개를 넣으면(예: SOS 버전 / TTA 버전) 각각 라벨링하고, 두 결과의 라벨 일치도도 비교한다.

라벨링 방식 (한 calibration마다 3개 라벨을 만들고 규칙으로 최종 라벨 결정)
1) 절대 기준 abs_label
   - --metric (기본 beat_bal_acc) 값 하나로 판단
   - 임계값은 --threshold_method 로 자동 결정
       gmm      : 2-성분 Gaussian Mixture. good 성분 posterior >= --gmm_conf -> good, <= 1-conf -> bad, 사이 = ambiguous
                  (분포가 1봉이면 BIC로 경고 / 표본 부족, 실패 시 otsu로 자동 대체)
       otsu     : 두 그룹 분산비 최대 지점 하나를 찾고 ±--band 는 ambiguous
       quantile : 하위 --q_bad -> bad, 상위 --q_good -> good
       fixed    : --good_thr / --bad_thr 직접 지정
2) 사람(subject) 내 상대 기준 rel_label
   - 같은 subject의 calibration 중 최고값과의 차이 delta = best - value
   - delta <= --rel_good -> good, delta >= --rel_bad -> bad, 사이 = ambiguous
   - calibration이 1개뿐인 subject는 na
   - 목적: "이 사람은 어떤 calibration을 써도 안 됨"(사람 효과)과 "이 calibration이 나쁨"(calibration 효과)을 분리
3) 최종 final_label (--label_rule)
   consensus  (기본) : abs와 rel이 같으면 그 라벨, 다르면 ambiguous (rel이 na면 abs 사용)
                       -> 분류기 학습용으로 가장 깨끗한 라벨. 어려운 사람의 calibration은 ambiguous로 빠짐
   absolute          : abs_label 그대로
   relative          : rel_label 그대로 (na -> ambiguous)
   either_bad        : abs/rel 중 하나라도 bad -> bad, 둘 다 good(또는 rel na) -> good
   + --bad_if_false_sos : base 구간에서 SOS 오경보가 1번이라도 있으면 강제 bad (SOS 컬럼이 있을 때)

평가 데이터가 부족한 행은 excluded (metric NaN, 평가 base/apnea 구간 수 부족, 평가 beat 수 부족)

출력 (--outdir/<tag>/)
  calib_labels.csv          : 원본 컬럼 + score, abs/rel/final 라벨, delta, 사유
  label_summary.json        : 사용한 임계값, GMM 정보, 라벨 개수, 설정
  subject_summary.csv       : subject별 calibration 개수 / 라벨 개수 / metric 범위
  calib_stat_compare.csv    : good vs bad 에서 calibration 통계(ref_mu/sd/CV, beat 수, QI)의 차이 (탐색용)
  plots/metric_hist.png, plots/per_subject.png, plots/calib_stats_good_vs_bad.png
여러 입력이면 --outdir 에 label_compare_<A>_vs_<B>.csv + 콘솔 crosstab/kappa

실행 예시
  python 2_cali_label.py ^
      --sweep_csv 1_cali_sweep_outputs_SOS/calib_sweep_all.csv 1_cali_sweep_outputs_TTA/calib_sweep_all.csv ^
      --tags SOS TTA
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import mannwhitneyu, norm  # noqa: E402

LABEL_ORDER = ["good", "ambiguous", "bad", "excluded"]
LABEL_COLOR = {"good": "tab:green", "ambiguous": "tab:gray", "bad": "tab:red", "excluded": "black"}
CALIB_FEATURES = ["FO_SP_s", "Downstroke_vel", "HR_bpm", "RR_s", "QI"]



# ============================================================
# 입력 / 적격성
# ============================================================

# 이전 sweep에서 만든 표
def load_sweep(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    need = {"subject", "calib_base"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path}: subject / calib_base 컬럼이 없습니다. 코드 1의 calib_sweep_all.csv가 맞나요?")
    if df.duplicated(["subject", "calib_base"]).any():
        dup = df[df.duplicated(["subject", "calib_base"], keep=False)][["subject", "calib_base"]]
        raise ValueError(f"{path}: (subject, calib_base) 중복 행이 있습니다:\n{dup.head()}")
    return df


def pick_metric(df: pd.DataFrame, metric: Optional[str]) -> str:
    if metric:
        if metric not in df.columns:
            cands = [c for c in df.columns if any(k in c for k in ("bal_acc", "auc", "_acc", "spec", "recall"))]
            raise ValueError(f"--metric '{metric}' 컬럼이 없습니다. 사용 가능 예: {cands}")
        return metric
    for m in ("beat_bal_acc", "chunk_bal_acc", "sos_seg_acc"):
        if m in df.columns:
            return m
    raise ValueError("기본 metric(beat_bal_acc / chunk_bal_acc / sos_seg_acc)이 없습니다. --metric을 지정하세요.")


def eligibility(df: pd.DataFrame, metric: str, args) -> pd.Series:
    """평가 데이터가 부족한 행의 제외 사유. '' = 라벨링 대상."""
    reason = pd.Series("", index=df.index, dtype=object)
    v = pd.to_numeric(df[metric], errors="coerce")
    reason[v.isna()] = "metric_nan"

    def _below(col, thr, tag):
        if thr and col in df.columns:
            n = pd.to_numeric(df[col], errors="coerce").fillna(0)
            m = (reason == "") & (n < thr)
            reason[m] = tag

    _below("n_eval_base_segs", args.min_eval_base_segs, "few_base_segs")
    _below("n_eval_apnea_segs", args.min_eval_apnea_segs, "few_apnea_segs")
    if metric.startswith("beat_"):
        _below("beat_n_eval_base", args.min_eval_beats, "few_base_beats")
        _below("beat_n_eval", args.min_eval_beats, "few_eval_beats")
    return reason


# ============================================================
# 절대 기준 임계값
# ============================================================

def otsu_threshold(x: np.ndarray) -> float:
    xs = np.sort(x)
    best_t, best_v = float(np.median(xs)), -1.0
    for i in range(1, len(xs)):
        if xs[i] == xs[i - 1]:
            continue
        a, b = xs[:i], xs[i:]
        v = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if v > best_v:
            best_v, best_t = v, float((xs[i - 1] + xs[i]) / 2)
    return best_t


def gmm_cuts(x: np.ndarray, conf: float, seed: int = 0) -> Optional[Tuple[float, float, float, Dict]]:
    from sklearn.mixture import GaussianMixture

    X = x.reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g2 = GaussianMixture(2, n_init=10, random_state=seed).fit(X)
        g1 = GaussianMixture(1, random_state=seed).fit(X)

    means = g2.means_.ravel()
    sds = np.sqrt(g2.covariances_.ravel())
    hi, lo = int(np.argmax(means)), int(np.argmin(means))
    if hi == lo or means[hi] - means[lo] < 1e-6:
        return None

    # 두 평균 사이에서만 posterior를 본다 (양 끝 꼬리에서 분산 차이로 posterior가 뒤집히는 것 방지)]
    # 0.2처럼 낮은 점수가 꼬리의 확률 때문에 good으로 붙는 것을 피함
    grid = np.linspace(means[lo], means[hi], 4001)
    post = g2.predict_proba(grid.reshape(-1, 1))[:, hi]
    thr = float(grid[np.argmin(np.abs(post - 0.5))])
    good_idx = np.where(post >= conf)[0]
    bad_idx = np.where(post <= 1 - conf)[0]
    good_cut = float(grid[good_idx[0]]) if len(good_idx) else float(means[hi])
    bad_cut = float(grid[bad_idx[-1]]) if len(bad_idx) else float(means[lo])

    info = {
        "means": [float(means[lo]), float(means[hi])],
        "sds": [float(sds[lo]), float(sds[hi])],
        "weights": [float(g2.weights_[lo]), float(g2.weights_[hi])],
        "bic_1comp": float(g1.bic(X)),
        "bic_2comp": float(g2.bic(X)),
        "bimodal_by_bic": bool(g2.bic(X) < g1.bic(X)),
        "posterior_threshold": thr,
    }
    return good_cut, bad_cut, thr, info


def absolute_cuts(score: np.ndarray, args) -> Tuple[float, float, Dict]:
    """score(높을수록 좋음) 기준 good_cut / bad_cut 결정."""
    method = args.threshold_method
    info: Dict = {"requested_method": method}

    if method == "fixed":
        if args.good_thr is None or args.bad_thr is None:
            raise ValueError("--threshold_method fixed 는 --good_thr 와 --bad_thr 가 필요합니다.")
        g, b = args.good_thr, args.bad_thr
        if args.lower_is_better:
            g, b = -g, -b
        info["method"] = "fixed"
        return float(g), float(b), info

    if method == "quantile":
        info["method"] = "quantile"
        return float(np.quantile(score, 1 - args.q_good)), float(np.quantile(score, args.q_bad)), info

    if method == "gmm":
        if len(score) >= args.min_n_gmm and np.unique(score).size >= 4:
            try:
                res = gmm_cuts(score, args.gmm_conf, args.seed)
            except Exception as e:  # noqa: BLE001
                res = None
                info["gmm_error"] = f"{type(e).__name__}: {e}"
            if res is not None:
                g, b, thr, ginfo = res
                info.update(method="gmm", gmm=ginfo)
                if not ginfo["bimodal_by_bic"]:
                    print("[WARN] BIC 기준으로 metric 분포가 2봉이 아닙니다 (1-성분이 더 적합). "
                          "good/bad 경계가 자연스럽게 나뉘지 않을 수 있으니 플롯을 꼭 확인하세요.")
                return g, b, info
        print(f"[WARN] GMM을 쓸 수 없어(표본 {len(score)}개 / 고유값 {np.unique(score).size}개) otsu로 대체합니다.")
        info["fallback"] = "otsu"

    t = otsu_threshold(score)
    info.update(method="otsu", otsu_threshold=t, band=args.band)
    return t + args.band, t - args.band, info


def abs_labels(score: pd.Series, good_cut: float, bad_cut: float) -> pd.Series:
    out = pd.Series("ambiguous", index=score.index, dtype=object)
    out[score >= good_cut] = "good"
    out[score <= bad_cut] = "bad"
    return out


# ============================================================
# 사람 내 상대 기준
# ============================================================

def relative_labels(df: pd.DataFrame, score: pd.Series, args) -> Tuple[pd.Series, pd.Series, pd.Series]:
    best = score.groupby(df["subject"]).transform("max")
    n_cal = score.groupby(df["subject"]).transform("count")
    delta = best - score
    lab = pd.Series("ambiguous", index=score.index, dtype=object)
    lab[delta <= args.rel_good] = "good"
    lab[delta >= args.rel_bad] = "bad"
    lab[n_cal < 2] = "na"
    return lab, delta, n_cal


def combine(abs_l: pd.Series, rel_l: pd.Series, rule: str) -> Tuple[pd.Series, pd.Series]:
    final = pd.Series("ambiguous", index=abs_l.index, dtype=object)
    why = pd.Series("", index=abs_l.index, dtype=object)
    for i in abs_l.index:
        a, r = abs_l[i], rel_l[i]
        if rule == "absolute":
            final[i], why[i] = a, f"abs={a}"
        elif rule == "relative":
            final[i] = r if r != "na" else "ambiguous"
            why[i] = f"rel={r}"
        elif rule == "consensus":
            if r == "na":
                final[i], why[i] = a, f"abs={a} (subject에 calibration 1개 -> rel 없음)"
            elif a == r:
                final[i], why[i] = a, f"abs=rel={a}"
            else:
                final[i], why[i] = "ambiguous", f"abs={a} / rel={r} 불일치"
        elif rule == "either_bad":
            if a == "bad" or r == "bad":
                final[i], why[i] = "bad", f"abs={a} / rel={r}"
            elif a == "good" and r in ("good", "na"):
                final[i], why[i] = "good", f"abs={a} / rel={r}"
            else:
                final[i], why[i] = "ambiguous", f"abs={a} / rel={r}"
        else:
            raise ValueError(rule)
    return final, why


# ============================================================
# 분석: calibration 통계 good vs bad (탐색용)
# ============================================================

def add_calib_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for f in CALIB_FEATURES:
        mu, sd = f"ref_mu_{f}", f"ref_sd_{f}"
        if mu in df.columns and sd in df.columns:
            m = pd.to_numeric(df[mu], errors="coerce")
            s = pd.to_numeric(df[sd], errors="coerce")
            df[f"ref_cv_{f}"] = s / m.abs().where(m.abs() > 1e-9)
    return df


def compare_calib_stats(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith(("ref_mu_", "ref_sd_", "ref_cv_"))]
    cols += [c for c in ("num_ref_beats", "ref_qi_mean", "ref_hr_mean", "calib_used_sec") if c in df.columns]
    good = df[df["final_label"] == "good"]
    bad = df[df["final_label"] == "bad"]
    rows = []
    for c in cols:
        g = pd.to_numeric(good[c], errors="coerce").dropna()
        b = pd.to_numeric(bad[c], errors="coerce").dropna()
        if len(g) < 3 or len(b) < 3:
            continue
        try:
            u, p = mannwhitneyu(b, g, alternative="two-sided")
        except ValueError:
            continue
        auc_bad_gt_good = float(u / (len(b) * len(g)))     # P(bad 값 > good 값)
        rows.append({
            "stat": c, "n_good": len(g), "n_bad": len(b),
            "median_good": float(g.median()), "median_bad": float(b.median()),
            "auc_bad_higher": auc_bad_gt_good,
            "separation": abs(auc_bad_gt_good - 0.5) * 2,   # 0 = 구분 안 됨, 1 = 완전 분리
            "mannwhitney_p": float(p),
        })
    out = pd.DataFrame(rows)
    return out.sort_values("separation", ascending=False).reset_index(drop=True) if len(out) else out


# ============================================================
# 플롯
# ============================================================

def plot_hist(df, metric, good_cut, bad_cut, info, lower, out_png, tag):
    ev = df[df["final_label"] != "excluded"]
    v = pd.to_numeric(ev[metric], errors="coerce")
    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.linspace(np.nanmin(v), np.nanmax(v), 25) if len(v) and np.nanmax(v) > np.nanmin(v) else 10
    data = [v[ev["final_label"] == l].dropna() for l in LABEL_ORDER[:3]]
    ax.hist(data, bins=bins, stacked=True, color=[LABEL_COLOR[l] for l in LABEL_ORDER[:3]],
            label=[f"{l} (n={len(d)})" for l, d in zip(LABEL_ORDER[:3], data)], alpha=0.8, edgecolor="white")

    sign = -1 if lower else 1
    gc, bc = sign * good_cut, sign * bad_cut
    ax.axvline(gc, color="tab:green", linestyle="--", linewidth=1.5, label=f"abs good cut = {gc:.3f}")
    ax.axvline(bc, color="tab:red", linestyle="--", linewidth=1.5, label=f"abs bad cut = {bc:.3f}")

    if info.get("method") == "gmm" and len(v) and isinstance(bins, np.ndarray):
        gi = info["gmm"]
        xs = np.linspace(bins[0], bins[-1], 400)
        width = bins[1] - bins[0]
        for m, s, w, col in zip(gi["means"], gi["sds"], gi["weights"], ("tab:red", "tab:green")):
            m, xs_ = sign * m, xs
            ax.plot(xs_, w * len(v) * width * norm.pdf(xs_, m, s), color=col, linewidth=1.2, alpha=0.7)
    ax.set_xlabel(metric)
    ax.set_ylabel("count (calibrations)")
    ax.set_title(f"[{tag}] {metric} distribution / final label (method={info.get('method')})")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_per_subject(df, metric, out_png, tag):
    ev = df[df["final_label"] != "excluded"].copy()
    if not len(ev):
        return
    ev["_v"] = pd.to_numeric(ev[metric], errors="coerce")
    order = ev.groupby("subject")["_v"].max().sort_values().index.tolist()
    xpos = {s: i for i, s in enumerate(order)}
    fig, ax = plt.subplots(figsize=(max(10, 0.35 * len(order) + 3), 6))
    for s in order:
        sub = ev[ev["subject"] == s]
        ax.plot([xpos[s]] * 2, [sub["_v"].min(), sub["_v"].max()], color="lightgray", linewidth=3, zorder=1)
    for lab in LABEL_ORDER[:3]:
        sub = ev[ev["final_label"] == lab]
        ax.scatter([xpos[s] for s in sub["subject"]], sub["_v"], color=LABEL_COLOR[lab], s=28,
                   label=lab, zorder=2, edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([str(s) for s in order], rotation=90, fontsize=7)
    ax.set_ylabel(metric)
    ax.set_title(f"[{tag}] {metric} per subject (gray bar = range across calibrations)")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_stat_boxes(df, comp, out_png, tag, top_k=8):
    if comp is None or not len(comp):
        return
    stats = comp["stat"].head(top_k).tolist()
    n = len(stats)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow), squeeze=False)
    for ax, st in zip(axes.ravel(), stats):
        g = pd.to_numeric(df.loc[df["final_label"] == "good", st], errors="coerce").dropna()
        b = pd.to_numeric(df.loc[df["final_label"] == "bad", st], errors="coerce").dropna()
        bp = ax.boxplot([g, b], patch_artist=True, widths=0.6)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["good", "bad"])
        for patch, col in zip(bp["boxes"], (LABEL_COLOR["good"], LABEL_COLOR["bad"])):
            patch.set_facecolor(col)
            patch.set_alpha(0.5)
        r = comp[comp["stat"] == st].iloc[0]
        ax.set_title(f"{st}\nsep={r['separation']:.2f}, p={r['mannwhitney_p']:.3f}", fontsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"[{tag}] calibration stats: good vs bad (exploratory, top {n} by separation)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


# ============================================================
# 한 입력 처리
# ============================================================

def label_one(path: str, tag: str, args) -> pd.DataFrame:
    print(f"\n{'=' * 100}\n[{tag}] {path}")
    df = add_calib_derived(load_sweep(path))
    metric = pick_metric(df, args.metric)
    out = Path(args.outdir) / tag
    (out / "plots").mkdir(parents=True, exist_ok=True)

    df["label_metric"] = metric
    df["exclude_reason"] = eligibility(df, metric, args)
    elig = df["exclude_reason"] == ""
    sign = -1.0 if args.lower_is_better else 1.0
    df["score"] = sign * pd.to_numeric(df[metric], errors="coerce")

    n_elig = int(elig.sum())
    print(f"[{tag}] metric = {metric}{' (낮을수록 좋음)' if args.lower_is_better else ''}, "
          f"라벨링 대상 {n_elig} / 전체 {len(df)}")
    if n_elig < 4:
        raise ValueError(f"[{tag}] 라벨링 가능한 calibration이 {n_elig}개뿐입니다.")

    s_el = df.loc[elig, "score"]
    good_cut, bad_cut, info = absolute_cuts(s_el.to_numpy(dtype=float), args)
    if good_cut < bad_cut:
        good_cut = bad_cut = (good_cut + bad_cut) / 2

    df["abs_label"] = "excluded"
    df.loc[elig, "abs_label"] = abs_labels(s_el, good_cut, bad_cut)

    rel, delta, n_cal = relative_labels(df[elig], s_el, args)
    df["rel_label"] = "excluded"
    df.loc[elig, "rel_label"] = rel
    df["delta_from_subject_best"] = np.nan
    df.loc[elig, "delta_from_subject_best"] = delta.abs()
    df["n_calib_in_subject"] = np.nan
    df.loc[elig, "n_calib_in_subject"] = n_cal

    final, why = combine(df.loc[elig, "abs_label"], df.loc[elig, "rel_label"], args.label_rule)
    df["final_label"] = "excluded"
    df["label_reason"] = df["exclude_reason"].map(lambda r: f"excluded: {r}" if r else "")
    df.loc[elig, "final_label"] = final
    df.loc[elig, "label_reason"] = why

    if args.bad_if_false_sos:
        col = "sos_false_onsets_in_base" if "sos_false_onsets_in_base" in df.columns else \
            ("sos_seg_FP" if "sos_seg_FP" in df.columns else None)
        if col is None:
            print(f"[{tag}][WARN] --bad_if_false_sos: SOS 오경보 컬럼이 없어 적용하지 않습니다.")
        else:
            m = elig & (pd.to_numeric(df[col], errors="coerce").fillna(0) > 0) & (df["final_label"] != "bad")
            df.loc[m, "final_label"] = "bad"
            df.loc[m, "label_reason"] = df.loc[m, "label_reason"] + f" + 강제 bad ({col}>0)"
            print(f"[{tag}] --bad_if_false_sos: {int(m.sum())}개를 bad로 변경 ({col} > 0)")

    # ---- 저장 ----
    front = ["subject", "person_id", "posture", "calib_base", "query_file", metric, "score",
             "abs_label", "rel_label", "delta_from_subject_best", "n_calib_in_subject",
             "final_label", "label_reason"]
    front = [c for c in front if c in df.columns]
    df = df[front + [c for c in df.columns if c not in front]]
    df.to_csv(out / "calib_labels.csv", index=False, encoding="utf-8-sig")

    subj = df[df["final_label"] != "excluded"].groupby("subject").agg(
        n_calib=("calib_base", "count"),
        n_good=("final_label", lambda x: int((x == "good").sum())),
        n_bad=("final_label", lambda x: int((x == "bad").sum())),
        n_ambiguous=("final_label", lambda x: int((x == "ambiguous").sum())),
        metric_min=(metric, "min"), metric_max=(metric, "max"),
    )
    subj["metric_range"] = subj["metric_max"] - subj["metric_min"]
    subj.sort_values("metric_range", ascending=False).to_csv(out / "subject_summary.csv", encoding="utf-8-sig")

    comp = compare_calib_stats(df)
    if len(comp):
        comp.to_csv(out / "calib_stat_compare.csv", index=False, encoding="utf-8-sig")

    plot_hist(df, metric, good_cut, bad_cut, info, args.lower_is_better, str(out / "plots" / "metric_hist.png"), tag)
    plot_per_subject(df, metric, str(out / "plots" / "per_subject.png"), tag)
    plot_stat_boxes(df, comp, str(out / "plots" / "calib_stats_good_vs_bad.png"), tag)

    counts = {k: int((df["final_label"] == k).sum()) for k in LABEL_ORDER}
    disp_good, disp_bad = sign * good_cut, sign * bad_cut
    summary = {
        "input": str(path), "tag": tag, "metric": metric, "lower_is_better": args.lower_is_better,
        "label_rule": args.label_rule,
        "abs_good_cut": disp_good, "abs_bad_cut": disp_bad, "threshold_info": info,
        "rel_good": args.rel_good, "rel_bad": args.rel_bad,
        "bad_if_false_sos": args.bad_if_false_sos,
        "counts_final": counts,
        "counts_abs": df["abs_label"].value_counts().to_dict(),
        "counts_rel": df["rel_label"].value_counts().to_dict(),
        "n_subjects": int(df["subject"].nunique()),
        "n_persons": int(df["person_id"].nunique()) if "person_id" in df.columns else None,
        "excluded_reasons": df.loc[df["exclude_reason"] != "", "exclude_reason"].value_counts().to_dict(),
    }
    with open(out / "label_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)

    # ---- 콘솔 ----
    cmp = "<=" if args.lower_is_better else ">="
    cmp_b = ">=" if args.lower_is_better else "<="
    print(f"[{tag}] 절대 기준 ({info.get('method')}): good {cmp} {disp_good:.3f}, bad {cmp_b} {disp_bad:.3f}")
    if info.get("method") == "gmm":
        gi = info["gmm"]
        print(f"[{tag}]   GMM 성분 평균 {sign * gi['means'][0]:.3f} / {sign * gi['means'][1]:.3f}, "
              f"BIC 1성분 {gi['bic_1comp']:.1f} vs 2성분 {gi['bic_2comp']:.1f} "
              f"-> {'2봉' if gi['bimodal_by_bic'] else '1봉(경계 약함)'}")
    print(f"[{tag}] 상대 기준: subject 최고값 대비 차이 <= {args.rel_good} good, >= {args.rel_bad} bad")
    print(f"[{tag}] 라벨 ({args.label_rule}): " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print(f"[{tag}] abs x rel 교차표 (라벨링 대상만):")
    print(pd.crosstab(df.loc[elig, "abs_label"], df.loc[elig, "rel_label"]).to_string())

    if "posture" in df.columns and df["posture"].astype(str).str.len().gt(0).any():
        ct = pd.crosstab(df["final_label"], df["posture"])
        print(f"[{tag}] final_label x posture (자세에 따라 한쪽으로 쏠리면 라벨이 자세를 반영하는 것일 수 있음):")
        print(ct.to_string())

    if len(comp):
        print(f"[{tag}] good vs bad calibration 통계 차이 상위 6개 (탐색용 — 같은 사람 행이 독립이 아니라 p는 낙관적):")
        print(comp.head(6)[["stat", "median_good", "median_bad", "separation", "mannwhitney_p"]]
              .round(4).to_string(index=False))
    else:
        print(f"[{tag}] good/bad 가 각각 3개 미만이라 calibration 통계 비교를 생략합니다.")
    print(f"[{tag}] Saved: {out}")
    return df


# ============================================================
# 두 입력 비교
# ============================================================

def compare_runs(dfs: Dict[str, pd.DataFrame], outdir: Path):
    tags = list(dfs)
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            a, b = tags[i], tags[j]
            m = dfs[a][["subject", "calib_base", "label_metric", "final_label"]].merge(
                dfs[b][["subject", "calib_base", "label_metric", "final_label"]],
                on=["subject", "calib_base"], how="outer", suffixes=(f"_{a}", f"_{b}"))
            m.to_csv(outdir / f"label_compare_{a}_vs_{b}.csv", index=False, encoding="utf-8-sig")
            la, lb = m[f"final_label_{a}"].fillna("missing"), m[f"final_label_{b}"].fillna("missing")
            print(f"\n{'=' * 100}\n[COMPARE] {a} vs {b} final_label 교차표 (행={a}, 열={b})")
            print(pd.crosstab(la, lb).to_string())
            both = la.isin(["good", "bad"]) & lb.isin(["good", "bad"])
            if both.sum():
                agree = float((la[both] == lb[both]).mean())
                try:
                    from sklearn.metrics import cohen_kappa_score
                    kappa = float(cohen_kappa_score(la[both], lb[both]))
                except Exception:  # noqa: BLE001
                    kappa = float("nan")
                print(f"[COMPARE] 둘 다 good/bad로 확정된 {int(both.sum())}개 중 일치율 {agree * 100:.1f}%, "
                      f"Cohen kappa {kappa:.2f}")
                flip = m[both & (la != lb)]
                if len(flip):
                    print(f"[COMPARE] 서로 반대로 라벨된 calibration {len(flip)}개:")
                    print(flip[["subject", "calib_base", f"final_label_{a}", f"final_label_{b}"]].to_string(index=False))
            print(f"[COMPARE] Saved: {outdir / f'label_compare_{a}_vs_{b}.csv'}")


# ============================================================
# main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="코드 1 결과(calib_sweep_all.csv)로 calibration good/bad 자동 라벨링")
    ap.add_argument("--sweep_csv", type=str, nargs="+", required=True)
    ap.add_argument("--tags", type=str, nargs="*", default=None, help="입력별 이름 (예: SOS TTA)")
    ap.add_argument("--outdir", type=str, default="1112_cali_label_outputs")

    ap.add_argument("--metric", type=str, default=None, help="라벨 기준 컬럼 (기본: beat_bal_acc)")
    ap.add_argument("--lower_is_better", action="store_true", help="metric이 낮을수록 좋은 경우 (예: sos_false_onsets)")

    ap.add_argument("--threshold_method", type=str, default="gmm", choices=["gmm", "otsu", "quantile", "fixed"])
    ap.add_argument("--gmm_conf", type=float, default=0.8, help="[gmm] good/bad 확정에 필요한 posterior")
    ap.add_argument("--min_n_gmm", type=int, default=15, help="[gmm] 이보다 적으면 otsu로 대체")
    ap.add_argument("--band", type=float, default=0.05, help="[otsu] 경계 ± 이 값은 ambiguous")
    ap.add_argument("--q_good", type=float, default=0.3, help="[quantile] 상위 비율 -> good")
    ap.add_argument("--q_bad", type=float, default=0.3, help="[quantile] 하위 비율 -> bad")
    ap.add_argument("--good_thr", type=float, default=None, help="[fixed] metric >= 이 값 -> good")
    ap.add_argument("--bad_thr", type=float, default=None, help="[fixed] metric <= 이 값 -> bad")

    ap.add_argument("--rel_good", type=float, default=0.05, help="subject 최고값과의 차이 <= 이 값 -> rel good")
    ap.add_argument("--rel_bad", type=float, default=0.15, help="subject 최고값과의 차이 >= 이 값 -> rel bad")
    ap.add_argument("--label_rule", type=str, default="consensus",
                    choices=["consensus", "absolute", "relative", "either_bad"])
    ap.add_argument("--bad_if_false_sos", action="store_true",
                    help="base 구간 SOS 오경보가 있으면 강제 bad (SOS 컬럼이 있는 입력만)")

    ap.add_argument("--min_eval_base_segs", type=int, default=1)
    ap.add_argument("--min_eval_apnea_segs", type=int, default=1)
    ap.add_argument("--min_eval_beats", type=int, default=30, help="[beat_* metric] 평가 beat 수 최소")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.rel_good >= args.rel_bad:
        ap.error("--rel_good 은 --rel_bad 보다 작아야 합니다.")
    tags = args.tags or [Path(p).parent.name or f"run{i + 1}" for i, p in enumerate(args.sweep_csv)]
    if len(tags) != len(args.sweep_csv):
        ap.error("--tags 개수는 --sweep_csv 개수와 같아야 합니다.")
    if len(set(tags)) != len(tags):
        tags = [f"{t}_{i + 1}" for i, t in enumerate(tags)]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "label_config.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "tags": tags}, f, ensure_ascii=False, indent=2)

    dfs = {}
    for path, tag in zip(args.sweep_csv, tags):
        dfs[tag] = label_one(path, tag, args)

    if len(dfs) >= 2:
        compare_runs(dfs, outdir)


if __name__ == "__main__":
    main()