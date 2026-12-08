#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
7_calib_model_confusion.py
캘브 모델 분류 성능 리포트: '정답 라벨(label_summary.json 기준)' vs '캘브 모델 판정'


[A] 후보 표 만들기 (예전 6번의 candidates.csv 부분)
  --sweep_dir 의 calib_sweep_all.csv : subject x 후보(cali, base1~3) 별 무호흡 정확도
  cali 파일이 없는 subject 는 base1 을 cali 로 간주 (--cali_fallback, 6번과 동일)

[B] 정답 라벨
  1112_cali_label.py 가 학습 라벨을 만들 때 쓴 기준을 그대로 적용한다 (label_summary.json).
  예) chunk_bal_acc >= abs_good_cut -> good, <= abs_bad_cut -> bad, 사이 -> ambiguous (평가에서 제외), 값 없음 -> excluded
  평가 구간 수가 부족한 후보(label_config.json 의 min_eval_base_segs / min_eval_apnea_segs / min_eval_beats)도 excluded
  학습 데이터(선택): cv_predictions.csv 의 label 컬럼 (같은 기준으로 만든 학습 라벨) + 사람 단위 교차검증 예측 p_logreg

[C] 캘브 모델 판정
  후보 파일(<segments_data_root>/<subject>/raw/<cali|baseN>.csv) 앞 --calib_seconds 초로 feature 계산
  -> calib_classifier.joblib -> p_good. p_good >= threshold -> good. threshold 는 --threshold, 없으면 모델 값.

결과 (good = positive 로 계산)
  accuracy, balanced accuracy, good 재현율(민감도), bad 검출률(특이도), good 정밀도, bad 정밀도, F1(good), AUC
  -> 모두 사람 단위 bootstrap 95% CI (같은 사람의 calibration 여러 개는 독립이 아니므로)
  혼동행렬: 전체 / 자세별(lay, stand) / 후보별(cali, base1, ...)  + ambiguous 가 어떻게 판정됐는지
  threshold 를 바꿨을 때의 표

출력 (--outdir)
  report.png              : 한 장 요약 (혼동행렬, 지표+CI, ROC, p_good 분포, threshold 곡선)
  confusion_posture.png   : 자세별 혼동행렬 (lay / stand)
  confusion_candidate.png : 전체 + 후보별 혼동행렬 (all / cali / base1 / base2 / base3)
  confusion_all.png       : 전체 데이터(cali+base1~3 합침) 혼동행렬 하나
  metrics.csv             : 데이터셋 x 그룹별 지표 + CI
  confusion_matrix.csv    : 혼동행렬 (ambiguous 포함 3x2)
  threshold_table.csv     : threshold 별 성능
  labeled_rows.csv        : 행마다 정답 / p_good / 판정 / 맞음 여부
  candidates.csv          : subject x 후보 = 무호흡 지표 + 정답 + p_good + 판정 + feature (예전 6번 출력과 같은 내용)

실행 예시
  python 7_calib_model_confusion.py ^
      --sweep_dir 5_test_sweep_TTA ^
      --segments_data_root "C:\\...\\watch7_pyppgdb_algorithm" ^
      --label_summary 2_cali_label_outputs_only_part1/chunk_only_abs/TTA/label_summary.json ^
      --model 4_calib_classifier_chunk/calib_classifier.joblib ^
      --train_cv 4_calib_classifier_chunk/cv_predictions.csv ^
      --test_module test_code_v1.py ^
      --outdir 7_calib_model_confusion_chunk
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
import joblib  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_features as cf  # noqa: E402

C_GOOD, C_BAD = "#2a78d6", "#eb6834"
C_TRAIN, C_TEST = "#898781", "#2a78d6"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seqblue", ["#f4f7fd", "#9fc2ef", "#2a78d6", "#123f80"])
METRICS = [("accuracy", "accuracy"), ("bal_acc", "balanced\nacc"), ("good_recall", "good\nrecall"),
           ("bad_recall", "bad\nrecall"), ("good_precision", "good\nprecision"),
           ("bad_precision", "bad\nprecision"), ("f1_good", "F1\n(good)"), ("auc", "AUC")]
METRIC_KO = {"accuracy": "정확도", "bal_acc": "balanced acc", "good_recall": "good 재현율(민감도)",
             "bad_recall": "bad 검출률(특이도)", "good_precision": "good 정밀도", "bad_precision": "bad 정밀도",
             "f1_good": "F1(good)", "auc": "AUC"}


def person_of(subject: str) -> str:
    p = str(subject).split("_")
    return f"{p[0]}_{p[1]}" if len(p) >= 2 else str(subject)


def posture_of(subject: str) -> str:
    last = str(subject).split("_")[-1].lower()
    return last if last in ("l", "s") else "?"


# ============================================================
# [A] 후보 표: sweep 결과 읽기 (예전 6번)
# ============================================================

def load_sweep(sweep_dir: Path, order: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_csv(sweep_dir / "calib_sweep_all.csv", encoding="utf-8-sig")
    seg_p = sweep_dir / "calib_sweep_segments_all.csv"
    seg = pd.read_csv(seg_p, encoding="utf-8-sig") if seg_p.exists() and seg_p.stat().st_size > 5 else pd.DataFrame()
    s = s[s["calib_base"].isin(order)].copy()
    if "person_id" not in s.columns:
        s["person_id"] = s["subject"].map(person_of)
    return s, seg


def add_fair_metrics(s: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """정답 기준 지표가 <mode>_apnea_det / <mode>_base_fa_10m 일 때만 필요 (segment 결과로 계산)."""
    if not len(seg):
        return s
    seg = seg.copy()
    seg = seg[seg["evaluated"].astype(str).str.lower().isin(["true", "1"])]
    seg["pred"] = pd.to_numeric(seg["pred_label"], errors="coerce").fillna(0).astype(int)
    seg["gt"] = pd.to_numeric(seg["gt_label"], errors="coerce").astype(int)
    seg["dur_min"] = (pd.to_numeric(seg["t_end_sec"]) - pd.to_numeric(seg["t_start_sec"])) / 60.0
    rows = []
    for (subj, cb, mode), g in seg.groupby(["subject", "calib_base", "mode"]):
        ap_, bs = g[g["gt"] == 1], g[g["gt"] == 0]
        rows.append({"subject": subj, "calib_base": cb,
                     f"{mode}_apnea_det": float((ap_["pred"] == 1).mean()) if len(ap_) else np.nan,
                     f"{mode}_base_fa_10m": float((bs["pred"] == 1).sum() / bs["dur_min"].sum() * 10)
                     if len(bs) and bs["dur_min"].sum() > 0 else np.nan})
    if not rows:
        return s
    f = pd.DataFrame(rows).groupby(["subject", "calib_base"], as_index=False).first()
    return s.merge(f, on=["subject", "calib_base"], how="left")


def apply_cali_fallback(c: pd.DataFrame, fallback: Optional[str]) -> Tuple[pd.DataFrame, List[str]]:
    """cali 후보가 없는 subject는 fallback(기본 base1) 후보를 'cali'로 간주 (원래 이름은 orig_calib_base)."""
    c = c.copy()
    c["orig_calib_base"] = c["calib_base"]
    c["cali_source"] = ""
    replaced = []
    for subj, g in c.groupby("subject"):
        names = set(g["calib_base"])
        if "cali" in names:
            c.loc[g.index[g["calib_base"] == "cali"], "cali_source"] = "cali"
        elif fallback and fallback in names:
            idx = g.index[g["calib_base"] == fallback]
            c.loc[idx, "calib_base"] = "cali"
            c.loc[idx, "cali_source"] = f"{fallback}(대체)"
            replaced.append(subj)
    return c, replaced


# ============================================================
# [B] 정답 라벨
# ============================================================

def load_rule(path: str) -> Dict:
    p = Path(path)
    sm = json.load(open(p, encoding="utf-8"))
    if sm.get("label_rule", "absolute") != "absolute":
        print(f"[WARN] label_summary 의 규칙이 '{sm.get('label_rule')}' 입니다. 이 스크립트는 절대 기준(abs cut)만 적용합니다.")
    rule = {"metric": sm["metric"], "good_cut": float(sm["abs_good_cut"]), "bad_cut": float(sm["abs_bad_cut"]),
            "lower_is_better": bool(sm.get("lower_is_better", False)),
            "min_eval_base_segs": 1, "min_eval_apnea_segs": 1, "min_eval_beats": 30}
    cfg = p.parent.parent / "label_config.json"          # 학습 라벨 만들 때의 eligibility 기준
    if cfg.exists():
        a = json.load(open(cfg, encoding="utf-8")).get("args", {})
        for k in ("min_eval_base_segs", "min_eval_apnea_segs", "min_eval_beats"):
            if k in a:
                rule[k] = a[k]
    return rule


def relabel(v: pd.Series, rule: Dict) -> pd.Series:
    v = pd.to_numeric(v, errors="coerce")
    out = pd.Series("ambiguous", index=v.index, dtype=object)
    if rule["lower_is_better"]:
        out[v <= rule["good_cut"]] = "good"
        out[v >= rule["bad_cut"]] = "bad"
    else:
        out[v >= rule["good_cut"]] = "good"
        out[v <= rule["bad_cut"]] = "bad"
    out[v.isna()] = "excluded"
    return out


def truth_labels(s: pd.DataFrame, rule: Dict) -> pd.DataFrame:
    """절대 기준 라벨 + 평가 구간 수가 부족한 후보는 excluded (예전 6번 eligibility 와 동일)."""
    s = s.copy()
    reason = pd.Series("", index=s.index, dtype=object)
    for col, thr, tag in (("n_eval_base_segs", rule["min_eval_base_segs"], "few_base_segs"),
                          ("n_eval_apnea_segs", rule["min_eval_apnea_segs"], "few_apnea_segs")):
        if thr and col in s.columns:
            reason[(reason == "") & (pd.to_numeric(s[col], errors="coerce").fillna(0) < thr)] = tag
    if rule["metric"].startswith("beat_") and rule["min_eval_beats"]:
        for col in ("beat_n_eval_base", "beat_n_eval"):
            if col in s.columns:
                reason[(reason == "") & (pd.to_numeric(s[col], errors="coerce").fillna(0) < rule["min_eval_beats"])] = \
                    "few_eval_beats"
    s["truth"] = relabel(s[rule["metric"]], rule)
    s.loc[reason != "", "truth"] = "excluded"
    s["truth_reason"] = reason
    return s


# ============================================================
# [C] 캘브 모델 판정
# ============================================================

def judge_candidates(s: pd.DataFrame, bundle: Dict, mod, raw_dirs: Dict[str, Path], args, thr: float) -> pd.DataFrame:
    feats = bundle["features"]
    fs = float(mod.FS)
    out = []
    for _, r in s[["subject", "calib_base"]].drop_duplicates().iterrows():
        rec = {"subject": r["subject"], "calib_base": r["calib_base"], "p_good": np.nan, "decision": "판정불가",
               "judge_note": ""}
        rd = raw_dirs.get(str(r["subject"]))
        path = rd / f"{r['calib_base']}.csv" if rd is not None else None
        if path is None or not path.is_file():
            rec["judge_note"] = "파일 없음"
            out.append(rec)
            continue
        raw = cf.read_cut(path)
        rec["file_sec"] = round(len(raw) / fs, 1)
        if args.calib_seconds and args.calib_seconds > 0:
            raw = raw[: int(round(args.calib_seconds * fs))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fv, log = cf.compute_features(mod, raw, min_beats=bundle["min_beats"])
        x = np.array([fv.get(f, np.nan) for f in feats], dtype=float)
        rec.update({f: x[i] for i, f in enumerate(feats)})
        rec["n_beats"] = log["n_beats"]
        rec["module_match"] = log.get("module_match")
        if log["n_beats"] < bundle["min_beats"] or not np.isfinite(x).any():
            rec["judge_note"] = f"beat {log['n_beats']}개"
            out.append(rec)
            continue
        rng = bundle.get("train_range", {})
        out_rng = [f for f, v in zip(feats, x) if f in rng and np.isfinite(v) and not (rng[f][0] <= v <= rng[f][1])]
        rec["judge_note"] = ("학습 범위 밖: " + ",".join(out_rng)) if out_rng else ""
        p = float(bundle["pipeline"].predict_proba(x.reshape(1, -1))[0, 1])
        rec["p_good"] = p
        rec["decision"] = "good" if p >= thr else "bad"
        out.append(rec)
    return pd.DataFrame(out)


def build_test(args, rule: Dict, bundle: Dict, thr: float, out: Path) -> pd.DataFrame:
    """sweep 결과 + 정답 + 캘브 판정 -> 테스트 후보 표 (예전 6번 candidates.csv)."""
    s, seg = load_sweep(Path(args.sweep_dir), args.calib_order)
    if not len(s):
        raise SystemExit(f"{args.sweep_dir} 에 {args.calib_order} 후보 결과가 없습니다.")
    if rule["metric"] not in s.columns:
        s = add_fair_metrics(s, seg)
    if rule["metric"] not in s.columns:
        raise ValueError(f"sweep 결과에 정답 기준 지표 '{rule['metric']}' 컬럼이 없습니다.")
    print(f"[DATA] 테스트 subject {s['subject'].nunique()}개 (사람 {s['person_id'].nunique()}명), 후보 행 {len(s)}개: "
          f"{s['calib_base'].value_counts().reindex(args.calib_order).fillna(0).astype(int).to_dict()}")

    s = truth_labels(s, rule)
    feat_path = args.test_module or bundle.get("test_module")
    mod = cf.load_module(feat_path)
    print(f"[MODEL] {args.model}  feature {bundle['features']}  (판정 구간 앞 {args.calib_seconds:.0f}초, "
          f"feature 모듈 {feat_path})")
    j = judge_candidates(s, bundle, mod, cf.find_segment_raw_dirs(args.segments_data_root), args, thr)
    c = s.merge(j, on=["subject", "calib_base"], how="left")
    c["decision"] = c["decision"].fillna("판정불가")
    c, replaced = apply_cali_fallback(c, None if args.cali_fallback == "none" else args.cali_fallback)
    n_subj, n_real = c["subject"].nunique(), int((c["cali_source"] == "cali").sum())
    print(f"[CALI] subject {n_subj}개 중 cali 파일 있음 {n_real}개, {args.cali_fallback}를 cali로 대체 {len(replaced)}개")

    long_cali = c[(c["cali_source"] == "cali") & (pd.to_numeric(c.get("file_sec"), errors="coerce") > args.calib_seconds + 5)]
    if len(long_cali):
        print(f"[WARN] cali 파일이 {args.calib_seconds:.0f}초보다 긴 subject {len(long_cali)}개: 캘브 모델은 앞 "
              f"{args.calib_seconds:.0f}초로 판정, sweep은 파일 전체로 calibration "
              f"(맞추려면 sweep을 --calib_max_seconds {args.calib_seconds:.0f} 로)")
    if "module_match" in c and (c["module_match"] == False).any():  # noqa: E712
        print("[WARN] feature 계산 모듈의 beat 추출이 학습 때와 다른 파일이 있습니다 (module_match=False). --test_module 확인")

    c["_o"] = c["calib_base"].map({k: i for i, k in enumerate(args.calib_order)})
    c = c.sort_values(["subject", "_o"]).drop(columns="_o").reset_index(drop=True)
    c["posture"] = c["subject"].map(posture_of)
    keep = ["subject", "person_id", "posture", "calib_base", "orig_calib_base", "cali_source", rule["metric"],
            "truth", "truth_reason", "p_good", "decision", "judge_note", "file_sec", "n_beats"] + \
           [f for f in bundle["features"] if f in c.columns]
    c[[k for k in keep if k in c.columns]].to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")

    c["p"] = pd.to_numeric(c["p_good"], errors="coerce")
    c["dataset"] = "test"
    return c


def load_train(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig")
    d["truth"] = d["label"].astype(str).str.lower()
    d["p"] = pd.to_numeric(d["p_logreg"], errors="coerce")
    d["posture"] = d["subject"].map(posture_of)
    d["person_id"] = d["subject"].map(person_of) if "person_id" not in d.columns else d["person_id"]
    d["dataset"] = "train (person-CV)"
    return d


# ============================================================
# 지표
# ============================================================

def metrics_of(y: np.ndarray, p: np.ndarray, thr: float) -> Dict:
    pred = (p >= thr).astype(int)
    tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
    tn, fp = int(((pred == 0) & (y == 0)).sum()), int(((pred == 1) & (y == 0)).sum())
    n = tp + fn + tn + fp

    def r(a, b):
        return a / b if b else np.nan

    gr, br, gp = r(tp, tp + fn), r(tn, tn + fp), r(tp, tp + fp)
    return {"n": n, "n_good": tp + fn, "n_bad": tn + fp, "TP": tp, "FN": fn, "TN": tn, "FP": fp,
            "accuracy": r(tp + tn, n), "bal_acc": np.nanmean([gr, br]) if n else np.nan,
            "good_recall": gr, "bad_recall": br, "good_precision": gp, "bad_precision": r(tn, tn + fn),
            "f1_good": r(2 * gp * gr, gp + gr) if np.isfinite(gp) and np.isfinite(gr) else np.nan,
            "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan}


def boot_ci(y, p, person, thr, n_boot, seed) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    ps = np.unique(person)
    out = {k: (np.nan, np.nan) for k, _ in METRICS}
    if len(ps) < 3:
        return out
    by = {q: np.flatnonzero(person == q) for q in ps}
    sims = {k: [] for k, _ in METRICS}
    for _ in range(n_boot):
        idx = np.concatenate([by[q] for q in rng.choice(ps, len(ps), replace=True)])
        m = metrics_of(y[idx], p[idx], thr)
        for k, _ in METRICS:
            if np.isfinite(m[k]):
                sims[k].append(m[k])
    for k, _ in METRICS:
        if len(sims[k]) > n_boot * 0.5:
            out[k] = (float(np.percentile(sims[k], 2.5)), float(np.percentile(sims[k], 97.5)))
    return out


def evaluate(d: pd.DataFrame, thr: float, args) -> pd.DataFrame:
    rows = []
    groups = [("ALL", d)]
    groups += [(f"posture_{p}", d[d["posture"] == p]) for p in ("l", "s") if (d["posture"] == p).any()]
    if "calib_base" in d.columns:
        groups += [(f"calib_{k}", g) for k, g in d.groupby("calib_base", sort=False)]
    for name, g in groups:
        ok = g[g["truth"].isin(["good", "bad"]) & g["p"].notna()]
        if not len(ok):
            continue
        y = (ok["truth"] == "good").astype(int).to_numpy()
        p = ok["p"].to_numpy(dtype=float)
        m = metrics_of(y, p, thr)
        ci = boot_ci(y, p, ok["person_id"].to_numpy(), thr, args.n_boot, args.seed) if name == "ALL" or args.ci_all \
            else {k: (np.nan, np.nan) for k, _ in METRICS}
        rec = {"dataset": d["dataset"].iloc[0], "group": name, "threshold": thr,
               "n_persons": ok["person_id"].nunique(), **m}
        for k, _ in METRICS:
            rec[f"{k}_ci_low"], rec[f"{k}_ci_high"] = ci[k]
        rows.append(rec)
    return pd.DataFrame(rows)


def confusion_3x2(d: pd.DataFrame, thr: float) -> pd.DataFrame:
    ok = d[d["p"].notna() & d["truth"].isin(["good", "bad", "ambiguous"])]
    pred = np.where(ok["p"] >= thr, "pred_good", "pred_bad")
    ct = pd.crosstab(ok["truth"], pred).reindex(index=["good", "bad", "ambiguous"],
                                                columns=["pred_good", "pred_bad"]).fillna(0).astype(int)
    ct.insert(0, "dataset", d["dataset"].iloc[0])
    return ct


def threshold_table(d: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    ok = d[d["truth"].isin(["good", "bad"]) & d["p"].notna()]
    y = (ok["truth"] == "good").astype(int).to_numpy()
    p = ok["p"].to_numpy(dtype=float)
    t = pd.DataFrame([{"threshold": float(th), **metrics_of(y, p, th)} for th in grid])
    t.insert(0, "dataset", d["dataset"].iloc[0])
    return t


# ============================================================
# 플롯
# ============================================================

def _style(ax):
    ax.set_facecolor(SURF)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8)


def draw_cm(ax, m: Dict, title: str, small: bool = False):
    """행 = 정답, 열 = 판정. 칸 = 개수 + 행 기준 %(정답 중 몇 %가 그렇게 판정됐나). 색 = 행 기준 %."""
    cm = np.array([[m["TP"], m["FN"]], [m["FP"], m["TN"]]], dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
    ax.imshow(pct, cmap=SEQ, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            correct = i == j
            ax.text(j, i, f"{int(cm[i, j])}\n{pct[i, j]:.0%}", ha="center", va="center",
                    fontsize=9 if small else 12, fontweight="bold" if correct else "normal",
                    color="#ffffff" if pct[i, j] > 0.55 else INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pred good", "pred bad"], fontsize=7.5 if small else 8.5, color=INK2)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"true good\n(n={int(row[0, 0])})", f"true bad\n(n={int(row[1, 0])})"],
                       fontsize=7.5 if small else 8.5, color=INK2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=8.5 if small else 9.5, color=INK)


def plot_report(datasets: Dict[str, pd.DataFrame], mets: pd.DataFrame, tabs: pd.DataFrame, thr: float,
                out_png: str, metric_name: str):
    names = list(datasets)
    fig = plt.figure(figsize=(15, 9.6))
    fig.patch.set_facecolor(SURF)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1, 1.35, 1], hspace=0.42, wspace=0.32)

    # (1) 혼동행렬: 데이터셋별
    sub = gs[0, 0].subgridspec(len(names), 1, hspace=0.6)
    for i, nm in enumerate(names):
        ax = fig.add_subplot(sub[i, 0])
        r = mets[(mets["dataset"] == nm) & (mets["group"] == "ALL")].iloc[0]
        draw_cm(ax, r, f"{nm}: accuracy {r['accuracy']:.0%}, balanced {r['bal_acc']:.0%}", small=len(names) > 1)

    # (2) 지표 + 95% CI
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(len(METRICS))
    w = 0.8 / len(names)
    cols = [C_TEST] if len(names) == 1 else [C_TRAIN, C_TEST]
    for i, nm in enumerate(names):
        r = mets[(mets["dataset"] == nm) & (mets["group"] == "ALL")].iloc[0]
        vals = np.array([r[k] for k, _ in METRICS], dtype=float)
        lo = np.array([r[f"{k}_ci_low"] for k, _ in METRICS], dtype=float)
        hi = np.array([r[f"{k}_ci_high"] for k, _ in METRICS], dtype=float)
        xs = x - 0.4 + w * (i + 0.5)
        ax.bar(xs, vals, width=w * 0.86, color=cols[i], label=nm, zorder=2)
        err = np.vstack([vals - lo, hi - vals])
        okm = np.isfinite(err).all(axis=0)
        ax.errorbar(xs[okm], vals[okm], yerr=err[:, okm], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5, zorder=3)
        for xx, v in zip(xs, vals):
            if np.isfinite(v):
                ax.text(xx, 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5,
                        color="#ffffff" if cols[i] == C_TEST else INK, zorder=4, rotation=90)
    ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in METRICS], fontsize=7, color=INK2)
    ax.set_ylim(0, 1.05)
    ax.set_title("Metrics (good = positive), person-bootstrap 95% CI", fontsize=9.5, color=INK)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(names))
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    _style(ax)

    # (3) ROC
    ax = fig.add_subplot(gs[0, 2])
    for i, nm in enumerate(names):
        d = datasets[nm]
        ok = d[d["truth"].isin(["good", "bad"]) & d["p"].notna()]
        y = (ok["truth"] == "good").astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, ok["p"])
        r = mets[(mets["dataset"] == nm) & (mets["group"] == "ALL")].iloc[0]
        ax.plot(fpr, tpr, color=cols[i], linewidth=2,
                label=f"{nm}: AUC {r['auc']:.2f} [{r['auc_ci_low']:.2f}, {r['auc_ci_high']:.2f}]")
        ax.plot(1 - r["bad_recall"], r["good_recall"], "o", color=cols[i], markersize=8, markeredgecolor=SURF,
                markeredgewidth=1.5, zorder=4)
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
    ax.set_xlabel("1 - bad recall (bad judged good)", fontsize=8, color=INK2)
    ax.set_ylabel("good recall", fontsize=8, color=INK2)
    ax.set_title(f"ROC (dot = threshold {thr:.2f})", fontsize=9.5, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.grid(color=GRID, linewidth=0.6)
    _style(ax)

    # (4) p_good 분포 (마지막 데이터셋 = test)
    ax = fig.add_subplot(gs[1, 0])
    rng = np.random.default_rng(0)
    d = datasets[names[-1]]
    labs = [("good", C_GOOD), ("bad", C_BAD), ("ambiguous", MUTED)]
    for i, (lab, col) in enumerate(labs):
        p = d.loc[(d["truth"] == lab) & d["p"].notna(), "p"].to_numpy()
        if not len(p):
            continue
        ax.boxplot([p], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": col + "33", "edgecolor": col}, medianprops={"color": INK})
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(p)), p, s=10, color=col, alpha=0.8, edgecolor=SURF,
                   linewidth=0.3, zorder=3)
    ax.axhline(thr, color=INK, linestyle="--", linewidth=1)
    ax.text(2.88, thr, f"thr {thr:.2f}", va="bottom", ha="right", fontsize=7.5, color=INK2)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"true {lab}\n(n={int((d['truth'] == lab).sum())})" for lab, _ in labs], fontsize=8, color=INK2)
    ax.set_xlim(-0.6, 2.9)
    ax.set_ylabel("p_good", fontsize=8, color=INK2)
    ax.set_title(f"{names[-1]}: p_good by true label ({metric_name} rule)", fontsize=9.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    _style(ax)

    # (5) threshold 곡선 (test)
    ax = fig.add_subplot(gs[1, 1])
    t = tabs[tabs["dataset"] == names[-1]]
    for col_, lab, c in (("good_recall", "good recall", C_GOOD), ("bad_recall", "bad recall", C_BAD),
                         ("good_precision", "good precision", "#1baf7a"), ("bal_acc", "balanced acc", INK2)):
        ax.plot(t["threshold"], t[col_], color=c, linewidth=2 if col_ != "bal_acc" else 1.4,
                linestyle="-" if col_ != "bal_acc" else "--", label=lab)
    ax.axvline(thr, color=INK, linewidth=1)
    ax.text(thr, 1.03, f"current {thr:.2f}", ha="center", fontsize=7.5, color=INK2)
    lo_, hi_ = d["p"].quantile(0.02), d["p"].quantile(0.98)
    ax.set_xlim(max(0, lo_ - 0.03), min(1, hi_ + 0.03))
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("threshold on p_good", fontsize=8, color=INK2)
    ax.set_title(f"{names[-1]}: trade-off by threshold", fontsize=9.5, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    ax.grid(color=GRID, linewidth=0.6)
    _style(ax)

    # (6) 그룹별 balanced acc / AUC (test)
    ax = fig.add_subplot(gs[1, 2])
    g = mets[(mets["dataset"] == names[-1]) & (mets["group"] != "ALL")]
    if len(g):
        yy = np.arange(len(g))
        ax.barh(yy - 0.2, g["bal_acc"], height=0.38, color=C_GOOD, label="balanced acc")
        ax.barh(yy + 0.2, g["auc"], height=0.38, color="#9fc2ef", label="AUC")
        for i, (_, r) in enumerate(g.iterrows()):
            ax.text(1.01, i, f"n={int(r['n'])} (g{int(r['n_good'])}/b{int(r['n_bad'])})", fontsize=7, color=INK2,
                    va="center", transform=ax.get_yaxis_transform())
        ax.set_yticks(yy)
        ax.set_yticklabels([group_label(s) for s in g["group"]], fontsize=8, color=INK)
        ax.invert_yaxis()
        ax.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
        ax.set_xlim(0, 1)
        ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    ax.set_title(f"{names[-1]}: by posture / candidate", fontsize=9.5, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    _style(ax)

    fig.suptitle(f"Calibration model vs true label ({metric_name} absolute rule)   |   threshold {thr:.2f}",
                 fontsize=12, color=INK, y=0.995)
    plt.savefig(out_png, dpi=140, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)


def group_label(g: str) -> str:
    if g == "ALL":
        return "all (cali+base1~3)"
    return g.replace("posture_l", "lay").replace("posture_s", "stand").replace("calib_", "")


def plot_breakdown(d: pd.DataFrame, mets: pd.DataFrame, prefix: str, out_png: str, title: str,
                   add_all: bool = False):
    """그룹(prefix 로 시작) 별 혼동행렬을 한 줄로 그린 png 하나. add_all=True 면 전체(ALL)를 맨 앞에 추가.
    prefix="ALL" 이면 전체 데이터 혼동행렬 하나만 그린다."""
    m = mets[mets["dataset"] == d["dataset"].iloc[0]]
    g = m[m["group"] == "ALL"] if prefix == "ALL" else m[m["group"].str.startswith(prefix)]
    if add_all and prefix != "ALL":
        g = pd.concat([m[m["group"] == "ALL"], g])
    if not len(g):
        return
    n = len(g)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.4), squeeze=False)
    fig.patch.set_facecolor(SURF)
    for ax, (_, r) in zip(axes.ravel(), g.iterrows()):
        auc = f", AUC {r['auc']:.2f}" if pd.notna(r["auc"]) else ""
        draw_cm(ax, r, f"{group_label(r['group'])}: bal {r['bal_acc']:.0%}{auc}", small=True)
    head = f"{d['dataset'].iloc[0]}: confusion matrix by {title}"
    fig.suptitle(head + ("\n(row % = of true label)" if n == 1 else " (row % = of true label)"),
                 fontsize=10.5, color=INK)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


# ============================================================
# main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="캘브 모델 판정 vs 정답 라벨: 정확도 / 혼동행렬 / ROC 리포트 (5번 sweep 결과에서 바로)")
    ap.add_argument("--sweep_dir", required=True, help="5_test_sweep.py 결과 폴더 (calib_sweep_all.csv)")
    ap.add_argument("--segments_data_root", required=True, help="<subject>/raw/<cali|baseN>.csv 루트 (캘브 feature 계산용)")
    ap.add_argument("--label_summary", required=True, help="학습 라벨의 label_summary.json (정답 기준)")
    ap.add_argument("--model", required=True, help="calib_classifier.joblib")
    ap.add_argument("--test_module", default=None, help="캘브 feature 계산 모듈 (기본: 모델 학습 때 쓴 모듈)")
    ap.add_argument("--train_cv", default=None, help="(선택) 4_train_calib_classifier.py 의 cv_predictions.csv")
    ap.add_argument("--threshold", type=float, default=None, help="직접 지정 (기본: 모델 값)")
    ap.add_argument("--calib_seconds", type=float, default=90.0, help="캘브 판정에 쓸 후보 파일 앞 길이 (학습 = 90초)")
    ap.add_argument("--calib_order", nargs="+", default=["cali", "base1", "base2", "base3"], help="평가할 후보 이름")
    ap.add_argument("--cali_fallback", default="base1",
                    help="cali 파일이 없는 subject에서 cali 로 간주할 후보 (기본 base1, 'none'이면 대체 안 함)")
    ap.add_argument("--ci_all", action="store_true", help="자세별/후보별 그룹에도 bootstrap CI 계산 (느림)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="7_calib_model_confusion_outputs")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rule = load_rule(args.label_summary)
    cmp_g, cmp_b = ("<=", ">=") if rule["lower_is_better"] else (">=", "<=")
    print(f"[TRUTH] {rule['metric']} {cmp_g} {rule['good_cut']:.3f} -> good / {cmp_b} {rule['bad_cut']:.3f} -> bad / "
          f"사이 -> ambiguous (평가 제외)")

    bundle = joblib.load(args.model)
    thr = args.threshold if args.threshold is not None else float(bundle["threshold"])
    src = "직접 지정" if args.threshold is not None else f"모델 ({args.model})"
    print(f"[THRESHOLD] {thr:.3f} ({src})  ->  p_good >= {thr:.3f} 이면 good 판정")

    datasets: Dict[str, pd.DataFrame] = {}
    if args.train_cv:
        tr = load_train(args.train_cv)
        datasets[tr["dataset"].iloc[0]] = tr
    te = build_test(args, rule, bundle, thr, out)
    datasets["test"] = te

    mets = pd.concat([evaluate(d, thr, args) for d in datasets.values()], ignore_index=True)
    cms = pd.concat([confusion_3x2(d, thr) for d in datasets.values()])
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    tabs = pd.concat([threshold_table(d, grid) for d in datasets.values()], ignore_index=True)
    mets.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    cms.to_csv(out / "confusion_matrix.csv", encoding="utf-8-sig")
    tabs.to_csv(out / "threshold_table.csv", index=False, encoding="utf-8-sig")
    rows = pd.concat(datasets.values(), ignore_index=True)
    rows["pred"] = np.where(rows["p"].isna(), "판정불가", np.where(rows["p"] >= thr, "good", "bad"))
    rows["correct"] = np.where(rows["truth"].isin(["good", "bad"]) & rows["pred"].isin(["good", "bad"]),
                               rows["truth"] == rows["pred"], np.nan)
    keep = [c for c in ["dataset", "subject", "person_id", "posture", "calib_base", rule["metric"], "truth", "p",
                        "pred", "correct"] if c in rows.columns]
    rows[keep].rename(columns={"p": "p_good"}).to_csv(out / "labeled_rows.csv", index=False, encoding="utf-8-sig")

    plot_report(datasets, mets, tabs, thr, str(out / "report.png"), rule["metric"])
    plot_breakdown(te, mets, "posture_", str(out / "confusion_posture.png"), "posture (lay / stand)")
    plot_breakdown(te, mets, "calib_", str(out / "confusion_candidate.png"), "calibration candidate", add_all=True)
    plot_breakdown(te, mets, "ALL", str(out / "confusion_all.png"), "all data")

    # ---- 콘솔 ----
    print("\n" + "=" * 100)
    for nm, d in datasets.items():
        r = mets[(mets["dataset"] == nm) & (mets["group"] == "ALL")].iloc[0]
        print(f"[{nm}] 정답 good {int(r['n_good'])} / bad {int(r['n_bad'])} (사람 {int(r['n_persons'])}명)")
        print("  혼동행렬 (행 = 정답, 열 = 캘브 모델 판정)")
        print(f"                 판정 good  판정 bad")
        print(f"    정답 good   {int(r['TP']):8d}  {int(r['FN']):8d}    <- good 재현율 {r['good_recall']:.2f}")
        print(f"    정답 bad    {int(r['FP']):8d}  {int(r['TN']):8d}    <- bad 검출률 {r['bad_recall']:.2f}")
        cm3 = cms[cms["dataset"] == nm]
        if "ambiguous" in cm3.index and cm3.loc["ambiguous", ["pred_good", "pred_bad"]].sum():
            a = cm3.loc["ambiguous"]
            print(f"    (ambiguous  {int(a['pred_good']):8d}  {int(a['pred_bad']):8d}    <- 평가 제외, 참고)")
        print("  지표 [사람 bootstrap 95% CI]")
        for k, _ in METRICS:
            ci = f"[{r[f'{k}_ci_low']:.2f}, {r[f'{k}_ci_high']:.2f}]" if pd.notna(r[f"{k}_ci_low"]) else ""
            print(f"    {METRIC_KO[k]:20s} {r[k]:.3f} {ci}")
        g = mets[(mets["dataset"] == nm) & (mets["group"] != "ALL")]
        if len(g):
            print("  그룹별:   " + "  |  ".join(
                f"{group_label(x['group'])} n={int(x['n'])} "
                f"bal {x['bal_acc']:.2f} AUC {x['auc']:.2f}" if pd.notna(x["auc"]) else
                f"{group_label(x['group'])} n={int(x['n'])} bal {x['bal_acc']:.2f}"
                for _, x in g.iterrows()))
        print("-" * 100)
    print("읽는 법: 정답 good 중 good으로 판정된 비율 = good 재현율, 정답 bad 중 bad로 판정된 비율 = bad 검출률,")
    print("        good으로 판정된 것 중 진짜 good 비율 = good 정밀도. 0.5 점선 = 우연 수준(balanced acc / AUC 기준).")
    print("=" * 100)
    print(f"Saved: {out / 'report.png'}, {out / 'confusion_posture.png'}, {out / 'confusion_candidate.png'}, {out / 'confusion_all.png'}, metrics.csv, confusion_matrix.csv, "
          f"threshold_table.csv, labeled_rows.csv, candidates.csv")


if __name__ == "__main__":
    main()