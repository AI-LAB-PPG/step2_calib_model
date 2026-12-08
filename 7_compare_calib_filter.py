#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
8_compare_calib_filter.py
기존 무호흡 정확도(beat / chunk) vs 캘브 모델로 bad calibration 세션을 걸러낸 뒤의 정확도 비교
-> 캘브 모델이 실제로 쓸모 있는지 판단

흐름 (세션 = test 파일 1개 = calibration 1개)
  1) 기존 test 코드와 완전히 같은 방식으로 무호흡 추론 + 정확도
       - test 파일 수집: *ppg_green_part1.csv (있으면) / *ppg_green.csv, part2 이상 무시
       - GT: --gt_root 아래 같은 이름 폴더의 cali/base/apnea 조각
       - calibration: cali 있으면 cali, 없으면 base1 (beat 모듈의 run_single 그대로 호출)
       - beat 정확도  : beat 모듈 evaluate_beatwise   (run_single 결과 그대로)
       - chunk 정확도 : chunk 모듈 evaluate_chunkwise (같은 예측 결과에 적용 -> 추론은 1번만)
  2) 그 세션의 calibration 구간(cali 또는 base1 조각 파일) 앞 --calib_seconds(90초)로
     캘브 모델 판정 -> p_good, good / bad
  3) 비교
       기존(전체 세션)  vs  필터 후(good 판정 세션만)  vs  제외된 쪽(bad 판정 세션)
       지표: pooled (세션들의 TP/TN/FP/FN 합산) / macro (세션별 지표 평균)
             balanced accuracy, accuracy, recall(apnea 검출), specificity
  4) 판단 기준 (대표 지표 --primary, 기본 pooled_bal_acc)
       (a) gain      : 필터 후 - 기존 > 0
       (b) CI        : 사람 단위 bootstrap 95% CI 하한 > 0
       (c) p_random  : 같은 개수 세션을 무작위로 뺐을 때보다 좋음  (< --alpha)
       (d) p_posture : 자세(l/s)별로 같은 개수를 무작위로 뺐을 때보다 좋음 (< --alpha)
                       -> stand 세션만 골라 빼서 오른 것이면 '자세 규칙으로 충분'
       (e) coverage  : 남은 세션 비율 >= --min_coverage
       + 비교 규칙 posture_stand (stand 세션 전부 제외) 결과도 같이 출력
       + p_good 과 세션 정확도의 순위 상관 (Spearman): p_good이 높을수록 실제로 정확한가

필요 파일 (같은 폴더 또는 경로 지정)
  --beat_module   beat_accuracy_real_test.py   (추론 + beat 평가)
  --chunk_module  chunk_accuracy_real_test.py  (chunk 평가)
  --calib_features calib_features.py           (캘브 모델 feature 계산, 학습/6_eval 과 같은 모듈)
  --calib_model   calib_classifier.joblib      (4_train_calib_classifier.py 결과)

실행 예시
  python 8_compare_calib_filter.py ^
      --test_root "워치7 숨참기 데이터" ^
      --gt_root "C:\\...\\watch7_pyppgdb_algorithm" ^
      --model_path "output_train\\best_c_stream_change_model.pt" ^
      --calib_model 4_calib_classifier_chunk\\calib_classifier.joblib ^
      --test_module "C:\\...\\step1_apnea_model\\test_code.py" ^
      --outdir 8_compare_calib_filter_chunk
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import joblib
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
UNITS = ["beat", "chunk"]
MEASURES = ["pooled_bal_acc", "pooled_acc", "pooled_recall", "pooled_spec", "macro_bal_acc", "macro_acc"]
MEASURE_KO = {
    "pooled_bal_acc": "pooled balanced acc", "pooled_acc": "pooled accuracy",
    "pooled_recall": "pooled recall(apnea 검출)", "pooled_spec": "pooled specificity",
    "macro_bal_acc": "macro balanced acc (세션 평균)", "macro_acc": "macro accuracy (세션 평균)",
}
C_KEEP, C_EXCL, INK, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


# ============================================================
# 모듈 로드
# ============================================================

def load_module(path: str, name: str):
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"module not found: {p}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                     # dataclass 가 module 을 찾을 수 있게 exec 전에 등록
    spec.loader.exec_module(mod)
    return mod


def _default(path_arg: Optional[str], filename: str) -> str:
    return path_arg if path_arg else str(HERE / filename)


def person_of(session: str) -> str:
    p = str(session).split("_")
    return f"{p[0]}_{p[1]}" if len(p) >= 2 else str(session)


def posture_of(session: str) -> str:
    last = str(session).split("_")[-1].lower()
    return last if last in ("l", "s") else "?"


# ============================================================
# 세션 1개: 기존 정확도 + 캘브 판정
# ============================================================

def find_cut_file(gt_dir: Optional[str], name: str) -> Optional[str]:
    if not gt_dir or not os.path.isdir(gt_dir):
        return None
    for f in os.listdir(gt_dir):
        if f.lower() == f"{name.lower()}.csv":
            return os.path.join(gt_dir, f)
    return None


def judge_calibration(cf, feat_mod, bundle, thr, raw_calib: np.ndarray, fs: float, args) -> Dict:
    rec = {"p_good": np.nan, "decision": "판정불가", "judge_note": "", "n_calib_beats": 0}
    raw = raw_calib[np.isfinite(raw_calib)] if raw_calib is not None else np.array([])
    rec["calib_judged_sec"] = round(min(len(raw) / fs, args.calib_seconds or len(raw) / fs), 1)
    if args.calib_seconds and args.calib_seconds > 0:
        raw = raw[: int(round(args.calib_seconds * fs))]
    if len(raw) < int(5 * fs):
        rec["judge_note"] = "calibration 신호가 너무 짧음"
        return rec
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fv, log = cf.compute_features(feat_mod, raw, min_beats=bundle["min_beats"])
    feats = bundle["features"]
    x = np.array([fv.get(f, np.nan) for f in feats], dtype=float)
    rec.update({f"feat_{f}": v for f, v in zip(feats, x)})
    rec["n_calib_beats"] = int(log.get("n_beats", 0))
    rec["module_match"] = log.get("module_match")
    if rec["n_calib_beats"] < bundle["min_beats"] or not np.isfinite(x).any():
        rec["judge_note"] = f"beat {rec['n_calib_beats']}개 (< {bundle['min_beats']})"
        return rec
    rng = bundle.get("train_range", {})
    out_rng = [f for f, v in zip(feats, x) if f in rng and np.isfinite(v) and not (rng[f][0] <= v <= rng[f][1])]
    rec["judge_note"] = ("학습 범위 밖: " + ",".join(out_rng)) if out_rng else ""
    p = float(bundle["pipeline"].predict_proba(x.reshape(1, -1))[0, 1])
    rec["p_good"] = p
    rec["decision"] = "good" if p >= thr else "bad"
    return rec


def unit_row(prefix: str, m: Optional[Dict], n_key: str) -> Dict:
    out = {f"{prefix}_n_eval": np.nan}
    if m is None:
        return out
    out[f"{prefix}_n_eval"] = m.get(n_key)
    for k in ("TP", "TN", "FP", "FN"):
        out[f"{prefix}_{k}"] = m.get(k)
    out[f"{prefix}_acc"] = m.get("accuracy")
    out[f"{prefix}_bal_acc"] = m.get("balanced_accuracy")
    out[f"{prefix}_recall"] = m.get("recall_sensitivity")
    out[f"{prefix}_spec"] = m.get("specificity")
    return out


def run_session(bm, cm, cf, feat_mod, bundle, thr, model, context_len, threshold_from_train, device,
                path: str, sess: str, sess_dir: str, cands: List[str], args) -> Dict:
    outdir = os.path.join(args.outdir, "sessions", sess_dir)
    res = bm.run_single(input_csv=path, outdir=outdir, args=args, model=model, context_len=context_len,
                        threshold_from_train=threshold_from_train, device=device, gt_dir_candidates=cands)
    sm = res["summary"]
    row = {"session": sess, "person_id": person_of(sess), "posture": posture_of(sess), "input_csv": path,
           "gt_dir": sm.get("gt_dir"), "calib_source": sm["calib_source"],
           "calib_start_sec": sm["calib_start_sec"], "calib_end_sec": sm["calib_end_sec"]}

    # ---- beat 정확도 (기존 그대로) ----
    row.update(unit_row("beat", res["beat_summary"], "num_evaluated_beats"))

    # ---- chunk 정확도: 같은 예측 결과에 chunk 모듈 평가 적용 ----
    chunk_summary = None
    if sm.get("ground_truth_segments"):
        segs = [bm.GTSegment(name=g["name"], label=int(g["label"]), t_start=float(g["t_start"]), t_end=float(g["t_end"]))
                for g in sm["ground_truth_segments"]]
        pred_df = pd.read_csv(os.path.join(outdir, "realtime_window_predictions.csv"))
        n_samples = len(pd.read_csv(path, encoding="utf-8-sig", usecols=lambda c: c.strip() == "value"))
        chunk_detail, chunk_summary, per_seg = cm.evaluate_chunkwise(
            segs, pred_df, n_samples=n_samples, ref_seconds=sm["calib_end_sec"],
            apnea_grace_sec=args.apnea_grace_sec, chunk_sec=args.chunk_sec, step_sec=args.chunk_step_sec,
            post_apnea_sec=args.post_apnea_sec, gt_apnea_ratio=args.gt_apnea_ratio,
            pred_vote_ratio=args.pred_vote_ratio,
        )
        chunk_detail.to_csv(os.path.join(outdir, "gt_chunkwise_detail.csv"), index=False)
        pd.DataFrame(per_seg).to_csv(os.path.join(outdir, "gt_segment_chunk_metrics.csv"), index=False)
    row.update(unit_row("chunk", chunk_summary, "num_evaluated_chunks"))

    # ---- 캘브 모델 판정: 실제 calibration 에 쓴 구간 ----
    calib_name = (sm.get("calibration_segment") or {}).get("name")
    cut = find_cut_file(sm.get("gt_dir"), calib_name) if calib_name else None
    if cut:
        raw_calib = np.asarray(cf.read_cut(Path(cut)), dtype=float)
        row["calib_judge_input"] = os.path.basename(cut)
    else:   # 조각 파일이 없으면 test 파일에서 calibration 구간을 잘라서 사용
        v = pd.read_csv(path, encoding="utf-8-sig")
        v.columns = [c.strip() for c in v.columns]
        fs = float(bm.FS)
        raw_calib = v["value"].astype(float).to_numpy()[int(round(sm["calib_start_sec"] * fs)):int(round(sm["calib_end_sec"] * fs))]
        row["calib_judge_input"] = "slice_of_test_file"
    row.update(judge_calibration(cf, feat_mod, bundle, thr, raw_calib, float(bm.FS), args))
    return row


# ============================================================
# 비교 (기존 vs 필터 후)
# ============================================================

class UnitData:
    """한 단위(beat/chunk)의 세션별 배열. 지표 계산을 빠르게 하려고 numpy로 들고 있음."""

    def __init__(self, df: pd.DataFrame, unit: str):
        ok = pd.to_numeric(df[f"{unit}_TP"], errors="coerce").notna() if f"{unit}_TP" in df else pd.Series(False, index=df.index)
        ok &= pd.to_numeric(df.get(f"{unit}_n_eval"), errors="coerce").fillna(0) > 0
        self.df = df[ok].reset_index(drop=True)
        d = self.df
        self.C = np.stack([pd.to_numeric(d[f"{unit}_{k}"], errors="coerce").fillna(0).to_numpy(float)
                           for k in ("TP", "TN", "FP", "FN")], axis=1) if len(d) else np.zeros((0, 4))
        self.V = {k: pd.to_numeric(d[f"{unit}_{k}"], errors="coerce").to_numpy(float) if len(d) else np.zeros(0)
                  for k in ("bal_acc", "acc")}
        self.person = d["person_id"].to_numpy() if len(d) else np.array([])
        self.posture = d["posture"].to_numpy() if len(d) else np.array([])

    def measure(self, idx: np.ndarray, name: str) -> float:
        if len(idx) == 0:
            return np.nan
        if name.startswith("macro_"):
            v = self.V[name[len("macro_"):]][idx]
            return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        tp, tn, fp, fn = self.C[idx].sum(axis=0)
        rec = tp / (tp + fn) if tp + fn else np.nan
        spec = tn / (tn + fp) if tn + fp else np.nan
        if name == "pooled_recall":
            return rec
        if name == "pooled_spec":
            return spec
        if name == "pooled_acc":
            n = tp + tn + fp + fn
            return (tp + tn) / n if n else np.nan
        parts = [x for x in (rec, spec) if np.isfinite(x)]
        return float(np.mean(parts)) if parts else np.nan


def compare(u: UnitData, excl: np.ndarray, unit: str, rule: str, args, rng) -> List[Dict]:
    n, k = len(u.df), int(excl.sum())
    all_idx, keep_idx, ex_idx = np.arange(n), np.flatnonzero(~excl), np.flatnonzero(excl)
    rows = []
    for m in MEASURES:
        r = {"unit": unit, "rule": rule, "measure": m, "n_sessions": n, "n_excluded": k,
             "n_excluded_stand": int(((u.posture == "s") & excl).sum()),
             "coverage": (n - k) / n if n else np.nan,
             "all": u.measure(all_idx, m), "kept": u.measure(keep_idx, m), "excluded": u.measure(ex_idx, m)}
        r["gain"] = r["kept"] - r["all"] if np.isfinite([r["kept"], r["all"]]).all() else np.nan
        if 0 < k < n:
            sims = np.array([u.measure(np.delete(all_idx, rng.choice(n, k, replace=False)), m) for _ in range(args.n_boot)])
            sims = sims[np.isfinite(sims)]
            if len(sims):
                r["random_kept_mean"] = float(sims.mean())
                r["random_lo"], r["random_hi"] = float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))
                r["p_random"] = float((1 + (sims >= r["kept"]).sum()) / (1 + len(sims)))
            strata = [(np.flatnonzero(u.posture == p), int((excl & (u.posture == p)).sum())) for p in np.unique(u.posture)]
            if any(kp for _, kp in strata) and not all(kp == len(ix) or kp == 0 for ix, kp in strata):
                sims_s = []
                for _ in range(args.n_boot):
                    keep = np.ones(n, dtype=bool)
                    for ix, kp in strata:
                        if kp:
                            keep[rng.choice(ix, kp, replace=False)] = False
                    sims_s.append(u.measure(np.flatnonzero(keep), m))
                sims_s = np.array(sims_s)
                sims_s = sims_s[np.isfinite(sims_s)]
                if len(sims_s):
                    r["posture_random_kept_mean"] = float(sims_s.mean())
                    r["posture_random_lo"] = float(np.percentile(sims_s, 2.5))
                    r["posture_random_hi"] = float(np.percentile(sims_s, 97.5))
                    r["p_posture_random"] = float((1 + (sims_s >= r["kept"]).sum()) / (1 + len(sims_s)))
            ps = np.unique(u.person)
            if len(ps) >= 3:
                by = {p: np.flatnonzero(u.person == p) for p in ps}
                gains = []
                for _ in range(args.n_boot):
                    idx = np.concatenate([by[p] for p in rng.choice(ps, len(ps), replace=True)])
                    kb = idx[~excl[idx]]
                    if len(kb):
                        g_ = u.measure(kb, m) - u.measure(idx, m)
                        if np.isfinite(g_):
                            gains.append(g_)
                if gains:
                    r["gain_ci_low"], r["gain_ci_high"] = float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))
        r["verdict"] = verdict(r, args) if m == args.primary else ""
        rows.append(r)
    return rows


def verdict(r: Dict, args) -> str:
    if r["n_excluded"] == 0:
        return "제외된 세션 없음 (판단 불가)"
    if r["n_excluded"] == r["n_sessions"]:
        return "전부 제외됨 (판단 불가)"
    g = r.get("gain", np.nan)
    if not np.isfinite(g) or g <= 0:
        return "효과 없음 (걸러내도 정확도가 오르지 않음)"
    rnd = pd.notna(r.get("p_random")) and r["p_random"] < args.alpha
    pst = r.get("p_posture_random")
    pst_ok = pd.notna(pst) and pst < args.alpha
    ci = pd.notna(r.get("gain_ci_low")) and r["gain_ci_low"] > 0
    if not rnd:
        v = "개선 경향만 (무작위로 같은 수를 빼도 비슷)"
    elif r["rule"] != "posture_stand" and pd.notna(pst) and not pst_ok:
        v = "자세 효과 (자세별 무작위 제외와 차이 없음 -> stand 규칙으로 충분)"
    elif not ci:
        v = "개선 경향 (사람 단위 CI가 0을 포함" + (", 사람 3명 미만)" if pd.isna(r.get("gain_ci_low")) else ")")
    else:
        v = "효과 있음"
    if r["coverage"] < args.min_coverage:
        v += f" / 커버리지 부족 ({r['coverage']:.0%} < {args.min_coverage:.0%})"
    return v


def rank_corr(u: UnitData, unit: str) -> List[Dict]:
    rows = []
    p = pd.to_numeric(u.df.get("p_good"), errors="coerce").to_numpy(float) if len(u.df) else np.zeros(0)
    for sub in ("all", "l", "s"):
        mask = np.isfinite(p) & np.isfinite(u.V["bal_acc"])
        if sub != "all":
            mask &= u.posture == sub
        if mask.sum() >= 4:
            rho, pv = spearmanr(p[mask], u.V["bal_acc"][mask])
            rows.append({"unit": unit, "subset": sub, "n": int(mask.sum()), "spearman_rho": float(rho), "p_value": float(pv)})
    return rows


# ============================================================
# 플롯
# ============================================================

def plot_compare(cmp: pd.DataFrame, out_png: str, primary: str):
    rows = cmp[(cmp["measure"].isin([primary, "macro_bal_acc" if primary != "macro_bal_acc" else "pooled_bal_acc"]))]
    if not len(rows):
        return
    groups = list(rows.groupby(["unit", "measure", "rule"], sort=False))
    fig, ax = plt.subplots(figsize=(8.2, 0.75 * len(groups) + 1.8))
    fig.patch.set_facecolor(SURF)
    for i, ((unit, m, rule), g) in enumerate(groups):
        r = g.iloc[0]
        if pd.notna(r.get("random_lo")):
            ax.plot([r["random_lo"], r["random_hi"]], [i - 0.12] * 2, color=GRID, linewidth=7, solid_capstyle="round", zorder=1)
        if pd.notna(r.get("posture_random_lo")):
            ax.plot([r["posture_random_lo"], r["posture_random_hi"]], [i + 0.12] * 2, color="#c3c2b7", linewidth=7,
                    solid_capstyle="round", zorder=1)
        ax.plot([r["all"]] * 2, [i - 0.32, i + 0.32], color=INK2, linewidth=1.2, zorder=2)
        if pd.notna(r["excluded"]):
            ax.plot(r["excluded"], i, "o", color=C_EXCL, markersize=8, zorder=3)
        if pd.notna(r["kept"]):
            ax.plot(r["kept"], i, "o", color=C_KEEP, markersize=8, zorder=3)
        ax.text(1.02, i, f"coverage {r['coverage']:.0%} ({int(r['n_sessions'] - r['n_excluded'])}/{int(r['n_sessions'])})\n"
                         f"gain {r['gain']:+.3f}, p_random {r.get('p_random', np.nan):.3f}",
                transform=ax.get_yaxis_transform(), fontsize=7, color=INK2, va="center")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{u_} | {m_} | {r_}" for (u_, m_, r_), _ in groups], fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("accuracy", fontsize=8.5, color=INK2)
    ax.set_title("Before (black tick = all sessions) vs after filtering (blue = kept, orange = removed)\n"
                 "light bar = same number removed at random, dark bar = random within posture (95%)",
                 fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_facecolor(SURF)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


def plot_pgood_vs_acc(df: pd.DataFrame, thr: float, out_png: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.patch.set_facecolor(SURF)
    for ax, unit in zip(axes, UNITS):
        d = df[pd.to_numeric(df["p_good"], errors="coerce").notna() & pd.to_numeric(df.get(f"{unit}_bal_acc"), errors="coerce").notna()]
        for pst, mk in (("l", "o"), ("s", "^"), ("?", "s")):
            s = d[d["posture"] == pst]
            if len(s):
                ax.scatter(s["p_good"], s[f"{unit}_bal_acc"], marker=mk, s=28,
                           c=[C_KEEP if x == "good" else C_EXCL for x in s["decision"]], edgecolor=SURF,
                           label={"l": "lay", "s": "stand", "?": "unknown"}[pst])
        ax.axvline(thr, color=INK, linestyle="--", linewidth=1)
        ax.set_xlabel("p_good (calibration model)", fontsize=8.5, color=INK2)
        ax.set_ylabel(f"{unit} balanced acc (session)", fontsize=8.5, color=INK2)
        ax.set_title(f"{unit}: blue = kept (good), orange = removed (bad)", fontsize=9, color=INK)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_facecolor(SURF)
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


# ============================================================
# main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="기존 무호흡 정확도 vs 캘브 모델로 bad 세션을 거른 뒤 정확도 비교")
    # 입력
    ap.add_argument("--test_root", default=None)
    ap.add_argument("--input_csv", nargs="+", default=None)
    ap.add_argument("--gt_root", required=True)
    ap.add_argument("--model_path", required=True, help="무호흡 모델 (.pt)")
    ap.add_argument("--calib_model", required=True, help="calib_classifier.joblib")
    ap.add_argument("--beat_module", default=None, help="기본: 이 스크립트 폴더의 beat_accuracy_real_test.py")
    ap.add_argument("--chunk_module", default=None, help="기본: 이 스크립트 폴더의 chunk_accuracy_real_test.py")
    ap.add_argument("--calib_features", default=None, help="기본: 이 스크립트 폴더의 calib_features.py")
    ap.add_argument("--test_module", default=None,
                    help="캘브 feature 계산 모듈 (기본: joblib에 저장된 학습 때 경로, 없으면 --beat_module)")
    ap.add_argument("--outdir", default="8_compare_calib_filter_outputs")
    # 캘브 판정
    ap.add_argument("--threshold", type=float, default=None, help="캘브 모델 threshold (기본: 학습 때 값)")
    ap.add_argument("--calib_seconds", type=float, default=90.0, help="캘브 판정에 쓸 calibration 앞 길이 (학습 = 90초)")
    ap.add_argument("--unjudgeable", choices=["keep", "exclude"], default="keep",
                    help="캘브 모델이 판정 못한 세션(판정불가)을 남길지/뺄지")
    # 판단 기준
    ap.add_argument("--primary", choices=MEASURES, default="pooled_bal_acc")
    ap.add_argument("--min_coverage", type=float, default=0.6)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_plot", action="store_true", help="세션별 그림 생략 (빠름)")
    # 무호흡 파이프라인 (기존 test 코드와 같은 기본값)
    ap.add_argument("--calib_mode", default="auto", choices=["auto", "cali", "first_base", "fixed"])
    ap.add_argument("--calib_max_seconds", type=float, default=None)
    ap.add_argument("--ref_seconds", type=float, default=90.0)
    ap.add_argument("--packet_size", type=int, default=5)
    ap.add_argument("--rolling_seconds", type=float, default=20.0)
    ap.add_argument("--safe_margin_seconds", type=float, default=1.0)
    ap.add_argument("--smooth_win", type=int, default=5)
    ap.add_argument("--hi", type=float, default=None)
    ap.add_argument("--lo", type=float, default=None)
    ap.add_argument("--min_run", type=int, default=3)
    ap.add_argument("--gt_match_len", type=int, default=30)
    ap.add_argument("--gt_search_pad_sec", type=float, default=2.0)
    ap.add_argument("--apnea_grace_sec", type=float, default=15.0)
    ap.add_argument("--onset_tolerance_sec", type=float, default=0.0)
    ap.add_argument("--chunk_sec", type=float, default=12.0)
    ap.add_argument("--chunk_step_sec", type=float, default=6.0)
    ap.add_argument("--post_apnea_sec", type=float, default=6.0)
    ap.add_argument("--gt_apnea_ratio", type=float, default=0.5)
    ap.add_argument("--pred_vote_ratio", type=float, default=0.5)
    args = ap.parse_args()

    if not args.test_root and not args.input_csv:
        ap.error("--test_root 또는 --input_csv 중 하나는 필요합니다.")
    out = Path(args.outdir)
    (out / "sessions").mkdir(parents=True, exist_ok=True)

    # ---- 모듈 ----
    bm = load_module(_default(args.beat_module, "beat_accuracy_real_test.py"), "acc_beat_module")
    cm = load_module(_default(args.chunk_module, "chunk_accuracy_real_test.py"), "acc_chunk_module")
    cf = load_module(_default(args.calib_features, "calib_features.py"), "calib_features")
    if args.no_plot:
        bm.plot_realtime_result_with_gt = lambda *a, **k: None
    bundle = joblib.load(args.calib_model)
    thr = args.threshold if args.threshold is not None else float(bundle["threshold"])
    feat_path = args.test_module or bundle.get("test_module")
    if not feat_path or not os.path.isfile(feat_path):
        if feat_path:
            print(f"[WARN] 학습 때 feature 모듈 경로가 없음: {feat_path} -> --beat_module 로 feature 계산")
        feat_path = _default(args.beat_module, "beat_accuracy_real_test.py")
    feat_mod = cf.load_module(feat_path)
    print(f"[CALIB MODEL] {args.calib_model}  features {bundle['features']}  threshold {thr:.3f}  "
          f"(판정 구간 앞 {args.calib_seconds:.0f}초, feature 모듈 {feat_path})")

    # ---- test 파일 수집 + GT 매칭 (기존 test 코드와 동일한 규칙) ----
    files: List[str] = list(args.input_csv or [])
    if args.test_root:
        collected, log = bm.collect_test_files(args.test_root)
        pd.DataFrame(log, columns=["folder", "found_files", "selected", "rule"]).to_csv(
            out / "test_file_selection.csv", index=False, encoding="utf-8-sig")
        files += [p for p in collected if p not in files]
    if not files:
        ap.error("test 파일을 하나도 찾지 못했습니다.")
    sessions = [bm.session_name_from_input(p) for p in files]
    sess_dirs = bm._unique_session_dirs(sessions)
    gt_index = bm.index_gt_dirs(args.gt_root)
    cands = [bm.find_gt_dir_candidates(s, gt_index) for s in sessions]
    print(f"[DATA] test 파일 {len(files)}개, GT 매칭 {sum(1 for c in cands if c)}개")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, context_len, thr_train = bm.load_model(args.model_path, device)

    # ---- 세션별 실행 ----
    rows, errors = [], []
    t0 = time.time()
    for i, (p, s, sd, c) in enumerate(zip(files, sessions, sess_dirs, cands), start=1):
        print(f"\n===== [{i}/{len(files)}] {s} =====")
        if not c:
            errors.append({"session": s, "input_csv": p, "error": "GT 폴더 없음"})
            print("[SKIP] GT 폴더 없음")
            continue
        try:
            r = run_session(bm, cm, cf, feat_mod, bundle, thr, model, context_len, thr_train, device, p, s, sd, c, args)
        except Exception as e:  # noqa: BLE001 - 한 세션 실패해도 계속
            traceback.print_exc()
            errors.append({"session": s, "input_csv": p, "error": f"{type(e).__name__}: {e}"})
            continue
        rows.append(r)
        def _v(x):
            return f"{x:.3f}" if x is not None and pd.notna(x) else "n/a"
        print(f"[RESULT] {s}: calib={r['calib_source']} p_good={_v(r['p_good'])} -> {r['decision']} | "
              f"beat balAcc {_v(r.get('beat_bal_acc'))}, chunk balAcc {_v(r.get('chunk_bal_acc'))}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "sessions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(errors, columns=["session", "input_csv", "error"]).to_csv(out / "errors.csv", index=False, encoding="utf-8-sig")
    if not len(df):
        raise SystemExit("평가된 세션이 없습니다. errors.csv 를 확인하세요.")

    # ---- 비교 ----
    rng = np.random.default_rng(args.seed)
    drop_dec = ["bad"] + (["판정불가"] if args.unjudgeable == "exclude" else [])
    cmp_rows, corr_rows = [], []
    for unit in UNITS:
        u = UnitData(df, unit)
        if not len(u.df):
            continue
        rules = {"calib_model": u.df["decision"].isin(drop_dec).to_numpy(),
                 "posture_stand": (u.posture == "s")}
        for rule, excl in rules.items():
            cmp_rows += compare(u, excl, unit, rule, args, rng)
        corr_rows += rank_corr(u, unit)
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")
    corr = pd.DataFrame(corr_rows, columns=["unit", "subset", "n", "spearman_rho", "p_value"])
    corr.to_csv(out / "pgood_vs_accuracy.csv", index=False, encoding="utf-8-sig")
    plot_compare(cmp, str(out / "compare_before_after.png"), args.primary)
    plot_pgood_vs_acc(df, thr, str(out / "pgood_vs_session_accuracy.png"))
    with open(out / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "calib_threshold": thr, "calib_features": bundle["features"],
                   "feature_module": feat_path}, f, ensure_ascii=False, indent=2, default=str)

    # ---- 콘솔 ----
    def f3(x, fmt="{:.3f}"):
        return fmt.format(x) if pd.notna(x) else "  n/a"

    print("\n" + "=" * 110)
    n_dec = df["decision"].value_counts()
    print(f"[캘브 판정] 세션 {len(df)}개: good {int(n_dec.get('good', 0))} / bad {int(n_dec.get('bad', 0))} / "
          f"판정불가 {int(n_dec.get('판정불가', 0))}  (판정불가 = {args.unjudgeable}),  "
          f"calibration: {df['calib_source'].str.split(':').str[0].value_counts().to_dict()}")
    for unit in UNITS:
        c_ = cmp[(cmp["unit"] == unit)]
        if not len(c_):
            continue
        print(f"\n[{unit}]  {'':28s} {'기존(전체)':>10s} {'필터 후':>10s} {'제외된 쪽':>10s} {'차이':>8s}  {'사람 CI':>17s} "
              f"{'p_rand':>7s} {'p_post':>7s}")
        for rule in ("calib_model", "posture_stand"):
            sub = c_[c_["rule"] == rule]
            if not len(sub):
                continue
            r0 = sub.iloc[0]
            tag = "캘브 모델 bad 제외" if rule == "calib_model" else "(비교) stand 세션 제외"
            print(f"  {tag}: 남은 세션 {int(r0['n_sessions'] - r0['n_excluded'])}/{int(r0['n_sessions'])} "
                  f"(커버리지 {r0['coverage']:.0%}, 제외 중 stand {int(r0['n_excluded_stand'])})")
            for _, r in sub.iterrows():
                ci = f"[{r['gain_ci_low']:+.3f},{r['gain_ci_high']:+.3f}]" if pd.notna(r.get("gain_ci_low")) else "[CI 불가]"
                star = "*" if r["measure"] == args.primary else " "
                print(f"   {star}{MEASURE_KO[r['measure']]:27s} {f3(r['all']):>10s} {f3(r['kept']):>10s} {f3(r['excluded']):>10s} "
                      f"{f3(r['gain'], '{:+.3f}'):>8s}  {ci:>17s} {f3(r.get('p_random')):>7s} {f3(r.get('p_posture_random')):>7s}")
            print(f"    => {sub[sub['measure'] == args.primary]['verdict'].iloc[0]}")
        cc = corr[corr["unit"] == unit]
        if len(cc):
            print("  p_good vs 세션 balanced acc 순위상관: " + ", ".join(
                f"{r['subset']} rho={r['spearman_rho']:+.2f} (p={r['p_value']:.3f}, n={int(r['n'])})" for _, r in cc.iterrows()))
    print("-" * 110)
    print("읽는 법: * = 판단 기준 지표(--primary). '필터 후'가 '기존'보다 높고, 사람 CI 하한 > 0, p_rand / p_post < "
          f"{args.alpha} 이면")
    print("        캘브 모델로 bad 세션을 거르는 것이 의미 있음. p_post 가 크면 stand 세션을 거른 효과일 뿐 (비교 규칙과 대조).")
    print("        rho > 0 이고 p 작으면 p_good 이 높을수록 실제 무호흡 정확도도 높음 (모델 점수가 정확도를 반영).")
    print("=" * 110)
    print(f"세션 {len(df)}개 평가, 실패 {len(errors)}개, {time.time() - t0:.0f}s")
    print(f"Saved: {out / 'sessions.csv'}, {out / 'comparison.csv'}, {out / 'pgood_vs_accuracy.csv'}, "
          f"{out / 'compare_before_after.png'}, {out / 'pgood_vs_session_accuracy.png'}")


if __name__ == "__main__":
    main()