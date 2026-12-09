#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
3_calib_feature_screen.py
Calibration 90초 신호의 feature가 good / bad calibration에서 다르게 나타나는지 확인하는 단순화 버전.

  "good 라벨 calibration과 bad 라벨 calibration에서 이 feature 분포가 다른가?
   그리고 그 차이가 몇몇 사람 때문이 아니라 여러 사람에게서 일관되게 나타나는가?"

feature (모두 calibration 90초 cut 파일만으로 계산 = 배포 때도 계산 가능)
  [파형/모델 feature 10개] x [mean, sd, cv]  -> 90초 평균 수준 + 90초 동안의 변동성
     모델 입력 5개 : FO_SP_s, Downstroke_vel, HR_bpm, RR_s, QI
                     -> 모델이 실제로 쓰는 보간된 ref_seq 기준 (mean = ref_mu, sd = ref_sd 와 같은 값)
     파형 5개      : SP_DN_s, Amp_SP, Upstroke_vel, Amp_DP, DN_DP_s (모델 입력 아님, beat table 기준)
     cv = sd / |mean|  (단위가 다른 feature끼리 변동성 비교용)
  [보조 5개] RR_rmssd_ms (박동 간 변동), rr_jump_ratio, missing_ratio, beat_count_ratio, dp_missing_ratio
  주파수 영역 HRV는 제외 (90초가 너무 짧아 해석 불가).

통계 (feature 하나 x 라벨 하나마다)
  1) delta (Cliff's delta, -1 ~ +1) : good에서 하나, bad에서 하나 뽑았을 때
        P(good 값이 더 큼) - P(bad 값이 더 큼).  +면 good이 큼, -면 bad가 큼, 0이면 차이 없음.
        |delta| 0.15 작음 / 0.33 중간 / 0.47 큼 (Romano 2006 관례)
  2) 95% CI : '사람' 단위 bootstrap. 같은 사람의 calibration 여러 개는 독립이 아니므로
        사람을 복원추출해서 delta를 다시 계산한다 -> CI가 0을 안 걸치면 '여러 사람에서 일관된 차이'.
  3) within-person : good과 bad calibration을 둘 다 가진 사람만 모아서, 그 사람 안에서도
        good 쪽 값이 같은 방향으로 다른지 (사람 차이를 완전히 뺀 확인). 사람 수가 적으면 참고만.
  4) person_share : feature 분산 중 사람 간 차이 비율. 높으면 'calibration 품질'보다 '사람 고유값'.
  판정 verdict
     clear : CI가 0을 안 걸침 그리고 |delta| >= 0.33
     weak  : 둘 중 하나만 만족
     none  : 둘 다 아님
  feature 35개를 95% CI로 보면 우연히 1~2개는 CI가 0을 안 걸칠 수 있다 -> 콘솔에 기대 개수 출력.

최종 판정 decision (feature마다 하나, stats_<label>.csv 의 decision / scope / reason 컬럼 + 콘솔 요약)
  유효     : CI가 0을 안 걸침 + |delta| >= 0.33 + 값이 한쪽으로 쏠리지 않음
  보류     : 위 셋 중 일부만 만족 (차이가 작거나, 몇몇 사람에 좌우되거나, 값 대부분이 같은 값)
  무효     : CI도 0을 걸치고 |delta|도 작음
  판정불가 : good 또는 bad 표본 3개 미만 / 값 종류 3개 미만
  scope (유효/보류일 때 '어디까지 쓸 수 있나')
    calibration 선택 가능 : good/bad를 둘 다 가진 사람 >= 5명이고 그 안에서도 >= 80% 같은 방향
    사람/세션 구분용      : 같은 사람 안에서는 방향이 안 맞음 -> '이 사람에게 모델이 통하나' 수준
    같은 사람 안 근거 부족 : good/bad를 둘 다 가진 사람이 5명 미만이라 확인 불가

출력 (--outdir)
  calib_features.csv                 : calibration별 feature 값
  stats_<label>.csv                  : 라벨별 feature 통계 (delta 순)
  plots/overview.png                 : [한눈에] feature x (mean/sd/cv) delta 지도, 라벨별 나란히
  plots/forest_<label>.png           : 모든 feature의 delta + 95% CI
  plots/box_<label>.png              : 차이가 큰 상위 feature의 good/bad 분포
  extraction_log.csv

실행 예시 (Beat+Absolute, Chunk+Absolute 라벨 컬럼을 한 번에)
  python 1123_calib_feature_goodbad.py ^
      --labels_csv calib_labels.csv --label_cols beat_abs_label chunk_abs_label ^
      --segments_data_root "C:\\...\\watch7_pyppgdb_algorithm" ^
      --test_module 0907_test_code_v1.py
"""

from __future__ import annotations

import argparse
import importlib.util
import re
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
from scipy.stats import rankdata  # noqa: E402

FEATS5 = ["FO_SP_s", "Downstroke_vel", "HR_bpm", "RR_s", "QI"]
SHAPE5 = ["SP_DN_s", "Amp_SP", "Upstroke_vel"]
WAVE_FEATS = FEATS5 + SHAPE5
STATS = ["mean", "sd", "cv"]
EXTRA = ["RR_rmssd_ms", "rr_jump_ratio", "missing_ratio", "beat_count_ratio", "dp_missing_ratio"]
EXTRA_DESC = {
    "RR_rmssd_ms": "beat-to-beat RR change (RMSSD, ms)",
    "rr_jump_ratio": "RR jumps >x1.6 or <x0.6 of local median",
    "missing_ratio": "max NaN ratio of 5 model features (before interp)",
    "beat_count_ratio": "detected beats / expected beats",
    "dp_missing_ratio": "beats without diastolic peak",
}
NEED_ATTRS = ["FS", "BEAT_FEATURES", "REF_QUERY_MIN_RR_SEC", "REF_QUERY_MAX_RR_SEC",
              "bandpass_filter", "robust_minmax", "detect_sp", "refine_sp_indices",
              "find_onset_before_peak", "find_notch_after_peak", "clean_fiducials", "Fiducials",
              "quality_index", "process_raw_to_beat_table_offline", "beat_table_to_seq_for_ref"]
DP_SEARCH_SEC = 0.45
DP_GUARD_BEFORE_NEXT_SP_SEC = 0.10

# 색: good/bad = categorical 1,2번 / delta = blue(+, good이 큼) <-> gray <-> red(-, bad가 큼)
C_GOOD, C_BAD = "#2a78d6", "#eb6834"
C_POS, C_NEG, C_MID = "#2a78d6", "#e34948", "#f0efec"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
DIVERGING = LinearSegmentedColormap.from_list("gb", [C_NEG, C_MID, C_POS])


def feat_cols() -> List[str]:
    return [f"{f}__{s}" for f in WAVE_FEATS for s in STATS] + EXTRA


# ============================================================
# 모듈 / 파일
# ============================================================

def load_module(path: str):
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"test module not found: {p}")
    spec = importlib.util.spec_from_file_location("calib_goodbad_test_module", str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    missing = [a for a in NEED_ATTRS if not hasattr(mod, a)]
    if missing:
        raise AttributeError(f"{p.name} 에 필요한 함수/상수가 없습니다: {missing}")
    if list(mod.BEAT_FEATURES) != FEATS5:
        raise ValueError(f"{p.name} 의 BEAT_FEATURES={mod.BEAT_FEATURES} 가 5-feature 버전이 아닙니다.")
    return mod


def find_segment_raw_dirs(root: str) -> Dict[str, Path]:
    result: Dict[str, Path] = {}
    root_path = Path(root)
    for p in [root_path] + list(root_path.rglob("raw")):
        if p.is_dir() and any(p.glob("base*.csv")):
            result[p.parent.name if p.name == "raw" else p.name] = p
    return result


def read_cut(path: Path) -> np.ndarray:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    if "value" not in df.columns:
        raise ValueError(f"'value' column not found: {path}")
    return df["value"].astype(float).to_numpy()


# ============================================================
# beat 추출 (모듈의 process_raw_to_beat_table_offline 과 같은 루프 + 파형 컬럼)
# ============================================================

def find_dp(ppg_norm, dn, next_sp, fs) -> Optional[int]:
    """DN 뒤 0.45초 안, DN보다 높은 국소 최대 중 가장 높은 점 (손목 25Hz에서는 없는 경우 많음)."""
    if dn is None:
        return None
    hi = dn + int(round(DP_SEARCH_SEC * fs))
    if next_sp is not None:
        hi = min(hi, int(next_sp) - int(round(DP_GUARD_BEFORE_NEXT_SP_SEC * fs)))
    hi = min(hi, len(ppg_norm) - 2)
    ks = [k for k in range(dn + 1, hi + 1)
          if ppg_norm[k] >= ppg_norm[k - 1] and ppg_norm[k] > ppg_norm[k + 1] and ppg_norm[k] > ppg_norm[dn]]
    return int(max(ks, key=lambda k: ppg_norm[k])) if ks else None


def extract_beats(mod, raw: np.ndarray) -> Tuple[pd.DataFrame, Dict]:
    fs = float(mod.FS)
    info = {"n_sp_detected": 0}
    raw = np.asarray(raw, dtype=float)
    raw = raw[np.isfinite(raw)]
    if len(raw) < int(fs * 5):
        return pd.DataFrame(), info
    ppg = mod.bandpass_filter(raw, fs=fs, low=0.5, high=8.0)
    ppg_norm = mod.robust_minmax(ppg)
    diff = np.gradient(ppg_norm) * fs
    sp_idx = list(mod.refine_sp_indices(ppg_norm, mod.detect_sp(ppg_norm, fs, min_rr_sec=0.45, base_prom=0.03),
                                        fs, window_sec=0.08))
    info["n_sp_detected"] = len(sp_idx)
    if len(sp_idx) < 5:
        return pd.DataFrame(), info

    min_rr, max_rr = mod.REF_QUERY_MIN_RR_SEC, mod.REF_QUERY_MAX_RR_SEC
    rows, prev_sp, beat_idx = [], None, 0
    for j, sp in enumerate(sp_idx):
        fo = mod.find_onset_before_peak(ppg_norm, diff, sp, fs)
        dn = mod.find_notch_after_peak(ppg_norm, sp, fs)
        fid = mod.clean_fiducials(mod.Fiducials(FO=fo, SP=sp, DN=dn, DP=None), fs)

        def tdiff(a, b):
            return max(0.0, (b - a) / fs) if (a is not None and b is not None) else np.nan

        fo_sp_s = tdiff(fid.FO, fid.SP)
        amp_sp = float(ppg_norm[fid.SP] - ppg_norm[fid.FO]) if (fid.FO is not None and fid.SP is not None) else np.nan
        dn_v = float(np.nanmin(diff[fid.SP: fid.DN + 1])) \
            if (fid.SP is not None and fid.DN is not None and fid.DN > fid.SP) else np.nan
        qi = mod.quality_index(fid, {"FO_SP_time_s": fo_sp_s, "Amp_SP": amp_sp, "Downstroke_vel": dn_v}, ppg_norm, fs)

        rr_s = np.nan if prev_sp is None else (fid.SP - prev_sp) / fs
        if prev_sp is not None:
            if not np.isfinite(rr_s):
                rr_s = np.nan
            elif rr_s < min_rr:
                continue
            elif rr_s > max_rr:
                rr_s = np.nan
        hr = 60.0 / rr_s if (np.isfinite(rr_s) and rr_s > 0) else np.nan
        prev_sp = fid.SP

        up_v = float(np.nanmax(diff[fid.FO: fid.SP + 1])) \
            if (fid.FO is not None and fid.SP is not None and fid.SP > fid.FO) else np.nan
        dn_i = fid.DN if (fid.DN is not None and fid.SP is not None and fid.DN > fid.SP) else None
        dp = find_dp(ppg_norm, dn_i, sp_idx[j + 1] if j + 1 < len(sp_idx) else None, fs)
        rows.append({
            "FO_SP_s": fo_sp_s, "Downstroke_vel": dn_v, "HR_bpm": hr, "RR_s": rr_s, "QI": qi,
            "sp_sample": int(fid.SP), "beat_idx": beat_idx,
            "SP_DN_s": tdiff(fid.SP, fid.DN), "Amp_SP": amp_sp, "Upstroke_vel": up_v,
            "Amp_DP": float(ppg_norm[dp] - ppg_norm[dn_i]) if dp is not None else np.nan,
            "DN_DP_s": tdiff(dn_i, dp) if dp is not None else np.nan,
            "dp_missing": dp is None,
        })
        beat_idx += 1
    return pd.DataFrame(rows), info


def matches_module(mod, raw: np.ndarray, bt: pd.DataFrame) -> bool:
    ref = mod.process_raw_to_beat_table_offline(np.asarray(raw, dtype=float), fs=mod.FS)
    if len(ref) != len(bt):
        return False
    return all(np.allclose(ref[c].to_numpy(dtype=float), bt[c].to_numpy(dtype=float), equal_nan=True)
               for c in FEATS5 + ["sp_sample"]) if len(ref) else True


# ============================================================
# feature 계산
# ============================================================

def mean_sd_cv(x: np.ndarray, prefix: str, out: Dict, min_n: int):
    x = x[np.isfinite(x)]
    if len(x) < min_n:
        for s in STATS:
            out[f"{prefix}__{s}"] = np.nan
        return
    m, sd = float(np.mean(x)), float(np.std(x))
    out[f"{prefix}__mean"] = m
    out[f"{prefix}__sd"] = sd
    out[f"{prefix}__cv"] = sd / abs(m) if abs(m) > 1e-9 else np.nan


def compute_features(mod, raw: np.ndarray, args) -> Tuple[Dict, Dict]:
    fs = float(mod.FS)
    out: Dict = {c: np.nan for c in feat_cols()}
    dur = len(raw) / fs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        bt, info = extract_beats(mod, raw)
        log = {"n_beats": int(len(bt)), "module_match": matches_module(mod, raw, bt), **info}
        if len(bt) < args.min_beats:
            return out, log

        # 모델 입력 5개: 모델이 실제로 쓰는 보간된 ref_seq (mean = ref_mu, sd = ref_sd)
        seq = mod.beat_table_to_seq_for_ref(bt[FEATS5 + ["sp_sample", "beat_idx"]])
        seq = np.asarray(seq[0] if isinstance(seq, tuple) else seq, dtype=float)
        for i, f in enumerate(FEATS5):
            mean_sd_cv(seq[:, i], f, out, args.min_beats)
        # 파형 5개: beat table 그대로 (DP는 찾은 beat만)
        for f in SHAPE5:
            mean_sd_cv(bt[f].to_numpy(dtype=float), f, out, args.min_beats)

        # 보조
        rr = bt["RR_s"].to_numpy(dtype=float) * 1000.0
        med = pd.Series(rr).rolling(5, min_periods=3).median().shift(1).to_numpy()
        ratio = rr / med
        fin = np.isfinite(ratio)
        # 주변 rr에 비해 크게 튄 rr의 비율
        out["rr_jump_ratio"] = float(np.mean((ratio[fin] > 1.6) | (ratio[fin] < 0.6))) if fin.sum() else np.nan
        nn = np.isfinite(rr) & ~(fin & ((ratio > 1.2) | (ratio < 0.8)))      # 국소 중앙 ±20% 밖 = 비정상 beat
        d = (rr[1:] - rr[:-1])[nn[1:] & nn[:-1]]
        # 비정상 후보를 제외한 인접 RR 차이의 크기
        out["RR_rmssd_ms"] = float(np.sqrt(np.mean(d ** 2))) if len(d) >= 10 else np.nan
        # 5개 특징 중 결측률이 가장 높은 특징의 결측률
        out["missing_ratio"] = float(max(bt[f].isna().mean() for f in FEATS5))
        hr_med = float(np.nanmedian(bt["HR_bpm"])) if bt["HR_bpm"].notna().any() else np.nan
        # 예상 박동 수 대비 실제 검출된 박동 수
        out["beat_count_ratio"] = len(bt) / (dur * hr_med / 60.0) if np.isfinite(hr_med) and hr_med > 0 else np.nan
        # DP 결측 표시의 평균
        out["dp_missing_ratio"] = float(bt["dp_missing"].mean())
    return out, log


# ============================================================
# 통계
# ============================================================

# good과 bad 중 어느 쪽 값이 얼마나 큰지
def cliffs_delta(g: np.ndarray, b: np.ndarray) -> float:
    """P(good > bad) - P(good < bad). rank 기반 O(n log n)."""
    if len(g) < 2 or len(b) < 2:
        return np.nan
    r = rankdata(np.concatenate([g, b]))
    auc = (r[:len(g)].sum() - len(g) * (len(g) + 1) / 2) / (len(g) * len(b))
    return float(2 * auc - 1)

# 사람 구성이 달라져도 그 차이가 안정적인지
def person_bootstrap_ci(x, lab, person, n_boot, rng, min_each=3) -> Tuple[float, float]:
    """사람을 복원추출 -> 뽑힌 사람의 calibration 전부로 delta 재계산 -> 2.5/97.5 백분위."""
    persons = np.unique(person)
    idx_by_p = {p: np.flatnonzero(person == p) for p in persons}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(persons, size=len(persons), replace=True)
        idx = np.concatenate([idx_by_p[p] for p in pick])
        xi, li = x[idx], lab[idx]
        g, b = xi[li == "good"], xi[li == "bad"]
        if len(g) >= min_each and len(b) >= min_each:
            vals.append(cliffs_delta(g, b))
    if len(vals) < n_boot * 0.5:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

# 같은 사람 내에도 good/bad 차이의 방향이 일관적인지
def within_person(x, lab, person) -> Tuple[int, float]:
    """good과 bad를 둘 다 가진 사람: 사람 안에서 mean(good) - mean(bad) 의 부호. (사람 수, good이 큰 비율)"""
    diffs = []
    for p in np.unique(person):
        m = person == p
        g, b = x[m & (lab == "good")], x[m & (lab == "bad")]
        if len(g) and len(b):
            diffs.append(np.mean(g) - np.mean(b))
    diffs = np.asarray(diffs)
    diffs = diffs[diffs != 0]
    return len(diffs), (float(np.mean(diffs > 0)) if len(diffs) else np.nan)

# 특징값의 전체 변동 중 사람별 평균 차이의 영향은 얼마인지
def person_share(x, person) -> float:
    tot = np.var(x)
    if tot <= 0:
        return np.nan
    return float(np.var(pd.Series(x).groupby(person).transform("mean").to_numpy()) / tot)


def decide(rec: Dict, args) -> Dict:
    """feature 하나의 최종 판정 + 적용 범위 + 이유 (사람이 읽는 문장)."""
    ci_ok, big = bool(rec["ci_excludes_0"]), abs(rec["delta"]) >= args.delta_medium
    clean = rec["mode_share"] < args.degenerate_share
    why = []
    why.append(f"차이 크기 |delta| {abs(rec['delta']):.3f} {'>=' if big else '<'} {args.delta_medium:.2f}")
    why.append("사람이 바뀌어도 방향 일관 (CI가 0 안 걸침)" if ci_ok else "몇몇 사람에 좌우됨 (CI가 0 걸침)")
    if not clean:
        why.append(f"값의 {rec['mode_share']:.0%}가 같은 값 (예: 대부분 0) -> 소수 표본이 결과를 만듦")
    if ci_ok and big and clean:
        decision = "유효"
    elif ci_ok or big:
        decision = "보류"
    else:
        decision = "무효"

    scope = ""
    if decision != "무효":
        n_w, agree = rec["within_n_persons"], rec["within_same_dir"]
        if n_w < args.within_min_persons or not np.isfinite(agree):
            scope = "같은 사람 안 근거 부족"
            why.append(f"good/bad를 둘 다 가진 사람 {n_w}명 (< {args.within_min_persons})")
        elif agree >= args.within_agree:
            scope = "calibration 선택 가능"
            why.append(f"같은 사람 안에서도 {agree:.0%} 같은 방향 ({n_w}명)")
        else:
            scope = "사람/세션 구분용"
            why.append(f"같은 사람 안에서는 {agree:.0%}만 같은 방향 ({n_w}명)")
    return {"decision": decision, "scope": scope, "reason": " / ".join(why)}


def analyze(df: pd.DataFrame, label_col: str, args) -> pd.DataFrame:
    rng = np.random.default_rng(args.seed)
    lab_all = df[label_col].astype(str).str.strip().str.lower()
    rows = []
    for f in feat_cols():
        x_all = pd.to_numeric(df[f], errors="coerce")
        m = x_all.notna() & lab_all.isin(["good", "bad"])
        x, lab, person = x_all[m].to_numpy(float), lab_all[m].to_numpy(), df.loc[m, "person_id"].to_numpy()
        g, b = x[lab == "good"], x[lab == "bad"]
        base, stat = (f.split("__") + [""])[:2]
        rec = {"feature": f, "base_feature": base, "stat": stat or "value",
               "n_good": len(g), "n_bad": len(b), "n_persons": len(np.unique(person))}
        if len(g) < 3 or len(b) < 3 or len(np.unique(x)) < 3:
            rec.update(verdict="too_few", decision="판정불가", scope="",
                       reason=f"표본 부족 (good {len(g)}, bad {len(b)}) 또는 값 종류 3개 미만")
            rows.append(rec)
            continue
        d = cliffs_delta(g, b)
        lo, hi = person_bootstrap_ci(x, lab, person, args.n_boot, rng)
        n_mix, frac_good_higher = within_person(x, lab, person)
        ci_ok = np.isfinite(lo) and (lo > 0 or hi < 0)
        big = abs(d) >= args.delta_medium
        rec.update({
            "median_good": float(np.median(g)), "median_bad": float(np.median(b)),
            "delta": d, "ci_low": lo, "ci_high": hi, "ci_excludes_0": ci_ok,
            "direction": "good higher" if d > 0 else "bad higher",
            "within_n_persons": n_mix,
            "within_same_dir": (frac_good_higher if d > 0 else 1 - frac_good_higher)
            if np.isfinite(frac_good_higher) else np.nan,
            "person_share": person_share(x, person),
            "verdict": "clear" if (ci_ok and big) else ("weak" if (ci_ok or big) else "none"),
            "mode_share": float(np.unique(np.round(x, 12), return_counts=True)[1].max() / len(x)),
        })
        rec.update(decide(rec, args))
        rows.append(rec)
    res = pd.DataFrame(rows)
    order = {"유효": 0, "보류": 1, "무효": 2, "판정불가": 3}
    res["_o"] = res["decision"].map(order)
    res["_a"] = -res["delta"].abs() if "delta" in res else 0
    return res.sort_values(["_o", "_a"]).drop(columns=["_o", "_a"]).reset_index(drop=True)


# ============================================================
# 플롯 (영문 라벨: matplotlib 한글 폰트 문제 회피)
# ============================================================

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8)


def plot_overview(results: Dict[str, pd.DataFrame], out_png: str, args):
    """[한눈에] 행 = feature, 열 = mean/sd/cv, 칸 색 = delta (파랑 = good이 큼, 빨강 = bad가 큼).
    굵은 테두리 = 사람 bootstrap 95% CI가 0을 안 걸침. 라벨 방식별로 나란히."""
    labels = list(results)
    fig, axes = plt.subplots(2, len(labels), figsize=(3.6 * len(labels) + 1.6, 9.6),
                             gridspec_kw={"height_ratios": [len(WAVE_FEATS), len(EXTRA)]}, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for j, lab in enumerate(labels):
        res = results[lab].set_index("feature")
        for k, (ax, rows, cols) in enumerate(((axes[0, j], WAVE_FEATS, STATS), (axes[1, j], EXTRA, ["value"]))):
            names = [[f"{r}__{c}" if c != "value" else r for c in cols] for r in rows]
            mat = np.array([[res.at[n, "delta"] if n in res.index and "delta" in res and pd.notna(res.at[n, "delta"])
                             else np.nan for n in row] for row in names], dtype=float)
            ax.imshow(np.ma.masked_invalid(mat), cmap=DIVERGING, vmin=-0.6, vmax=0.6, aspect="auto")
            ax.set_facecolor("#f9f9f7")
            for i, row in enumerate(names):
                for c, n in enumerate(row):
                    v = mat[i, c]
                    if not np.isfinite(v):
                        ax.text(c, i, "n/a", ha="center", va="center", fontsize=7, color=MUTED)
                        continue
                    dec = res.at[n, "decision"]
                    txt = f"{v:+.2f}" + ("\nVALID" if dec == "유효" else ("\nhold" if dec == "보류" else ""))
                    ax.text(c, i, txt, ha="center", va="center", fontsize=8 if dec in ("유효", "보류") else 8.5,
                            color="#ffffff" if abs(v) > 0.38 else INK,
                            fontweight="bold" if dec == "유효" else "normal", linespacing=0.95)
                    if dec == "유효":
                        ax.add_patch(plt.Rectangle((c - 0.47, i - 0.47), 0.94, 0.94, fill=False,
                                                   edgecolor=INK, linewidth=2.2))
                    elif dec == "보류":
                        ax.add_patch(plt.Rectangle((c - 0.45, i - 0.45), 0.90, 0.90, fill=False,
                                                   edgecolor=INK2, linewidth=1.0, linestyle=(0, (3, 2))))
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(cols if k == 0 else [""], fontsize=9, color=INK2)
            ax.xaxis.tick_top()
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(rows if j == 0 else [""] * len(rows), fontsize=9, color=INK)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
            ax.grid(which="minor", color="#fcfcfb", linewidth=2)
            ax.tick_params(which="minor", length=0)
            if k == 0:
                n_g = int(results[lab]["n_good"].max())
                n_b = int(results[lab]["n_bad"].max())
                ax.set_title(f"{lab}\n(good {n_g} / bad {n_b})", fontsize=10, color=INK, pad=24)
                if j == 0:
                    ax.axhline(len(FEATS5) - 0.5, color=INK2, linewidth=1)
                    ax.text(-0.62, len(FEATS5) - 0.5, "model input ^ / waveform v", fontsize=6.5,
                            color=MUTED, ha="right", va="center", transform=ax.transData)
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-0.6, 0.6))
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.03, pad=0.03)
    cb.set_label("Cliff's delta  (+ good higher  /  - bad higher)", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Calibration features: how good vs bad calibrations differ\n"
                 f"VALID (solid box) = CI excludes 0 & |delta| >= {args.delta_medium:.2f} & not degenerate   |   "
                 f"hold (dashed) = only part of it",
                 fontsize=10.5, color=INK, y=0.995)
    plt.savefig(out_png, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_forest(res: pd.DataFrame, lab: str, out_png: str, args):
    r = res.dropna(subset=["delta"]).copy()
    if not len(r):
        return
    r = r.sort_values("delta")
    fig, ax = plt.subplots(figsize=(8, max(4, 0.24 * len(r) + 1.2)))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    y = np.arange(len(r))
    for yi, (_, row) in zip(y, r.iterrows()):
        col = C_POS if row["delta"] > 0 else C_NEG
        sig = bool(row["ci_excludes_0"])
        if pd.notna(row["ci_low"]):
            ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=col if sig else MUTED, linewidth=2,
                    solid_capstyle="round")
        ax.plot(row["delta"], yi, "o", markersize=7, markeredgewidth=1.5,
                color=col if sig else "#fcfcfb", markeredgecolor=col if sig else MUTED)
    ax.axvline(0, color="#c3c2b7", linewidth=1)
    for v in (-args.delta_medium, args.delta_medium):
        ax.axvline(v, color=GRID, linewidth=1, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(r["feature"], fontsize=7.5, color=INK)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Cliff's delta with person-bootstrap 95% CI  (+ good higher / - bad higher)", fontsize=8, color=INK2)
    ax.set_title(f"{lab}: all features (filled = CI excludes 0, dashed = |delta| {args.delta_medium:.2f})",
                 fontsize=9.5, color=INK)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_box(df: pd.DataFrame, res: pd.DataFrame, lab: str, out_png: str, args):
    pick = res[res["decision"].isin(["유효", "보류"])].head(args.top_n)
    if len(pick) < args.top_n:
        rest = res[~res["feature"].isin(pick["feature"])].dropna(subset=["delta"])
        pick = pd.concat([pick, rest.reindex(rest["delta"].abs().sort_values(ascending=False).index)
                          .head(args.top_n - len(pick))])
    if not len(pick):
        return
    ncol = min(4, len(pick))
    nrow = int(np.ceil(len(pick) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.7 * ncol, 3.5 * nrow), squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    rng = np.random.default_rng(0)
    labs = df[lab].astype(str).str.strip().str.lower()
    for ax, (_, r) in zip(axes.ravel(), pick.iterrows()):
        ax.set_facecolor("#fcfcfb")
        f = r["feature"]
        data = [pd.to_numeric(df.loc[labs == k, f], errors="coerce").dropna().to_numpy() for k in ("good", "bad")]
        bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True,
                        medianprops={"color": INK, "linewidth": 1.5})
        for patch, c in zip(bp["boxes"], (C_GOOD, C_BAD)):
            patch.set_facecolor(c + "33")
            patch.set_edgecolor(c)
        for i, (vals, c) in enumerate(zip(data, (C_GOOD, C_BAD)), start=1):
            ax.scatter(i + rng.uniform(-0.13, 0.13, len(vals)), vals, s=11, color=c, alpha=0.75,
                       edgecolor="#fcfcfb", linewidth=0.4, zorder=3)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"good (n={len(data[0])})", f"bad (n={len(data[1])})"], fontsize=8, color=INK2)
        ci = f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]" if pd.notna(r["ci_low"]) else "[n/a]"
        wp = (f"within-person {r['within_same_dir']:.0%} of {int(r['within_n_persons'])}"
              if pd.notna(r.get("within_same_dir")) else "within-person n/a")
        dec_en = {"유효": "VALID", "보류": "hold", "무효": "not valid"}.get(r["decision"], "n/a")
        ax.set_title(f"{f}  [{dec_en}]\ndelta {r['delta']:+.2f} {ci}\n{wp}, person-share {r['person_share']:.0%}",
                     fontsize=7.5, color=INK)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    fig.suptitle(f"{lab}: features that differ most between good and bad calibrations", fontsize=10.5, color=INK)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def print_decision_summary(res: pd.DataFrame, label: str, n_feat: int):
    cnt = res["decision"].value_counts()
    n_valid, n_hold = int(cnt.get("유효", 0)), int(cnt.get("보류", 0))
    n_ci = int(res["ci_excludes_0"].fillna(False).astype(bool).sum())
    chance = 0.05 * n_feat
    print("=" * 110)
    print(f"[최종 판정] {label}:  유효 {n_valid}개 / 보류 {n_hold}개 / 무효 {int(cnt.get('무효', 0))}개 / "
          f"판정불가 {int(cnt.get('판정불가', 0))}개")
    if n_ci <= max(2, round(chance)):
        print(f"  ! CI가 0을 안 걸친 feature {n_ci}개 <= 우연 기대 약 {chance:.1f}개 "
              f"-> '유효'도 우연일 수 있음. 다른 라벨/데이터에서 재현되는지 확인 필요")
    else:
        print(f"  CI가 0을 안 걸친 feature {n_ci}개 > 우연 기대 약 {chance:.1f}개 -> 전체적으로 우연 이상의 차이")
    for dec in ("유효", "보류"):
        sub = res[res["decision"] == dec]
        if not len(sub):
            continue
        print(f"\n  [{dec}]")
        for _, r in sub.iterrows():
            arrow = "good이 큼" if r["delta"] > 0 else "bad가 큼"
            print(f"   - {r['feature']:22s} delta {r['delta']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
                  f"({arrow}, good 중앙 {r['median_good']:.4g} / bad 중앙 {r['median_bad']:.4g})  "
                  f"-> {r['scope']}")
            print(f"       이유: {r['reason']}")
    valid = res[res["decision"] == "유효"]
    if len(valid):
        groups = valid.groupby("base_feature")["stat"].apply(lambda s: "/".join(s)).to_dict()
        print(f"\n  유효 feature를 원래 feature 기준으로 묶으면 {len(groups)}종: "
              + ", ".join(f"{k}({v})" for k, v in groups.items()))
        print("  (같은 feature의 sd와 cv는 거의 같은 정보 -> 독립된 발견으로 세지 말 것)")
    print("=" * 110)


# ============================================================
# main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="calibration 90초 feature: good vs bad 분포 차이 확인 (단순화 버전)")
    ap.add_argument("--labels_csv", required=True, help="subject, calib_base, 라벨 컬럼들이 있는 csv")
    ap.add_argument("--label_cols", nargs="+", required=True,
                    help="good/bad 라벨 컬럼 (여러 개면 나란히 비교). good/bad 이외 값은 제외")
    ap.add_argument("--segments_data_root", required=True, help="<subject>/raw/baseN.csv 루트")
    ap.add_argument("--test_module", default="0907_test_code_v1.py")
    ap.add_argument("--outdir", default="1123_calib_feature_goodbad_outputs")
    ap.add_argument("--calib_max_seconds", type=float, default=None, help="sweep에서 썼다면 같은 값")
    ap.add_argument("--min_beats", type=int, default=20, help="통계 계산 최소 beat 수")
    ap.add_argument("--delta_medium", type=float, default=0.33, help="|delta| 이 이상이면 '중간 이상 차이'")
    ap.add_argument("--within_min_persons", type=int, default=5,
                    help="같은 사람 안 비교를 믿으려면 good/bad를 둘 다 가진 사람이 최소 몇 명")
    ap.add_argument("--within_agree", type=float, default=0.8,
                    help="같은 사람 안에서도 이 비율 이상 같은 방향이면 'calibration 선택 가능'")
    ap.add_argument("--degenerate_share", type=float, default=0.5,
                    help="한 값이 전체의 이 비율 이상이면 '값 쏠림' (예: 대부분 0)")
    ap.add_argument("--n_boot", type=int, default=2000, help="사람 단위 bootstrap 횟수")
    ap.add_argument("--top_n", type=int, default=8, help="box plot에 그릴 feature 수")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.outdir)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    mod = load_module(args.test_module)
    print(f"[INIT] feature 추출 모듈: {args.test_module} (FS={mod.FS})")

    lab = pd.read_csv(args.labels_csv, encoding="utf-8-sig")
    miss = [c for c in ["subject", "calib_base"] + args.label_cols if c not in lab.columns]
    if miss:
        raise ValueError(f"{args.labels_csv} 에 {miss} 컬럼이 없습니다. 있는 컬럼: {list(lab.columns)}")
    if "person_id" not in lab.columns:
        lab["person_id"] = lab["subject"].astype(str).str.split("_").str[:2].str.join("_")
    lab = lab.drop_duplicates(["subject", "calib_base"]).reset_index(drop=True)
    for c in args.label_cols:
        vc = lab[c].astype(str).str.strip().str.lower().value_counts().to_dict()
        print(f"[LABEL] {c}: {vc}  (good/bad만 사용)")

    # ---- feature 추출 (calibration당 1번) ----
    raw_dirs = find_segment_raw_dirs(args.segments_data_root)
    feats, logs = [], []
    for i, r in lab.iterrows():
        subj, cb = str(r["subject"]), str(r["calib_base"])
        path = raw_dirs[subj] / f"{cb}.csv" if subj in raw_dirs else None
        rec = {"subject": subj, "calib_base": cb}
        if path is None or not path.is_file():
            logs.append({**rec, "status": "file_not_found"})
            feats.append({})
            continue
        try:
            raw = read_cut(path)
            if args.calib_max_seconds:
                raw = raw[: int(round(args.calib_max_seconds * mod.FS))]
            fv, log = compute_features(mod, raw, args)
            logs.append({**rec, "status": "ok" if log["n_beats"] >= args.min_beats else "too_few_beats", **log})
            feats.append(fv)
        except Exception as e:  # noqa: BLE001
            logs.append({**rec, "status": f"error: {type(e).__name__}: {e}"})
            feats.append({})
        if (i + 1) % 25 == 0:
            print(f"  ... feature 추출 {i + 1}/{len(lab)}")

    logs_df = pd.DataFrame(logs)
    logs_df.to_csv(out / "extraction_log.csv", index=False, encoding="utf-8-sig")
    n_ok = int((logs_df["status"] == "ok").sum())
    n_mis = int((logs_df.get("module_match") == False).sum()) if "module_match" in logs_df else 0  # noqa: E712
    print(f"[EXTRACT] 성공 {n_ok}/{len(lab)}, 모듈 beat 추출과 불일치 {n_mis}개")
    if n_mis:
        print("[WARN] --test_module 이 sweep 때 쓴 모듈과 같은 버전인지 확인하세요 (extraction_log.csv의 module_match).")

    keep = ["subject", "person_id", "calib_base"] + args.label_cols + \
        [c for c in ("beat_auc", "beat_bal_acc", "chunk_bal_acc") if c in lab.columns and c not in args.label_cols]
    df = pd.concat([lab[keep], pd.DataFrame(feats).reindex(columns=feat_cols())], axis=1)
    df = df[logs_df["status"].to_numpy() == "ok"].reset_index(drop=True)
    df.to_csv(out / "calib_features.csv", index=False, encoding="utf-8-sig")

    # ---- 라벨별 통계 + 플롯 ----
    results: Dict[str, pd.DataFrame] = {}
    n_feat = len(feat_cols())
    for c in args.label_cols:
        print(f"\n[STATS] {c}: feature {n_feat}개 x 사람 bootstrap {args.n_boot}회 ...")
        res = analyze(df, c, args)
        res.to_csv(out / f"stats_{c}.csv", index=False, encoding="utf-8-sig")
        results[c] = res
        safe = re.sub(r"[^\w.-]+", "_", c)
        plot_forest(res, c, str(out / "plots" / f"forest_{safe}.png"), args)
        plot_box(df, res, c, str(out / "plots" / f"box_{safe}.png"), args)

        print_decision_summary(res, c, n_feat)

    plot_overview(results, str(out / "plots" / "overview.png"), args)
    print("\n읽는 법: delta + = good 쪽 값이 큼 / - = bad 쪽 값이 큼.  CI가 0을 안 걸치면 여러 사람에서 일관된 차이.")
    print("        within_same_dir = good/bad를 둘 다 가진 사람 안에서도 같은 방향인 비율 (사람 수 within_n_persons).")
    print("        person_share 높음(>=0.7) = 사람마다 원래 다른 값 -> calibration 품질보다 '어떤 사람인가'에 가까움.")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()