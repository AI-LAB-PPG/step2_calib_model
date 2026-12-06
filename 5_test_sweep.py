#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
1126_test_sweep.py
캘브 모델 테스트용 sweep: 10월 이후 새 데이터에서 후보 calibration(cali, base1, base2, base3) 각각으로
무호흡 알고리즘을 돌려 beat / chunk / SOS 정확도를 계산한다. (1123_cali_sweep_test_*_only_part1.py 기반)

1123 대비 바뀐 점
  1) 테스트 subject 선택: 날짜 필터 없음. --full_data_root 안에서 GT(raw/base*.csv)와 이름이 매칭되는
     모든 subject를 테스트 (특정 subject만 돌리려면 --subjects 사용).
     cali.csv 가 없는 subject도 base1/base2/base3 calibration으로 정상 평가된다 (cali 행만 skipped에 기록).
  2) 후보 calibration = --calib_names (기본 cali base1 base2 base3). raw 폴더의 <이름>.csv 를 calibration으로 사용.
  3) cali 위치 찾기: cali 는 build_ground_truth 의 평가 구간(base/apnea)이 아니므로, 원본 part1 파일 안에서
     raw 값 앞 --gt_match_len 샘플 완전 일치 (+ timestamp가 있으면 가장 가까운 위치)로 직접 찾는다.
     찾은 구간은 base 와 똑같이 평가에서 제외 (calib_source).
     -> 검증: base 구간도 같은 방법으로 찾아서 build_ground_truth 결과와 몇 초 차이 나는지 [ALIGN-CHECK] 로 출력.
  4) build_ground_truth 에는 base*/apnea* 파일만 복사한 임시 폴더를 넘긴다 (cali.csv 가 섞여 오작동하는 것 방지).
  5) part1만 사용 (--part_policy part1_only 기본, 1123과 동일).

평가 방식은 1123과 동일 (calibration 구간 제외, 파일 처음부터 끝까지 streaming, 1011 평가 함수 재사용).
결과 형식도 동일 (calib_sweep_all.csv 의 calib_base 컬럼에 cali / base1 / ... 가 들어감)
-> 1126_eval_calib_benefit.py 가 이 결과를 읽어 캘브 모델 효과를 비교한다.

실행 예시
  python 1126_test_sweep.py ^
      --full_data_root "워치7 숨참기 데이터" ^
      --segments_data_root "C:\\...\\watch7_pyppgdb_algorithm" ^
      --model_path "0907_output_train_v1/best_c_stream_change_model.pt" ^
      --outdir 1126_test_sweep_TTA
  (SOS 버전 모듈로 돌리려면 --beat_module 1011_beat_accuracy_real_test_SOS.py --chunk_module 1011_chunk_accuracy_real_test_SOS.py)
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import re
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODES = ("beat", "chunk", "sos")

DEFAULT_MODULES = {
    "beat": "beat_accuracy_real_test.py",
    "chunk": "chunk_accuracy_real_test.py",
    "sos": "sos_segment_accuracy_real_test.py",
}

# 버전 불일치(다른 파이프라인 버전 파일을 넘기는 경우)를 실행 초기에 잡기 위한 필수 속성 목록
CORE_ATTRS = [
    "FS", "BEAT_FEATURES", "REF_QUERY_MIN_RR_SEC", "REF_QUERY_MAX_RR_SEC",
    "process_raw_to_beat_table_offline", "beat_table_to_seq_for_ref", "compute_baseline_stats",
    "RealtimeBeatExtractor", "RealtimeApneaDetector", "build_ground_truth",
    "_binary_metrics", "segments_from_labels", "load_model",
]
MODE_ATTRS = {
    "beat": ["evaluate_beatwise"],
    "chunk": ["evaluate_chunkwise"],
    "sos": ["evaluate_chunkwise", "evaluate_segment_sos"],
}
# 구간(base/apnea) 단위 알람 평가 함수 — 파일 버전에 따라 없을 수 있음. 없으면 그 모드의 구간 단위 평가만 건너뜀.
OPTIONAL_SEG_FUNCS = {
    "beat": "evaluate_segment_alarm_beat",
    "chunk": "evaluate_segment_alarm",
}

PRED_COLS = ["time_sec", "p_apnea", "p_apnea_smooth", "pred_label", "status"]

METRIC_RENAME = {
    "accuracy": "acc",
    "precision": "precision",
    "recall_sensitivity": "recall",
    "specificity": "spec",
    "f1_score": "f1",
    "balanced_accuracy": "bal_acc",
    "TP": "TP", "TN": "TN", "FP": "FP", "FN": "FN",
}


# ============================================================
# 모듈 로드 + 버전 체크
# ============================================================

def load_module(path: str, name: str):
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"module not found: {p}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclass가 module을 찾을 수 있도록 exec 전에 등록
    spec.loader.exec_module(mod)
    return mod


def check_module(mod, mode: str, path: str, is_core: bool):
    need = MODE_ATTRS[mode] + (CORE_ATTRS if is_core else [])
    missing = [a for a in need if not hasattr(mod, a)]
    if missing:
        raise AttributeError(f"[{mode}] {path} 에 필요한 함수/상수가 없습니다: {missing} "
                             f"(--{mode}_module 경로가 맞는지 확인하세요)")

    opt = OPTIONAL_SEG_FUNCS.get(mode)
    if opt and not hasattr(mod, opt):
        print(f"[INIT] [{mode}] {Path(path).name} 에 {opt} 가 없음 -> {mode} 모드는 구간 단위 평가 없이 "
              f"{mode} 단위 지표만 계산합니다.")

    # chunk/sos 파일을 서로 바꿔 넘긴 경우를 잡는다 (함수 이름이 같아서 이름만으로는 구분 불가)
    has_sos_arg = "sos_consecutive" in inspect.signature(mod.evaluate_chunkwise).parameters \
        if hasattr(mod, "evaluate_chunkwise") else None
    if mode == "sos" and not has_sos_arg:
        raise ValueError(f"--sos_module({path})의 evaluate_chunkwise에 sos_consecutive 인자가 없습니다. "
                         f"SOS 버전 파일이 맞는지 확인하세요.")
    if mode == "chunk" and has_sos_arg:
        raise ValueError(f"--chunk_module({path})이 SOS 버전 파일입니다. 청크 버전 파일을 넘겨주세요.")


# ============================================================
# 파일 탐색 (0923_cali_test.py와 동일한 규칙)
# ============================================================

_NUM_RE = re.compile(r"(base|apnea)(\d+)\.csv$", re.IGNORECASE)


def _is_full_candidate_name(name: str) -> bool:
    n = name.lower()
    if "missing" in n:
        return False
    return ("green" in n) or ("full" in n)


_PART_RE = re.compile(r"part0*(\d+)(?!\d)", re.IGNORECASE)


def part_num_of(path: Path) -> Optional[int]:
    m = _PART_RE.search(path.name)
    return int(m.group(1)) if m else None


def find_full_candidates(root: str, part_policy: str = "part1_only"
                         ) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]]]:
    """subject 폴더 안의 원본(연속) csv 후보. 'part' 파일이 있으면 part 파일만 사용.

    part_policy
      part1_only : part 파일이 있으면 part1(가장 작은 번호)만 사용, 나머지 part는 제외 목록으로
      all        : part 파일 전부 사용
    returns (사용할 후보 {subject: [Path]}, 제외된 part {subject: [Path]})
    """
    by_subject: Dict[str, List[Path]] = {}
    for p in Path(root).rglob("*.csv"):
        if not _is_full_candidate_name(p.name):
            continue
        by_subject.setdefault(p.parent.name, []).append(p)

    result: Dict[str, List[Path]] = {}
    excluded: Dict[str, List[Path]] = {}
    for subject, files in by_subject.items():
        part_files = sorted((f for f in files if part_num_of(f) is not None),
                            key=lambda f: (part_num_of(f), f.name))
        other_files = sorted(f for f in files if part_num_of(f) is None)
        if not part_files:
            result[subject] = other_files
            continue
        if part_policy == "part1_only":
            first_num = part_num_of(part_files[0])
            if first_num != 1:
                print(f"[warn] {subject}: part1 파일이 없음 -> part{first_num} 을 대신 사용")
            keep = [f for f in part_files if part_num_of(f) == first_num]
            drop = [f for f in part_files if part_num_of(f) != first_num]
            result[subject] = keep
            if drop:
                excluded[subject] = drop
        else:
            result[subject] = part_files
    return result, excluded


def find_segment_raw_dirs(root: str) -> Dict[str, Path]:
    """<subject>/raw/base*.csv 가 있는 raw 폴더 -> {subject: raw_dir}"""
    result: Dict[str, Path] = {}
    root_path = Path(root)
    for p in [root_path] + list(root_path.rglob("raw")):
        if p.is_dir() and any(p.glob("base*.csv")):
            subject = p.parent.name if p.name == "raw" else p.name
            result[subject] = p
    return result


def list_session_files(raw_dir: Path, prefix: str) -> List[Tuple[int, Path]]:
    items = []
    for fp in raw_dir.glob(f"{prefix}*.csv"):
        m = _NUM_RE.search(fp.name)
        if m:
            items.append((int(m.group(2)), fp))
    return sorted(items, key=lambda x: x[0])


def ascii_safe(text: str) -> str:
    cleaned = re.sub(r"[^\x00-\x7F]+", "", text)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "query"


def person_id_of(subject: str) -> str:
    parts = subject.split("_")
    return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else subject


def posture_of(subject: str) -> str:
    last = subject.split("_")[-1].lower()
    return last if last in ("l", "s") else ""


def subject_date(subject: str) -> Optional[int]:
    m = re.match(r"^(\d{4})_", subject)
    return int(m.group(1)) if m else None


def read_value_ts(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """value + (있으면) timestamp(ns, int64). timestamp 파싱 실패 시 None."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    if "value" not in df.columns:
        raise ValueError(f"'value' column not found: {path}")
    ts = None
    if "timestamp" in df.columns:
        t = pd.to_datetime(df["timestamp"], errors="coerce")
        if t.notna().mean() > 0.9:
            ts = t.astype("int64").to_numpy()
    return df["value"].astype(float).to_numpy(), ts


def locate_cut(full_val: np.ndarray, full_ts: Optional[np.ndarray], cut_val: np.ndarray,
               cut_ts: Optional[np.ndarray], match_len: int) -> Optional[Dict]:
    """잘라낸 조각(cut)이 원본(full)의 몇 번째 샘플부터인지. 앞 match_len 샘플 값이 완전히 같은 위치를 찾고,
    여러 곳이면 timestamp가 가장 가까운 곳. 반환: start, end(샘플), match_ratio(조각 전체 일치율), n_hits."""
    L = min(match_len, len(cut_val))
    if L < 5 or len(full_val) < L:
        return None
    pat = cut_val[:L]
    cand = np.flatnonzero(full_val[: len(full_val) - L + 1] == pat[0]) if np.isfinite(pat[0]) else \
        np.flatnonzero(np.isnan(full_val[: len(full_val) - L + 1]))
    hits = [int(i) for i in cand if np.array_equal(full_val[i:i + L], pat, equal_nan=True)]
    if not hits:
        return None
    i = hits[0]
    if len(hits) > 1 and full_ts is not None and cut_ts is not None and len(cut_ts):
        i = min(hits, key=lambda h: abs(int(full_ts[h]) - int(cut_ts[0])))
    n = min(len(cut_val), len(full_val) - i)
    ratio = float(np.mean((full_val[i:i + n] == cut_val[:n]) | (np.isnan(full_val[i:i + n]) & np.isnan(cut_val[:n]))))
    return {"start": i, "end": i + len(cut_val), "match_ratio": ratio, "n_hits": len(hits)}


def read_value_csv(path: Path) -> np.ndarray:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    if "value" not in df.columns:
        raise ValueError(f"'value' column not found: {path}")
    return df["value"].astype(float).to_numpy()


# ============================================================
# calibration / beat 추출 / detector
# ============================================================

def compute_calibration(core, calib_raw: np.ndarray, max_seconds: Optional[float]):
    fs = core.FS
    if max_seconds is not None and max_seconds > 0:
        calib_raw = calib_raw[: int(round(max_seconds * fs))]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)   # Mean of empty slice (전부 NaN인 feature)
        ref_bt = core.process_raw_to_beat_table_offline(calib_raw, fs=fs)
        ref_seq = core.beat_table_to_seq_for_ref(ref_bt)
        if isinstance(ref_seq, tuple):          # v1.2 계열은 tuple을 반환 — 첫 원소가 seq
            ref_seq = ref_seq[0]

        if len(ref_seq) < 20:
            return None

        mu, sd = core.compute_baseline_stats(ref_seq)

        def _nanmean(col):
            if col not in ref_bt.columns or not len(ref_bt):
                return None
            v = float(np.nanmean(ref_bt[col].to_numpy(dtype=float)))
            return v if np.isfinite(v) else None

        info = {
            "calib_used_sec": round(len(calib_raw) / fs, 2),
            "num_ref_beats": int(len(ref_seq)),
            "ref_qi_mean": _nanmean("QI"),
            "ref_hr_mean": _nanmean("HR_bpm"),
        }
    for i, f in enumerate(core.BEAT_FEATURES):
        info[f"ref_mu_{f}"] = float(mu[i]) if np.isfinite(mu[i]) else None
        info[f"ref_sd_{f}"] = float(sd[i]) if np.isfinite(sd[i]) else None

    return ref_seq, mu, sd, info


def make_extractor(core, args):
    return core.RealtimeBeatExtractor(
        fs=core.FS,
        rolling_seconds=args.rolling_seconds,
        safe_margin_seconds=args.safe_margin_seconds,
        min_rr_sec=core.REF_QUERY_MIN_RR_SEC,
        max_rr_sec=core.REF_QUERY_MAX_RR_SEC,
    )


def make_detector(core, model, context_len, thr, mu, sd, args, device):
    return core.RealtimeApneaDetector(
        model=model, context_len=context_len, ref_mu=mu, ref_sd=sd,
        threshold_from_train=thr, hi=args.hi, lo=args.lo,
        smooth_win=args.smooth_win, min_run=args.min_run, device=device,
    )


def extract_query_beats(core, raw: np.ndarray, args) -> List[Dict]:
    """파일 전체(sample 0부터)를 packet 단위로 흘려 beat 목록을 얻는다. calibration과 무관 -> 파일당 1번."""
    ex = make_extractor(core, args)
    beats: List[Dict] = []
    for s in range(0, len(raw), args.packet_size):
        beats.extend(ex.feed_packet(raw[s:s + args.packet_size]))
    return beats


def run_detector(core, model, context_len, thr, ref_seq, mu, sd, beats, args, device):
    det = make_detector(core, model, context_len, thr, mu, sd, args, device)
    det.prefill_with_ref(ref_seq)
    rows = []
    for b in beats:
        r = det.update_with_beat(dict(b))
        if r is not None:
            rows.append(r)
    return pd.DataFrame(rows, columns=PRED_COLS), det.hi, det.lo


def run_streaming_original(core, model, context_len, thr, ref_seq, mu, sd, raw, args, device) -> pd.DataFrame:
    """검증용: 원래 test 코드처럼 extractor와 detector를 packet마다 번갈아 돌리는 방식."""
    ex = make_extractor(core, args)
    det = make_detector(core, model, context_len, thr, mu, sd, args, device)
    det.prefill_with_ref(ref_seq)
    rows = []
    for s in range(0, len(raw), args.packet_size):
        for b in ex.feed_packet(raw[s:s + args.packet_size]):
            r = det.update_with_beat(b)
            if r is not None:
                rows.append(r)
    return pd.DataFrame(rows, columns=PRED_COLS)


def preds_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if len(a) != len(b):
        return False
    for c in ["time_sec", "p_apnea", "p_apnea_smooth"]:
        x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        if not np.allclose(x, y, equal_nan=True, atol=1e-7):
            return False
    la = pd.to_numeric(a["pred_label"], errors="coerce").fillna(-1).to_numpy()
    lb = pd.to_numeric(b["pred_label"], errors="coerce").fillna(-1).to_numpy()
    return bool(np.array_equal(la, lb)) and bool((a["status"].to_numpy() == b["status"].to_numpy()).all())


# ============================================================
# 평가 (1011 함수 재사용 + calibration 구간 제외)
# ============================================================

def _flat_metrics(m: Dict, prefix: str) -> Dict:
    out = {}
    for k, short in METRIC_RENAME.items():
        out[f"{prefix}{short}"] = m.get(k)
    return out


def _metrics_from_detail(core, detail: pd.DataFrame, pred_col: str = "pred_label") -> Dict:
    ev = detail[detail["evaluated"].astype(bool)] if len(detail) else detail
    if not len(ev):
        m = core._binary_metrics(np.array([], dtype=int), np.array([], dtype=int))
        m.update(n_eval=0, n_eval_base=0, n_eval_apnea=0)
        return m
    y_true = pd.to_numeric(ev["gt_label"], errors="coerce").astype(int).to_numpy()
    y_pred = pd.to_numeric(ev[pred_col], errors="coerce").fillna(0).astype(int).to_numpy()
    m = core._binary_metrics(y_true, y_pred)
    m.update(n_eval=int(len(ev)), n_eval_base=int((y_true == 0).sum()), n_eval_apnea=int((y_true == 1).sum()))
    return m


def _exclude_by_time(detail: pd.DataFrame, regions: List[Tuple[float, float, str]],
                     t0_col: str, t1_col: Optional[str] = None) -> pd.DataFrame:
    """regions [(r0, r1, reason)] 과 겹치는 행을 평가에서 제외."""
    if not len(detail) or not regions:
        return detail
    df = detail.copy()
    t0 = df[t0_col].to_numpy(dtype=float)
    t1 = df[t1_col].to_numpy(dtype=float) if t1_col else t0
    for r0, r1, reason in regions:
        hit = (t0 <= r1) & (t1 >= r0) if t1_col is None else (t0 < r1) & (t1 > r0)
        newly = hit & df["evaluated"].astype(bool).to_numpy()
        df.loc[newly, "evaluated"] = False
        df.loc[newly, "exclude_reason"] = reason
    return df


def _segment_metrics(core, seg_detail: pd.DataFrame, delay_col: str) -> Dict:
    m = _metrics_from_detail(core, seg_detail)
    ev = seg_detail[seg_detail["evaluated"].astype(bool)] if len(seg_detail) else seg_detail
    if len(ev):
        d = pd.to_numeric(ev.loc[(ev["gt_label"] == 1) & (ev["pred_label"] == 1), delay_col], errors="coerce").dropna()
        m["mean_delay_sec"] = float(d.mean()) if len(d) else None
    else:
        m["mean_delay_sec"] = None
    return m


def _beat_score_stats(beat_detail: pd.DataFrame) -> Dict:
    """threshold/hysteresis와 무관한 연속 지표: 평가 beat에서 p_apnea_smooth의 AUC, 클래스별 평균."""
    out = {"auc": None, "mean_p_base": None, "mean_p_apnea": None}
    if not len(beat_detail):
        return out
    ev = beat_detail[beat_detail["evaluated"].astype(bool)]
    if not len(ev):
        return out
    y = pd.to_numeric(ev["gt_label"], errors="coerce").astype(int).to_numpy()
    p = pd.to_numeric(ev["p_apnea_smooth"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    if (y == 0).any():
        out["mean_p_base"] = float(p[y == 0].mean())
    if (y == 1).any():
        out["mean_p_apnea"] = float(p[y == 1].mean())
    if (y == 0).any() and (y == 1).any():
        # Mann-Whitney U 기반 AUC (sklearn roc_auc_score와 동일, 동점 평균 rank 처리)
        ranks = pd.Series(p).rank(method="average").to_numpy()
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        out["auc"] = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return out


def eval_beat(mod, core, segs, pred_df, regions, args) -> Dict:
    detail, _, _ = mod.evaluate_beatwise(segs, pred_df, ref_seconds=0.0, apnea_grace_sec=args.apnea_grace_sec)
    detail = _exclude_by_time(detail, regions, "time_sec")
    unit = _metrics_from_detail(core, detail)
    unit.update(_beat_score_stats(detail))

    seg_detail, seg = None, None
    if hasattr(mod, OPTIONAL_SEG_FUNCS["beat"]):
        seg_detail, _ = mod.evaluate_segment_alarm_beat(
            segs, pred_df, ref_seconds=0.0, apnea_grace_sec=args.apnea_grace_sec,
            post_apnea_sec=args.post_apnea_sec, alarm_consecutive=args.beat_alarm_consecutive,
        )
        seg = _segment_metrics(core, seg_detail, "alarm_delay_from_start_sec")
    return {"unit": unit, "seg": seg, "unit_detail": detail, "seg_detail": seg_detail}


def eval_chunk(mod, core, segs, pred_df, n_samples, regions, args) -> Dict:
    detail, _, _ = mod.evaluate_chunkwise(
        segs, pred_df, n_samples=n_samples, ref_seconds=0.0,
        apnea_grace_sec=args.apnea_grace_sec, chunk_sec=args.chunk_sec, step_sec=args.chunk_step_sec,
        post_apnea_sec=args.post_apnea_sec, gt_apnea_ratio=args.gt_apnea_ratio,
        pred_vote_ratio=args.pred_vote_ratio,
    )
    detail = _exclude_by_time(detail, regions, "chunk_start_sec", "chunk_end_sec")
    unit = _metrics_from_detail(core, detail)

    seg_detail, seg = None, None
    if hasattr(mod, OPTIONAL_SEG_FUNCS["chunk"]):
        seg_detail, _ = mod.evaluate_segment_alarm(
            segs, detail, ref_seconds=0.0, apnea_grace_sec=args.apnea_grace_sec,
            post_apnea_sec=args.post_apnea_sec, alarm_consecutive=args.chunk_alarm_consecutive,
        )
        seg = _segment_metrics(core, seg_detail, "alarm_delay_from_start_sec")
    return {"unit": unit, "seg": seg, "unit_detail": detail, "seg_detail": seg_detail}


def eval_sos(mod, core, segs, pred_df, n_samples, regions, args) -> Dict:
    detail, _, _, _ = mod.evaluate_chunkwise(
        segs, pred_df, n_samples=n_samples, ref_seconds=0.0,
        apnea_grace_sec=args.apnea_grace_sec, chunk_sec=args.chunk_sec, step_sec=args.chunk_step_sec,
        post_apnea_sec=args.post_apnea_sec, gt_apnea_ratio=args.gt_apnea_ratio,
        pred_vote_ratio=args.pred_vote_ratio, sos_consecutive=args.sos_consecutive,
    )
    detail = _exclude_by_time(detail, regions, "chunk_start_sec", "chunk_end_sec")
    unit = _metrics_from_detail(core, detail)

    seg_detail, _ = mod.evaluate_segment_sos(
        segs, detail, ref_seconds=0.0, apnea_grace_sec=args.apnea_grace_sec,
        post_apnea_sec=args.post_apnea_sec, sos_consecutive=args.sos_consecutive,
    )
    seg = _segment_metrics(core, seg_detail, "sos_delay_from_start_sec")

    # 오경보 SOS 횟수 (apnea 확인 범위 밖에서 새로 울린 SOS, calibration/평가 제외 구간에서 울린 건 빼고)
    n_false, n_false_base = 0, 0
    if len(detail) and "sos_onset" in detail.columns:
        apnea_segs = [g for g in segs if g.label == 1]
        for _, r in detail[detail["sos_onset"] == 1].iterrows():
            te = float(r["chunk_end_sec"])
            if any(r0 <= te <= r1 for r0, r1, _ in regions):
                continue
            if any(g.t_start < te <= g.t_end + args.post_apnea_sec for g in apnea_segs):
                continue
            n_false += 1
            if any(g.label == 0 and g.t_start <= te <= g.t_end for g in segs):
                n_false_base += 1
    seg["false_sos_onsets"] = n_false
    seg["false_sos_onsets_in_base"] = n_false_base
    return {"unit": unit, "seg": seg, "unit_detail": detail, "seg_detail": seg_detail}


# ============================================================
# 플롯
# ============================================================

def plot_calib_result(core, raw, pred_df, all_segs, eval_segs, calib_region, results, hi, lo,
                      title, out_png, args):
    fs = core.FS
    t = np.arange(len(raw)) / fs
    x_max = float(t[-1]) if len(t) else 0.0
    cs, ce = calib_region

    fig, axes = plt.subplots(3, 1, figsize=(18, 12), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 1.6]})
    ax1, ax2, ax3 = axes

    # ---- 1) raw PPG ----
    ax1.plot(t, raw, linewidth=0.8, color="black", alpha=0.8)
    ax1.axvspan(cs, ce, color="green", alpha=0.18, label="Calibration source (excluded)")
    ok = pred_df[pred_df["pred_label"].notna()]
    if len(ok):
        for s in core.segments_from_labels(ok["time_sec"].to_numpy(dtype=float),
                                           ok["pred_label"].to_numpy(dtype=float)):
            if int(s["label"]) == 1:
                ax1.axvspan(s["start_sec"], s["end_sec"], color="red", alpha=0.25, label="Predicted apnea (beat)")
    h, l = ax1.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax1.legend(uniq.values(), uniq.keys(), loc="upper right")
    ax1.set_title(title)
    ax1.set_ylabel("PPG value")

    # ---- 2) probability ----
    okp = pred_df[pred_df["status"] == "ok"]
    if len(okp):
        ax2.plot(okp["time_sec"], okp["p_apnea"], linewidth=0.8, alpha=0.5, label="p_apnea")
        ax2.plot(okp["time_sec"], okp["p_apnea_smooth"], linewidth=1.8, label="p_apnea_smooth")
    ax2.axhline(hi, color="red", linestyle="--", linewidth=1.2, label=f"hi={hi:.2f}")
    ax2.axhline(lo, color="orange", linestyle="--", linewidth=1.2, label=f"lo={lo:.2f}")
    for g in all_segs:
        if g.name.startswith("base") and (g.t_start, g.t_end) == (cs, ce):
            continue
        if g.label == 1:
            ax2.axvspan(g.t_start, g.t_end, color="gold", alpha=0.25)
            g_end = min(g.t_end, g.t_start + args.apnea_grace_sec)
            ax2.axvspan(g.t_start, g_end, facecolor="none", edgecolor="dimgray", hatch="///", linewidth=0)
        else:
            ax2.axvspan(g.t_start, g.t_end, color="tab:blue", alpha=0.12)
    ax2.axvspan(cs, ce, color="green", alpha=0.18)
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("Probability")
    ax2.set_title("blue=base(GT 0), gold=apnea(GT 1), hatch=grace (excluded), green=calibration source")
    ax2.legend(loc="upper right")

    # ---- 3) timeline ----
    rows = [("GT", 0)]
    y = 1
    if "beat" in results:
        rows.append(("Beat pred", y)); y += 1
    if "chunk" in results:
        rows.append(("Chunk vote", y)); y += 1
    if "sos" in results:
        rows.append(("SOS", y)); y += 1

    for g in all_segs:
        is_calib = (g.t_start, g.t_end) == (cs, ce)
        color = "green" if is_calib else ("gold" if g.label == 1 else "tab:blue")
        ax3.barh(0, g.t_end - g.t_start, left=g.t_start, height=0.6, color=color, alpha=0.6)

    # 구간 O/X 표시: sos > chunk > beat 우선
    mark_src = next((m for m in ("sos", "chunk", "beat")
                     if m in results and results[m]["seg_detail"] is not None), None)
    marks = {}
    if mark_src:
        for _, r in results[mark_src]["seg_detail"].iterrows():
            marks[r["segment"]] = "-" if not r["evaluated"] else ("O" if r["correct"] else "X")
    for g in all_segs:
        is_calib = (g.t_start, g.t_end) == (cs, ce)
        txt = f"{g.name} (calib)" if is_calib else f"{g.name} {marks.get(g.name, '')}"
        ax3.text((g.t_start + g.t_end) / 2, -0.45, txt, ha="center", va="top", fontsize=7,
                 color="tab:red" if marks.get(g.name) == "X" else "black")

    ydict = dict(rows)
    if "beat" in results and len(ok):
        for s in core.segments_from_labels(ok["time_sec"].to_numpy(dtype=float),
                                           ok["pred_label"].to_numpy(dtype=float)):
            if int(s["label"]) == 1:
                ax3.barh(ydict["Beat pred"], s["end_sec"] - s["start_sec"], left=s["start_sec"],
                         height=0.5, color="red", alpha=0.7)
    for key, name, col in (("chunk", "Chunk vote", "pred_label"), ("sos", "SOS", "sos_label")):
        if key not in results:
            continue
        cd = results[key]["unit_detail"]
        if not len(cd):
            continue
        hit = pd.to_numeric(cd[col], errors="coerce").fillna(0).to_numpy() == 1
        for (_, r), h1 in zip(cd.iterrows(), hit):
            if h1:
                mid = (r["chunk_start_sec"] + r["chunk_end_sec"]) / 2
                half = args.chunk_step_sec / 2
                ax3.barh(ydict[name], 2 * half, left=mid - half, height=0.5,
                         color="crimson" if key == "sos" else "orange", alpha=0.85)

    ax3.set_yticks([v for _, v in rows])
    ax3.set_yticklabels([n for n, _ in rows])
    ax3.set_ylim(-0.9, len(rows) - 0.4)
    ax3.set_xlabel("Time (s)")
    ax3.set_xlim(0, x_max)

    def _p(v):
        return f"{v * 100:.0f}%" if v is not None else "N/A"

    lines = []
    if "beat" in results:
        u, s = results["beat"]["unit"], results["beat"]["seg"]
        auc = u.get("auc")
        lines.append(f"[beat]  balAcc={_p(u.get('balanced_accuracy'))} Rec={_p(u.get('recall_sensitivity'))} "
                     f"Spec={_p(u.get('specificity'))} AUC={auc:.2f}" if auc is not None else
                     f"[beat]  balAcc={_p(u.get('balanced_accuracy'))} Rec={_p(u.get('recall_sensitivity'))} "
                     f"Spec={_p(u.get('specificity'))} AUC=N/A")
        if s is not None:
            lines.append(f"        segment: TP={s['TP']} FN={s['FN']} TN={s['TN']} FP={s['FP']}")
    if "chunk" in results:
        u, s = results["chunk"]["unit"], results["chunk"]["seg"]
        lines.append(f"[chunk] balAcc={_p(u.get('balanced_accuracy'))} Rec={_p(u.get('recall_sensitivity'))} "
                     f"Spec={_p(u.get('specificity'))}")
        if s is not None:
            lines.append(f"        segment: TP={s['TP']} FN={s['FN']} TN={s['TN']} FP={s['FP']}")
    if "sos" in results:
        u, s = results["sos"]["unit"], results["sos"]["seg"]
        lines.append(f"[SOS]   segment Acc={_p(s.get('accuracy'))} TP={s['TP']} FN={s['FN']} TN={s['TN']} "
                     f"FP={s['FP']} false SOS={s['false_sos_onsets']}")
    ax3.text(1.005, 1.0, "\n".join(lines), transform=ax3.transAxes, va="top", ha="left",
             fontsize=8, family="monospace", bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))

    plt.tight_layout()
    plt.savefig(out_png, dpi=args.plot_dpi, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# subject 단위 sweep
# ============================================================

def run_subject(mods, core, model, context_len, thr, subject, candidates, raw_dir, args, device,
                state, excluded_parts: Optional[List[Path]] = None
                ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    excluded_parts = excluded_parts or []
    rows: List[Dict] = []
    seg_rows: List[Dict] = []
    skipped: List[Dict] = []
    fs = core.FS

    # ---- 1. 후보 파일마다 base/apnea 정렬 (sample-index 좌표계) ----
    #      build_ground_truth 에는 base*/apnea* 만 복사한 임시 폴더를 넘김 (cali.csv 등이 섞이지 않게)
    cand_segs: Dict[Path, list] = {}
    full_vt: Dict[Path, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for fp in list(raw_dir.glob("base*.csv")) + list(raw_dir.glob("apnea*.csv")):
            if _NUM_RE.search(fp.name):
                shutil.copy2(fp, Path(tmp) / fp.name)
        for cand in candidates:
            print(f"[ALIGN] {subject}: {cand.name}")
            try:
                segs, _ = core.build_ground_truth(
                    input_csv=str(cand), gt_dir=tmp,
                    match_len=args.gt_match_len, search_pad_sec=args.gt_search_pad_sec,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[ALIGN][ERROR] {cand.name}: {type(e).__name__}: {e}")
                segs = []
            cand_segs[cand] = segs

    # cali 위치 찾기 방법(값 일치)이 build_ground_truth 와 같은 좌표를 주는지 base 구간으로 확인
    for cand, segs in cand_segs.items():
        try:
            full_vt[cand] = read_value_ts(cand)
        except Exception as e:  # noqa: BLE001
            print(f"[ALIGN-CHECK][ERROR] {cand.name}: {e}")
            continue
        diffs = []
        for g in segs:
            fp = raw_dir / f"{g.name}.csv"
            if not g.name.startswith("base") or not fp.is_file():
                continue
            cv, cts = read_value_ts(fp)
            loc = locate_cut(full_vt[cand][0], full_vt[cand][1], cv, cts, args.gt_match_len)
            if loc is not None:
                diffs.append(abs(loc["start"] / fs - g.t_start))
        if diffs:
            mx = max(diffs)
            print(f"[ALIGN-CHECK] {cand.name}: base 구간 {len(diffs)}개, build_ground_truth vs 값 일치 위치 "
                  f"최대 차이 {mx:.2f}s" + ("  <- 1초 이상 차이: cali 위치를 믿기 어려움, 확인 필요" if mx >= 1.0 else ""))

    raw_cache: Dict[Path, np.ndarray] = {}
    beat_cache: Dict[Path, List[Dict]] = {}

    subject_dir = Path(args.outdir) / subject

    for calib_name in args.calib_names:
        if args.only_bases and calib_name not in args.only_bases:
            continue
        calib_path = raw_dir / f"{calib_name}.csv"
        if not calib_path.is_file():
            print(f"[skip] {subject} {calib_name}: {calib_path.name} 파일 없음")
            skipped.append({"subject": subject, "calib_base": calib_name, "reason": "calib_file_missing"})
            continue

        # 위치: build_ground_truth 가 찾은 구간이 있으면 그것, 없으면(cali 등) 값 일치로 직접 찾기
        owners = [c for c, segs in cand_segs.items() if any(g.name == calib_name for g in segs)]
        align_how, match_ratio = "ground_truth", 1.0
        if owners:
            if len(owners) > 1:
                print(f"[warn] {subject} {calib_name}: 여러 파일({[o.name for o in owners]})에 정렬됨 -> 첫 번째 사용")
            query_path = owners[0]
            calib_seg = next(g for g in cand_segs[query_path] if g.name == calib_name)
            calib_region = (calib_seg.t_start, calib_seg.t_end)
        else:
            cv, cts = read_value_ts(calib_path)
            query_path, loc = None, None
            for cand in candidates:
                if cand not in full_vt:
                    continue
                l_ = locate_cut(full_vt[cand][0], full_vt[cand][1], cv, cts, args.gt_match_len)
                if l_ is not None and l_["match_ratio"] >= args.min_match_ratio:
                    query_path, loc = cand, l_
                    break
            if query_path is None:
                reason = "part_excluded" if excluded_parts else "not_aligned_in_any_file"
                print(f"[skip] {subject} {calib_name}: {[c.name for c in candidates]} 안에서 위치를 못 찾음 ({reason})")
                skipped.append({"subject": subject, "calib_base": calib_name, "reason": reason})
                continue
            calib_region = (loc["start"] / fs, loc["end"] / fs)
            align_how, match_ratio = "value_match", loc["match_ratio"]
            print(f"[ALIGN] {subject} {calib_name}: {query_path.name} 의 {calib_region[0]:.1f}~{calib_region[1]:.1f}s "
                  f"(값 일치율 {match_ratio:.3f}, 후보 위치 {loc['n_hits']}개)")
        all_segs = cand_segs[query_path]

        # ---- 2. calibration (baseK cut 파일) ----
        try:
            calib_raw = read_value_csv(calib_path)
            calib = compute_calibration(core, calib_raw, args.calib_max_seconds)
        except Exception as e:  # noqa: BLE001
            skipped.append({"subject": subject, "calib_base": calib_name, "reason": f"calib_error: {e}"})
            continue
        if calib is None:
            print(f"[skip] {subject} {calib_name}: reference beat < 20")
            skipped.append({"subject": subject, "calib_base": calib_name, "reason": "ref_beats_lt_20"})
            continue
        ref_seq, mu, sd, calib_info = calib

        # ---- 3. query 파일 beat 추출 (파일당 1번, 캐시) ----
        if query_path not in beat_cache:
            t0 = time.time()
            raw_cache[query_path] = read_value_csv(query_path)
            beat_cache[query_path] = extract_query_beats(core, raw_cache[query_path], args)
            print(f"[BEATS] {query_path.name}: {len(beat_cache[query_path])} beats "
                  f"({len(raw_cache[query_path]) / fs:.0f}s 신호, {time.time() - t0:.1f}s 소요)")
        raw = raw_cache[query_path]
        beats = beat_cache[query_path]

        # ---- 4. detector ----
        pred_df, hi, lo = run_detector(core, model, context_len, thr, ref_seq, mu, sd, beats, args, device)

        if args.verify_cache and not state.get("verified"):
            ref_pred = run_streaming_original(core, model, context_len, thr, ref_seq, mu, sd, raw, args, device)
            same = preds_equal(pred_df, ref_pred)
            state["verified"] = True
            print(f"[VERIFY] beat 캐시 결과 == 원래 순차 루프 결과: {same}")
            if not same:
                raise RuntimeError("beat 캐시 결과가 원래 순차 루프와 다릅니다. --verify_cache 결과를 확인하세요.")

        # ---- 5. 평가 대상 구간 / 제외 구간 ----
        eval_segs = [g for g in all_segs if g.name != calib_name]
        regions = [(calib_region[0], calib_region[1], "calib_source")]
        if args.eval_scope == "after_calib":
            eval_segs = [g for g in eval_segs if g.t_start >= calib_region[1]]
            regions.append((0.0, calib_region[1], "before_calib"))

        if not eval_segs:
            skipped.append({"subject": subject, "calib_base": calib_name, "reason": "no_eval_segments"})
            continue

        n_samples = len(raw)
        results: Dict[str, Dict] = {}
        if "beat" in mods:
            results["beat"] = eval_beat(mods["beat"], core, eval_segs, pred_df, regions, args)
        if "chunk" in mods:
            results["chunk"] = eval_chunk(mods["chunk"], core, eval_segs, pred_df, n_samples, regions, args)
        if "sos" in mods:
            results["sos"] = eval_sos(mods["sos"], core, eval_segs, pred_df, n_samples, regions, args)

        # ---- 6. 한 줄 요약 ----
        row = {
            "subject": subject,
            "person_id": person_id_of(subject),
            "posture": posture_of(subject),
            "calib_base": calib_name,
            "query_file": query_path.name,
            "excluded_parts": ";".join(p.name for p in excluded_parts),
            "calib_align": align_how,
            "calib_match_ratio": round(match_ratio, 4),
            "calib_start_sec": round(calib_region[0], 2),
            "calib_end_sec": round(calib_region[1], 2),
            "eval_scope": args.eval_scope,
            "n_eval_base_segs": sum(1 for g in eval_segs if g.label == 0),
            "n_eval_apnea_segs": sum(1 for g in eval_segs if g.label == 1),
            "num_query_beats": len(beats),
            "num_ok_predictions": int((pred_df["status"] == "ok").sum()),
            **calib_info,
        }
        if "beat" in results:
            u, s = results["beat"]["unit"], results["beat"]["seg"]
            row.update(_flat_metrics(u, "beat_"))
            row.update({"beat_n_eval": u["n_eval"], "beat_auc": u["auc"],
                        "beat_mean_p_base": u["mean_p_base"], "beat_mean_p_apnea": u["mean_p_apnea"]})
            if s is not None:
                row.update(_flat_metrics(s, "beatseg_"))
                row["beatseg_mean_delay_sec"] = s["mean_delay_sec"]
        if "chunk" in results:
            u, s = results["chunk"]["unit"], results["chunk"]["seg"]
            row.update(_flat_metrics(u, "chunk_"))
            row["chunk_n_eval"] = u["n_eval"]
            if s is not None:
                row.update(_flat_metrics(s, "chunkseg_"))
                row["chunkseg_mean_delay_sec"] = s["mean_delay_sec"]
        if "sos" in results:
            u, s = results["sos"]["unit"], results["sos"]["seg"]
            row.update(_flat_metrics(u, "sos_chunk_"))
            row["sos_chunk_n_eval"] = u["n_eval"]
            row.update(_flat_metrics(s, "sos_seg_"))
            row.update({"sos_seg_mean_delay_sec": s["mean_delay_sec"],
                        "sos_false_onsets": s["false_sos_onsets"],
                        "sos_false_onsets_in_base": s["false_sos_onsets_in_base"]})
        rows.append(row)

        for mode, res in results.items():
            sd_df = res["seg_detail"]
            if sd_df is None:
                continue
            delay_col = "sos_delay_from_start_sec" if mode == "sos" else "alarm_delay_from_start_sec"
            for _, r in sd_df.iterrows():
                seg_rows.append({
                    "subject": subject, "calib_base": calib_name, "query_file": query_path.name,
                    "mode": mode, "segment": r["segment"], "gt_label": r["gt_label"],
                    "t_start_sec": r["t_start_sec"], "t_end_sec": r["t_end_sec"],
                    "pred_label": r["pred_label"], "correct": r["correct"], "evaluated": r["evaluated"],
                    "delay_from_start_sec": r.get(delay_col),
                })

        # ---- 7. 저장 ----
        cdir = subject_dir / calib_name
        cdir.mkdir(parents=True, exist_ok=True)
        if not args.no_details:
            pred_df.to_csv(cdir / "pred.csv", index=False)
            name_map = {"beat": "beat_detail.csv", "chunk": "chunk_detail.csv", "sos": "sos_chunk_detail.csv"}
            for mode, res in results.items():
                res["unit_detail"].to_csv(cdir / name_map[mode], index=False)
                if res["seg_detail"] is not None:
                    res["seg_detail"].to_csv(cdir / f"seg_{mode}.csv", index=False)
        if not args.no_plot:
            title = f"{ascii_safe(subject)} | query={ascii_safe(query_path.stem)} | calib={calib_name}"
            try:
                plot_calib_result(core, raw, pred_df, all_segs, eval_segs, calib_region, results, hi, lo,
                                  title, str(cdir / "plot.png"), args)
            except Exception as e:  # noqa: BLE001 - 플롯 실패로 결과가 날아가지 않게
                print(f"[PLOT][ERROR] {subject} {calib_name}: {type(e).__name__}: {e}")

        _print_row(row)

    if rows:
        subject_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(subject_dir / "calib_summary.csv", index=False, encoding="utf-8-sig")
    return rows, seg_rows, skipped


def _pct(v) -> str:
    try:
        return f"{float(v) * 100:5.1f}%" if v is not None and np.isfinite(float(v)) else "  N/A "
    except (TypeError, ValueError):
        return "  N/A "


def _print_row(r: Dict):
    parts = [f"[RESULT] {r['subject']} {r['calib_base']}:"]
    if "beat_bal_acc" in r:
        parts.append(f"beat balAcc {_pct(r['beat_bal_acc'])}")
    if "chunk_bal_acc" in r:
        parts.append(f"chunk balAcc {_pct(r['chunk_bal_acc'])}")
    if "sos_seg_acc" in r:
        parts.append(f"SOS seg Acc {_pct(r['sos_seg_acc'])} "
                     f"(TP{r['sos_seg_TP']}/FN{r['sos_seg_FN']}/TN{r['sos_seg_TN']}/FP{r['sos_seg_FP']})")
    print("  ".join(parts))


# ============================================================
# main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="baseK를 하나씩 calibration으로 써서 원본 파일 전체에 test + beat/chunk/SOS 정확도")

    ap.add_argument("--full_data_root", type=str, required=True)
    ap.add_argument("--segments_data_root", type=str, required=True)
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--outdir", type=str, default="1126_test_sweep_outputs")
    ap.add_argument("--calib_names", type=str, nargs="+", default=["cali", "base1", "base2", "base3"],
                    help="후보 calibration 파일 이름 (raw/<이름>.csv). 순서 = 재측정 순서")
    ap.add_argument("--min_match_ratio", type=float, default=0.99,
                    help="cali 위치 찾기: 조각 전체 값 일치율이 이 이상이어야 인정")

    ap.add_argument("--eval_modes", type=str, nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--beat_module", type=str, default=DEFAULT_MODULES["beat"])
    ap.add_argument("--chunk_module", type=str, default=DEFAULT_MODULES["chunk"])
    ap.add_argument("--sos_module", type=str, default=DEFAULT_MODULES["sos"])

    ap.add_argument("--part_policy", type=str, default="part1_only", choices=["part1_only", "all"],
                    help="part1_only: part로 나뉜 subject는 part1만 test/정확도 반영 (part2=손 위치 변경 자세 제외) "
                         "/ all: part 전부 사용")
    ap.add_argument("--subjects", type=str, nargs="*", default=None, help="이 subject들만 실행 (디버깅용)")
    ap.add_argument("--only_bases", type=str, nargs="*", default=None, help="예: base1 base3 (디버깅용)")
    ap.add_argument("--eval_scope", type=str, default="all", choices=["all", "after_calib"],
                    help="all: calibration 구간만 빼고 파일 전체 평가 / after_calib: calibration 이후 구간만 평가")
    ap.add_argument("--calib_max_seconds", type=float, default=None,
                    help="baseK cut 파일 앞에서 이 길이만 calibration에 사용 (기본: 파일 전체, 0923과 동일)")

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
    ap.add_argument("--post_apnea_sec", type=float, default=6.0)
    ap.add_argument("--chunk_sec", type=float, default=12.0)
    ap.add_argument("--chunk_step_sec", type=float, default=6.0)
    ap.add_argument("--gt_apnea_ratio", type=float, default=0.5)
    ap.add_argument("--pred_vote_ratio", type=float, default=0.5)
    ap.add_argument("--beat_alarm_consecutive", type=int, default=1,
                    help="[beat 구간 단위] apnea beat가 이 개수만큼 연속이면 알람 (1011_beat 기본 1)")
    ap.add_argument("--chunk_alarm_consecutive", type=int, default=1,
                    help="[chunk 구간 단위] apnea 청크가 이 개수만큼 연속이면 알람 (1011_chunk 기본 1)")
    ap.add_argument("--sos_consecutive", type=int, default=3,
                    help="[SOS] apnea 청크가 이 개수만큼 연속이면 SOS (1011_sos 기본 3)")

    ap.add_argument("--verify_cache", action="store_true",
                    help="첫 calibration에서 beat 캐시 결과가 원래 순차 루프와 같은지 확인 (1회 추가 추출)")
    ap.add_argument("--no_plot", action="store_true")
    ap.add_argument("--no_details", action="store_true", help="calibration별 detail csv 저장 생략")
    ap.add_argument("--plot_dpi", type=int, default=130)

    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 모듈 로드 ----
    modes = [m for m in MODES if m in args.eval_modes]
    mod_paths = {"beat": args.beat_module, "chunk": args.chunk_module, "sos": args.sos_module}
    mods = {}
    for i, m in enumerate(modes):
        mods[m] = load_module(mod_paths[m], f"acc_module_{m}")
        check_module(mods[m], m, mod_paths[m], is_core=(i == 0))
    core = mods[modes[0]]
    print(f"[INIT] eval modes = {modes}, 신호처리/추론 core = {mod_paths[modes[0]]}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, context_len, thr = core.load_model(args.model_path, device)
    model_cfg = torch.load(args.model_path, map_location="cpu").get("config", {})

    # ---- subject 매칭 ----
    full_cands, excluded_parts = find_full_candidates(args.full_data_root, args.part_policy)
    if excluded_parts:
        print(f"[INIT] part_policy={args.part_policy}: {len(excluded_parts)}개 subject에서 part1만 사용")
        for s_, ps in sorted(excluded_parts.items()):
            print(f"         {s_}: 제외 {[p.name for p in ps]}")
    raw_dirs = find_segment_raw_dirs(args.segments_data_root)
    subjects = sorted(set(full_cands) & set(raw_dirs))
    only_full = sorted(set(full_cands) - set(raw_dirs))
    only_seg = sorted(set(raw_dirs) - set(full_cands))
    if only_full:
        print(f"[info] full 파일만 있고 base cut이 없어 스킵: {only_full}")
    if only_seg:
        print(f"[info] base cut만 있고 full 파일이 없어 스킵: {only_seg}")
    if args.subjects:
        missing = sorted(set(args.subjects) - set(subjects))
        if missing:
            print(f"[warn] --subjects 중 두 루트에서 매칭되지 않은 subject: {missing}")
        subjects = [s for s in subjects if s in set(args.subjects)]
    print(f"[INIT] 날짜 필터 없음: test 폴더에서 GT와 매칭된 subject {len(subjects)}개 전부 테스트")
    for s_ in subjects:
        has_cali = (raw_dirs[s_] / "cali.csv").is_file()
        print(f"         {s_:28s} query={[c.name for c in full_cands[s_]]}  cali={'O' if has_cali else 'X (base로만 평가)'}")
    if not subjects:
        raise ValueError("두 루트에서 이름이 매칭되는 subject 폴더를 찾지 못했습니다.")
    print(f"[INIT] matched {len(subjects)} subject(s)")

    with open(out / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "modules": {m: str(Path(mod_paths[m]).resolve()) for m in modes},
                   "core_module": mod_paths[modes[0]], "model_config": model_cfg,
                   "threshold_from_train": thr, "device": device,
                   "excluded_parts": {s_: [str(p) for p in ps] for s_, ps in excluded_parts.items()}}, f, ensure_ascii=False, indent=2, default=str)

    all_rows, all_seg_rows, all_skipped = [], [], []
    state: Dict = {}
    t_start = time.time()

    for i, subject in enumerate(subjects, start=1):
        cands = full_cands[subject]
        print(f"\n===== [{i}/{len(subjects)}] {subject} (query 후보: {[c.name for c in cands]}) =====")
        try:
            rows, seg_rows, skipped = run_subject(mods, core, model, context_len, thr, subject, cands,
                                                  raw_dirs[subject], args, device, state,
                                                  excluded_parts=excluded_parts.get(subject))
        except Exception as e:  # noqa: BLE001 - 한 subject 실패해도 계속
            traceback.print_exc()
            all_skipped.append({"subject": subject, "calib_base": None, "reason": f"subject_error: {type(e).__name__}: {e}"})
            continue
        all_rows += rows
        all_seg_rows += seg_rows
        all_skipped += skipped

    # ---- 저장 ----
    summary = pd.DataFrame(all_rows)
    summary.to_csv(out / "calib_sweep_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_seg_rows).to_csv(out / "calib_sweep_segments_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_skipped, columns=["subject", "calib_base", "reason"]).to_csv(
        out / "calib_sweep_skipped.csv", index=False, encoding="utf-8-sig")

    # ---- 콘솔 요약 ----
    print("\n" + "=" * 110)
    if len(summary):
        hdr = f"{'subject':24s} {'calib':7s}"  # calib = cali / base1 / ...
        if "beat_bal_acc" in summary:
            hdr += f" {'beatBA':>7s} {'AUC':>5s}"
        if "chunk_bal_acc" in summary:
            hdr += f" {'chunkBA':>7s}"
        if "sos_seg_acc" in summary:
            hdr += f" {'SOSacc':>7s} {'TP':>3s} {'FN':>3s} {'TN':>3s} {'FP':>3s} {'fSOS':>4s}"
        print(hdr)
        print("-" * 110)
        for _, r in summary.iterrows():
            line = f"{str(r['subject'])[:24]:24s} {r['calib_base']:7s}"
            if "beat_bal_acc" in summary:
                auc = r.get("beat_auc")
                line += f" {_pct(r['beat_bal_acc']):>7s} {auc:5.2f}" if pd.notna(auc) else \
                    f" {_pct(r['beat_bal_acc']):>7s} {'N/A':>5s}"
            if "chunk_bal_acc" in summary:
                line += f" {_pct(r['chunk_bal_acc']):>7s}"
            if "sos_seg_acc" in summary:
                line += (f" {_pct(r['sos_seg_acc']):>7s} {int(r['sos_seg_TP']):3d} {int(r['sos_seg_FN']):3d} "
                         f"{int(r['sos_seg_TN']):3d} {int(r['sos_seg_FP']):3d} {int(r['sos_false_onsets']):4d}")
            print(line)
        print("-" * 110)

        # 같은 사람 안에서 calibration에 따라 결과가 얼마나 흔들리는지 (good/bad 라벨 기준 잡기용)
        key = next((k for k in ("beat_bal_acc", "chunk_bal_acc", "sos_seg_acc") if k in summary), None)
        if key:
            g = summary.groupby("subject")[key].agg(["count", "min", "max", "mean"])
            g["range"] = g["max"] - g["min"]
            print(f"[subject별 {key} 분포] (range가 클수록 calibration 선택에 민감)")
            print(g.round(3).to_string())
    print("=" * 110)
    print(f"calibration {len(summary)}개 평가, 스킵 {len(all_skipped)}개, 총 {time.time() - t_start:.0f}s")
    print(f"Saved: {out / 'calib_sweep_all.csv'}")
    print(f"Saved: {out / 'calib_sweep_segments_all.csv'}")
    print(f"Saved: {out / 'calib_sweep_skipped.csv'}")


if __name__ == "__main__":
    main()