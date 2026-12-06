#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
1126_eval_calib_benefit.py
캘브 모델이 무호흡 알고리즘에 얼마나 도움이 되는지 새 데이터(10월 이후, part1)로 테스트한다.

입력
  --sweep_dir            : 1126_test_sweep.py 결과 폴더 (calib_sweep_all.csv, calib_sweep_segments_all.csv)
                           -> 후보 calibration(cali, base1, base2, base3) 각각으로 돌린 무호흡 정확도
  --model                : train_calib_classifier.py 의 calib_classifier.joblib
  --segments_data_root   : <subject>/raw/<cali|baseN>.csv 루트 (캘브 모델 feature 계산용)
  --train_label_summary  : 학습 라벨을 만든 1112_cali_label.py 의 label_summary.json
                           -> 정답(good/bad) 기준값을 '학습 때 값 그대로' 고정해서 테스트 데이터에 적용

하는 일
  [1] 정답 라벨: 후보마다 무호흡 정확도에 학습 때 기준(metric, good/bad cut, 규칙)을 그대로 적용
  [2] 캘브 모델 판정: 후보 파일 앞 --calib_seconds 초로 feature 계산 -> p_good, good/bad
  [3] 캘브 모델 외부 정확도: 정답 vs 판정 (처음 보는 사람들에서의 성능)
  [4] 정책 비교 (subject마다 calibration을 하나 고르고 그때의 무호흡 정확도를 비교)
        (cali 파일이 없는 subject는 base1 을 cali 로 간주: --cali_fallback, 재측정 순서는 base1 -> base2 -> base3)
        cali_fixed  : 항상 cali                                   <- 기존 방식 (모델 없음)
        mean_all    : 후보 전체 정확도 평균                         <- 아무거나 썼을 때 기대값
        gate_keep   : cali부터 판정, bad면 base1 -> base2 -> base3 순으로 재측정, 처음 good 사용.
                      끝까지 good이 없으면 cali 유지                 <- 게이트 A
        gate_margin : cali가 bad일 때, good 판정이면서 p_good이 cali보다 --switch_margin 이상 높은
                      첫 후보로만 교체. 없으면 cali 유지              <- 게이트 B (확실할 때만 교체)
        gate_orig   : 처음 good, 없으면 p_good 최고 (지난 버전, 비교용)
        model_best  : p_good 최고 후보                              <- 모델의 순위 매기기 확인
        oracle      : 실제 정확도가 가장 좋은 후보 (지표마다 따로)  <- 얻을 수 있는 최대치
      -> gate - cali_fixed = 캘브 모델의 실제 효과, oracle - cali_fixed = 가능한 최대 효과

비교 지표
  sweep 원래 지표 : beat_bal_acc, beat_auc, chunk_bal_acc, sos_seg_acc, sos_false_onsets(낮을수록 좋음)
  공정 비교 지표  : 후보마다 calibration으로 쓴 구간이 평가에서 빠져 평가 구간이 조금씩 다르므로
                    <mode>_apnea_det    = apnea 구간 검출률 (apnea1~3, 모든 후보에서 같은 구간)
                    <mode>_base_fa_10m  = base 구간 오경보 / base 10분 (시간으로 정규화, 낮을수록 좋음)
  요약 : 정책별 평균, cali_fixed 대비 차이(사람 단위 bootstrap 95% CI), 개선/동일/악화 subject 수,
         gain_captured = (gate - cali) / (oracle - cali). 전체 / lay 자세(l) / stand 자세(s) 따로.

  [5] 판정 보류 (abstain): 보류 규칙마다 '보류된 세션이 정말 나쁜 세션인가'
        model_all_bad   : 후보 4개 전부 bad 판정이면 보류
        model_cali_bad  : cali가 bad 판정이면 보류 (재측정 없이 바로 쓰는 경우)
        posture_stand   : stand 자세면 보류 (비교용 단순 규칙)
      -> 커버리지(통과 비율), 통과/보류 세션의 cali 정확도, 같은 수를 무작위로 보류했을 때와 비교(p),
         같은 자세 안에서도 통과/보류가 갈리는지
  [6] 같은 subject 안에서 순위를 맞히는가: 후보 쌍마다 p_good 순서 = 실제 정확도 순서인 비율 (0.5 = 우연),
      p_good 1등 = 실제 1등 비율. 캘브 '선택'에 필요한 능력이라 이게 우연 수준이면 게이트로는 이득을 못 봄
  [7] bad 판정 데이터를 정확도에서 아예 빼면 (exclusion)
        cali_session   : cali 세션이 bad 판정이면 그 세션을 평가에서 제외 (운용 시나리오)
        all_candidates : 모든 후보(cali, base1..) 중 bad 판정을 제외 (표본 多, 같은 사람 안 비교 가능)
      판단 기준: (a) 남긴 평균 > 전체 평균  (b) 사람 bootstrap CI 하한 > 0
                 (c) 같은 수 무작위 제외보다 좋음 (p_random < alpha)
                 (d) 자세별 같은 수 무작위 제외보다 좋음 (p_posture_random < alpha, 자세 효과 제거)
                 (e) coverage >= --min_coverage
                 + all_candidates: 같은 사람 안에서 남긴 후보 > 뺀 후보 (within_subject_gain > 0)
      -> verdict 컬럼에 '효과 있음 / 개선 경향 / 자세 효과 / 효과 없음' 으로 정리

출력 (--outdir)
  candidates.csv          : subject x 후보 = 무호흡 지표 + 정답 라벨 + p_good + 판정
  classifier_external.csv : 캘브 모델 외부 정확도 (전체 / 후보 이름별)
  policy_choices.csv      : subject별 정책마다 고른 후보 (gate는 판정 경로까지)
  policy_values.csv       : subject x 정책 x 지표 값 (long)
  policy_summary.csv      : 지표 x 정책 요약 (subset = all / posture_l / posture_s)
  margin_sensitivity.csv  : gate_margin 의 margin 별 결과
  abstention.csv          : 판정 보류 규칙별 결과
  ranking_within_subject.csv : subject 안 순위 일치도
  exclusion.csv           : bad 판정 제외 시 정확도 변화 + 판단 기준 + verdict
  plots/paired_<metric>.png, plots/policy_delta.png, plots/abstention_<metric>.png, plots/classifier_scores.png,
  plots/exclusion_<metric>.png

실행 예시
  python 1126_eval_calib_benefit.py ^
      --sweep_dir 1126_test_sweep_TTA ^
      --model 1123_calib_classifier_chunk/calib_classifier.joblib ^
      --segments_data_root "C:\\...\\watch7_pyppgdb_algorithm" ^
      --train_label_summary 1123_cali_label_outputs_only_part1/chunk_only_abs/TTA/label_summary.json ^
      --train_labels_csv 1123_cali_label_outputs_only_part1/chunk_only_abs/TTA/calib_labels.csv ^
      --test_module test_code_v1.py --outdir 1126_eval_chunk_TTA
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
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_features as cf  # noqa: E402

POLICIES = ["cali_fixed", "gate_keep", "gate_margin", "gate_orig", "model_best", "mean_all", "oracle"]
POLICY_KO = {"cali_fixed": "cali 고정(기존)", "gate_keep": "게이트A(전부bad->cali)",
             "gate_margin": "게이트B(차이 기준)", "gate_orig": "게이트(지난 버전)",
             "model_best": "p_good 최고", "mean_all": "후보 평균", "oracle": "Oracle(최대치)"}
BASE_METRICS = ["beat_bal_acc", "beat_auc", "chunk_bal_acc", "sos_seg_acc", "sos_false_onsets"]
MODES = ["beat", "chunk", "sos"]
C_UP, C_DOWN, C_SAME = "#2a78d6", "#eb6834", "#898781"
C_POL = {"gate_keep": "#2a78d6", "gate_margin": "#1baf7a", "gate_orig": "#eb6834", "model_best": "#e87ba4",
         "mean_all": "#eda100", "oracle": "#898781"}
C_GOOD, C_BAD = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def lower_is_better(metric: str) -> bool:
    return metric.endswith("_fa_10m") or "false" in metric or "delay" in metric


def person_of(subject: str) -> str:
    p = str(subject).split("_")
    return f"{p[0]}_{p[1]}" if len(p) >= 2 else str(subject)


def initials_of(subject: str) -> str:
    p = str(subject).split("_")
    return p[1].lower() if len(p) >= 2 else str(subject).lower()


# ============================================================
# [0] 입력
# ============================================================

def load_sweep(sweep_dir: Path, order: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_csv(sweep_dir / "calib_sweep_all.csv", encoding="utf-8-sig")
    seg_p = sweep_dir / "calib_sweep_segments_all.csv"
    seg = pd.read_csv(seg_p, encoding="utf-8-sig") if seg_p.exists() and seg_p.stat().st_size > 5 else pd.DataFrame()
    s = s[s["calib_base"].isin(order)].copy()
    if "person_id" not in s.columns:
        s["person_id"] = s["subject"].map(person_of)
    return s, seg


def add_fair_metrics(s: pd.DataFrame, seg: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """segment 결과로 공정 비교 지표: apnea 검출률(같은 구간), base 오경보 / 10분."""
    added = []
    if not len(seg):
        return s, added
    seg = seg.copy()
    seg["evaluated"] = seg["evaluated"].astype(str).str.lower().isin(["true", "1"])
    seg = seg[seg["evaluated"]]
    seg["pred"] = pd.to_numeric(seg["pred_label"], errors="coerce").fillna(0).astype(int)
    seg["gt"] = pd.to_numeric(seg["gt_label"], errors="coerce").astype(int)
    seg["dur_min"] = (pd.to_numeric(seg["t_end_sec"]) - pd.to_numeric(seg["t_start_sec"])) / 60.0
    rows = []
    for (subj, cb, mode), g in seg.groupby(["subject", "calib_base", "mode"]):
        ap, bs = g[g["gt"] == 1], g[g["gt"] == 0]
        rec = {"subject": subj, "calib_base": cb}
        rec[f"{mode}_apnea_det"] = float((ap["pred"] == 1).mean()) if len(ap) else np.nan
        rec[f"{mode}_base_fa_10m"] = float((bs["pred"] == 1).sum() / bs["dur_min"].sum() * 10) \
            if len(bs) and bs["dur_min"].sum() > 0 else np.nan
        rows.append(rec)
    if not rows:
        return s, added
    f = pd.DataFrame(rows).groupby(["subject", "calib_base"], as_index=False).first()
    added = [c for c in f.columns if c not in ("subject", "calib_base")]
    return s.merge(f, on=["subject", "calib_base"], how="left"), added


# ============================================================
# [1] 정답 라벨 (학습 때 기준 그대로)
# ============================================================

def load_label_rule(args) -> Dict:
    rule = {"metric": args.metric, "good_cut": args.good_thr, "bad_cut": args.bad_thr,
            "lower_is_better": False, "label_rule": "absolute", "rel_good": 0.05, "rel_bad": 0.15,
            "bad_if_false_sos": False, "min_eval_base_segs": 1, "min_eval_apnea_segs": 1, "min_eval_beats": 30,
            "source": "command line"}
    if args.train_label_summary:
        p = Path(args.train_label_summary)
        sm = json.load(open(p, encoding="utf-8"))
        rule.update(metric=sm["metric"], good_cut=float(sm["abs_good_cut"]), bad_cut=float(sm["abs_bad_cut"]),
                    lower_is_better=bool(sm.get("lower_is_better", False)), label_rule=sm.get("label_rule", "absolute"),
                    rel_good=sm.get("rel_good", 0.05), rel_bad=sm.get("rel_bad", 0.15),
                    bad_if_false_sos=bool(sm.get("bad_if_false_sos", False)), source=str(p))
        cfg = p.parent.parent / "label_config.json"
        if cfg.exists():
            a = json.load(open(cfg, encoding="utf-8")).get("args", {})
            for k in ("min_eval_base_segs", "min_eval_apnea_segs", "min_eval_beats"):
                if k in a:
                    rule[k] = a[k]
    if args.metric:                       # 명령줄 지정이 있으면 우선
        rule["metric"] = args.metric
    if args.good_thr is not None:
        rule["good_cut"] = args.good_thr
    if args.bad_thr is not None:
        rule["bad_cut"] = args.bad_thr
    if rule["metric"] is None or rule["good_cut"] is None or rule["bad_cut"] is None:
        raise ValueError("정답 기준이 없습니다. --train_label_summary 또는 --metric/--good_thr/--bad_thr 를 주세요.")
    return rule


def truth_labels(s: pd.DataFrame, rule: Dict) -> pd.DataFrame:
    """1112_cali_label.py 와 같은 규칙. 기준값은 학습 때 값 고정 (테스트 데이터로 다시 계산하지 않음)."""
    s = s.copy()
    m = rule["metric"]
    v = pd.to_numeric(s[m], errors="coerce")
    reason = pd.Series("", index=s.index, dtype=object)
    reason[v.isna()] = "metric_nan"
    for col, thr, tag in (("n_eval_base_segs", rule["min_eval_base_segs"], "few_base_segs"),
                          ("n_eval_apnea_segs", rule["min_eval_apnea_segs"], "few_apnea_segs")):
        if thr and col in s.columns:
            reason[(reason == "") & (pd.to_numeric(s[col], errors="coerce").fillna(0) < thr)] = tag
    if m.startswith("beat_"):
        for col in ("beat_n_eval_base", "beat_n_eval"):
            if rule["min_eval_beats"] and col in s.columns:
                reason[(reason == "") & (pd.to_numeric(s[col], errors="coerce").fillna(0) < rule["min_eval_beats"])] = \
                    "few_eval_beats"
    elig = reason == ""
    sign = -1.0 if rule["lower_is_better"] else 1.0
    score = sign * v
    gcut, bcut = sign * rule["good_cut"], sign * rule["bad_cut"]

    abs_l = pd.Series("ambiguous", index=s.index, dtype=object)
    abs_l[score >= gcut] = "good"
    abs_l[score <= bcut] = "bad"
    best = score[elig].groupby(s.loc[elig, "subject"]).transform("max")
    n_cal = score[elig].groupby(s.loc[elig, "subject"]).transform("count")
    delta = best - score[elig]
    rel_l = pd.Series("ambiguous", index=s.index, dtype=object)
    rel_l[delta.index[delta <= rule["rel_good"]]] = "good"
    rel_l[delta.index[delta >= rule["rel_bad"]]] = "bad"
    rel_l[n_cal.index[n_cal < 2]] = "na"

    final = pd.Series("ambiguous", index=s.index, dtype=object)
    for i in s.index[elig]:
        a, r = abs_l[i], rel_l[i]
        rr = rule["label_rule"]
        if rr == "absolute":
            final[i] = a
        elif rr == "relative":
            final[i] = r if r != "na" else "ambiguous"
        elif rr == "consensus":
            final[i] = a if r == "na" else (a if a == r else "ambiguous")
        elif rr == "either_bad":
            final[i] = "bad" if "bad" in (a, r) else ("good" if a == "good" and r in ("good", "na") else "ambiguous")
    if rule["bad_if_false_sos"]:
        col = "sos_false_onsets_in_base" if "sos_false_onsets_in_base" in s.columns else \
            ("sos_seg_FP" if "sos_seg_FP" in s.columns else None)
        if col:
            final[elig & (pd.to_numeric(s[col], errors="coerce").fillna(0) > 0)] = "bad"
    final[~elig] = "excluded"
    s["truth"] = final
    s["truth_reason"] = reason.where(~elig, "")
    return s


# ============================================================
# [2] 캘브 모델 판정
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
        out_rng = [f for f, v in zip(feats, x) if np.isfinite(v) and not
                   (bundle["train_range"][f][0] <= v <= bundle["train_range"][f][1])]
        rec["judge_note"] = ("학습 범위 밖: " + ",".join(out_rng)) if out_rng else ""
        p = float(bundle["pipeline"].predict_proba(x.reshape(1, -1))[0, 1])
        rec["p_good"] = p
        rec["decision"] = "good" if p >= thr else "bad"
        out.append(rec)
    return pd.DataFrame(out)


# ============================================================
# [3] 캘브 모델 외부 정확도
# ============================================================

def classifier_external(c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    gcol = "orig_calib_base" if "orig_calib_base" in c.columns else "calib_base"   # base1(대체)는 base1 로 집계
    for name, g in [("ALL", c)] + [(k, v) for k, v in c.groupby(gcol)]:
        ok = g[g["truth"].isin(["good", "bad"]) & g["decision"].isin(["good", "bad"])]
        y = (ok["truth"] == "good").astype(int).to_numpy()
        pred = (ok["decision"] == "good").astype(int).to_numpy()
        tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
        tn, fp = int(((pred == 0) & (y == 0)).sum()), int(((pred == 1) & (y == 0)).sum())
        gr = tp / (tp + fn) if tp + fn else np.nan
        br = tn / (tn + fp) if tn + fp else np.nan
        auc = roc_auc_score(y, ok["p_good"]) if len(np.unique(y)) == 2 else np.nan
        rows.append({"group": name, "n_judged": len(ok), "n_truth_good": int(y.sum()), "n_truth_bad": int((y == 0).sum()),
                     "auc": auc, "bal_acc": np.nanmean([gr, br]) if np.isfinite([gr, br]).any() else np.nan,
                     "bad_recall": br, "good_recall": gr,
                     "good_precision": tp / (tp + fp) if tp + fp else np.nan,
                     "bad_precision": tn / (tn + fn) if tn + fn else np.nan,
                     "TP": tp, "FN": fn, "TN": tn, "FP": fp,
                     "n_ambiguous_or_excluded": int((~g["truth"].isin(["good", "bad"])).sum()),
                     "n_unjudgeable": int((g["decision"] == "판정불가").sum())})
    return pd.DataFrame(rows)


# ============================================================
# [4] 정책
# ============================================================

def posture_of(subject: str) -> str:
    last = str(subject).split("_")[-1].lower()
    return last if last in ("l", "s") else "?"


def apply_cali_fallback(c: pd.DataFrame, fallback: Optional[str]) -> Tuple[pd.DataFrame, List[str]]:
    """cali 후보가 없는 subject는 fallback(기본 base1) 후보를 'cali'로 간주한다.
    - 원래 이름은 orig_calib_base 에 남김 (cali_source 컬럼: 'cali' 또는 'base1(대체)')
    - 그 subject의 재측정 순서는 base1(=cali) -> base2 -> base3 가 됨
    - sweep 결과에서도 base1 행은 base1으로 calibration한 결과이므로 'cali 대신 base1' 운용과 같다
    """
    c = c.copy()
    c["orig_calib_base"] = c["calib_base"]
    c["cali_source"] = ""
    if not fallback:
        c.loc[c["calib_base"] == "cali", "cali_source"] = "cali"
        return c, []
    replaced = []
    for subj, g in c.groupby("subject"):
        names = set(g["calib_base"])
        if "cali" in names:
            c.loc[g.index[g["calib_base"] == "cali"], "cali_source"] = "cali"
        elif fallback in names:
            idx = g.index[g["calib_base"] == fallback]
            c.loc[idx, "calib_base"] = "cali"
            c.loc[idx, "cali_source"] = f"{fallback}(대체)"
            replaced.append(subj)
    return c, replaced


def choose(c_subj: pd.DataFrame, order: List[str], margin: float) -> Dict:
    """subject 하나의 후보들 -> 정책별 선택 (oracle은 지표마다 따로라 여기서는 제외)."""
    av = c_subj.set_index("calib_base")
    cands = [k for k in order if k in av.index]
    judged = av.loc[cands][av.loc[cands, "decision"].isin(["good", "bad"])]
    best = judged["p_good"].idxmax() if len(judged) else None
    has_cali = "cali" in av.index
    p_cali = float(av.at["cali", "p_good"]) if has_cali and pd.notna(av.at["cali", "p_good"]) else np.nan
    out = {"cali_fixed": "cali" if has_cali else None, "model_best": best,
           "p_cali": p_cali, "posture": posture_of(c_subj["subject"].iloc[0]),
           "cali_source": (av.at["cali", "cali_source"] if has_cali and "cali_source" in av.columns else "")}

    # 판정 경로: cali -> base1 -> base2 -> base3, 처음 good
    path, first_good = [], None
    for k in cands:
        d = av.at[k, "decision"]
        path.append(f"{k}({d}, p={av.at[k, 'p_good']:.2f})" if pd.notna(av.at[k, "p_good"]) else f"{k}({d})")
        if d == "good":
            first_good = k
            break
    out["gate_path"] = " -> ".join(path)
    out["all_bad"] = first_good is None
    out["cali_bad"] = has_cali and av.at["cali", "decision"] != "good"

    # gate_orig : 처음 good, 없으면 p_good 최고 (지난 버전)
    out["gate_orig"] = first_good if first_good is not None else best
    # gate_keep : 처음 good, 없으면 cali 유지
    out["gate_keep"] = first_good if first_good is not None else ("cali" if has_cali else best)
    # gate_margin : cali가 good이면 cali. 아니면 good 판정이면서 p_good이 cali보다 margin 이상 높은 첫 후보, 없으면 cali
    gm = "cali" if has_cali else best
    if has_cali and av.at["cali", "decision"] != "good":
        for k in cands[1:]:
            pk = av.at[k, "p_good"]
            if av.at[k, "decision"] == "good" and pd.notna(pk) and np.isfinite(p_cali) and pk - p_cali >= margin:
                gm = k
                break
    out["gate_margin"] = gm
    return out


def policy_values(c: pd.DataFrame, metrics: List[str], order: List[str], margin: float
                  ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    vals, choices = [], []
    for subj, g in c.groupby("subject"):
        ch = choose(g, order, margin)
        choices.append({"subject": subj, "person_id": person_of(subj), **ch})
        gi = g.set_index("calib_base")
        for m in metrics:
            col = pd.to_numeric(gi[m], errors="coerce")
            for pol in ("cali_fixed", "gate_keep", "gate_margin", "gate_orig", "model_best"):
                k = ch[pol]
                v = float(col[k]) if k is not None and k in col.index and pd.notna(col[k]) else np.nan
                vals.append({"subject": subj, "policy": pol, "metric": m, "value": v, "chosen": k})
            fin = col.dropna()
            vals.append({"subject": subj, "policy": "mean_all", "metric": m,
                         "value": float(fin.mean()) if len(fin) else np.nan, "chosen": "mean"})
            k = (fin.idxmin() if lower_is_better(m) else fin.idxmax()) if len(fin) else None
            vals.append({"subject": subj, "policy": "oracle", "metric": m,
                         "value": float(fin[k]) if k is not None else np.nan, "chosen": k})
    v = pd.DataFrame(vals)
    v["person_id"] = v["subject"].map(person_of)
    v["posture"] = v["subject"].map(posture_of)
    return v, pd.DataFrame(choices)


def boot_mean_ci(d: np.ndarray, person: np.ndarray, n_boot: int, seed: int) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    ps = np.unique(person)
    if len(ps) < 3:
        return np.nan, np.nan
    by = {p: d[person == p] for p in ps}
    means = [np.mean(np.concatenate([by[p] for p in rng.choice(ps, len(ps), replace=True)])) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(v: pd.DataFrame, args, subset: str = "all") -> pd.DataFrame:
    rows = []
    for m, g in v.groupby("metric", sort=False):
        w = g.pivot_table(index=["subject", "person_id"], columns="policy", values="value").reset_index()
        if "cali_fixed" not in w:
            continue
        w = w[w["cali_fixed"].notna()]
        lb = lower_is_better(m)
        do_all = None
        if "oracle" in w:
            ok = w["oracle"].notna()
            do_all = (w.loc[ok, "oracle"] - w.loc[ok, "cali_fixed"]).mean() if ok.any() else np.nan
        for pol in POLICIES:
            if pol not in w:
                continue
            ok = w[pol].notna()
            rec = {"subset": subset, "metric": m, "lower_is_better": lb, "policy": pol, "n_subjects": int(ok.sum()),
                   "mean": float(w.loc[ok, pol].mean()) if ok.any() else np.nan}
            if pol != "cali_fixed" and ok.any():
                d = (w.loc[ok, pol] - w.loc[ok, "cali_fixed"]).to_numpy(dtype=float)
                gain = -d if lb else d
                lo, hi = boot_mean_ci(d, w.loc[ok, "person_id"].to_numpy(), args.n_boot, args.seed)
                rec.update({"mean_diff_vs_cali": float(d.mean()), "ci_low": lo, "ci_high": hi,
                            "n_better": int((gain > 1e-9).sum()), "n_same": int((np.abs(gain) <= 1e-9).sum()),
                            "n_worse": int((gain < -1e-9).sum())})
                if pol.startswith("gate") and do_all is not None and abs(do_all) > 1e-9:
                    rec["gain_captured"] = float(d.mean() / do_all)
            rows.append(rec)
    return pd.DataFrame(rows)


def margin_sensitivity(c: pd.DataFrame, metric: str, order: List[str], margins: List[float], args) -> pd.DataFrame:
    rows = []
    for mg in margins:
        v, ch = policy_values(c, [metric], order, mg)
        sm = summarize(v, args).set_index("policy")
        if "gate_margin" not in sm.index:
            continue
        r = sm.loc["gate_margin"]
        rows.append({"margin": mg, "n_switched": int((ch["gate_margin"] != ch["cali_fixed"]).sum()),
                     "mean_diff_vs_cali": r.get("mean_diff_vs_cali"), "ci_low": r.get("ci_low"),
                     "ci_high": r.get("ci_high"), "n_better": r.get("n_better"), "n_worse": r.get("n_worse")})
    return pd.DataFrame(rows)


# ============================================================
# [5] 판정 보류 (abstain): 보류된 세션이 정말 나쁜 세션인가
# ============================================================

def abstention(c: pd.DataFrame, ch: pd.DataFrame, metrics: List[str], args) -> pd.DataFrame:
    """규칙마다 보류할 subject를 정하고, cali로 돌린 정확도를 통과 / 보류 그룹으로 나눠 비교.
    random: 같은 개수를 무작위로 보류했을 때의 통과 그룹 평균 분포 (우연 수준)."""
    cali = c[c["calib_base"] == "cali"].set_index("subject")
    ch = ch.set_index("subject")
    subj = [s_ for s_ in ch.index if s_ in cali.index]
    rules = {
        "model_all_bad": ch.loc[subj, "all_bad"].astype(bool),
        "model_cali_bad": ch.loc[subj, "cali_bad"].astype(bool),
        "posture_stand": pd.Series([posture_of(s_) == "s" for s_ in subj], index=subj),
    }
    rng = np.random.default_rng(args.seed)
    rows = []
    for m in metrics:
        val = pd.to_numeric(cali.loc[subj, m], errors="coerce")
        okv = val.notna()
        lb = lower_is_better(m)
        for name, rej in rules.items():
            rej = rej[okv]
            v_ = val[okv]
            acc, rj = v_[~rej], v_[rej]
            rec = {"metric": m, "lower_is_better": lb, "rule": name, "n_total": int(len(v_)),
                   "n_rejected": int(rej.sum()), "coverage": float((~rej).mean()) if len(v_) else np.nan,
                   "mean_all": float(v_.mean()), "mean_accepted": float(acc.mean()) if len(acc) else np.nan,
                   "mean_rejected": float(rj.mean()) if len(rj) else np.nan,
                   "n_rejected_stand": int(sum(posture_of(s_) == "s" for s_ in rej.index[rej]))}
            rec["accepted_minus_rejected"] = rec["mean_accepted"] - rec["mean_rejected"]
            k = int(rej.sum())
            if 0 < k < len(v_):
                arr = v_.to_numpy(dtype=float)
                sims = np.array([np.delete(arr, rng.choice(len(arr), k, replace=False)).mean()
                                 for _ in range(args.n_boot)])
                rec["random_accepted_mean"] = float(sims.mean())
                rec["random_lo"], rec["random_hi"] = float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))
                better = (sims <= rec["mean_accepted"]) if lb else (sims >= rec["mean_accepted"])
                rec["p_vs_random"] = float((1 + better.sum()) / (1 + len(sims)))
            # 같은 자세 안에서도 갈리는지 (자세 효과를 뺀 확인)
            for p in ("l", "s"):
                idx = [s_ for s_ in v_.index if posture_of(s_) == p]
                a_, r_ = v_[idx][~rej[idx]], v_[idx][rej[idx]]
                rec[f"{p}_n_acc"], rec[f"{p}_n_rej"] = int(len(a_)), int(len(r_))
                rec[f"{p}_acc_minus_rej"] = float(a_.mean() - r_.mean()) if len(a_) and len(r_) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


# ============================================================
# [7] bad 판정 데이터를 정확도에서 아예 빼면 어떻게 되는가
# ============================================================
#
# 단위 2가지
#   cali_session   : 실제 운용 상황. subject마다 cali로 돌린 세션 1개, 캘브 모델이 cali를 bad로 판정하면
#                    그 세션을 정확도 계산에서 뺀다 (= 재측정 없이 '이 세션은 판단 안 함').
#   all_candidates : subject x 후보(cali, base1, ...) 전부. bad 판정 후보를 뺀다. 표본이 많아 검정력이 높고,
#                    같은 사람 안에서 '나쁜 calibration'을 골라내는지(within_subject)도 볼 수 있다.
#
# 판단 기준 (verdict)
#   (a) gain      : 남긴 데이터 평균 - 전체 평균 > 0               (빼고 나서 실제로 좋아졌는가)
#   (b) CI        : 사람 단위 bootstrap 95% CI 하한 > 0            (몇 명 때문에 생긴 우연이 아닌가)
#   (c) p_random  : 같은 개수를 무작위로 뺐을 때보다 좋은가 < alpha (아무거나 빼도 이만큼 오르는 건 아닌가)
#   (d) p_posture : 자세별로 같은 개수를 무작위로 뺐을 때보다 좋은가 < alpha
#                   (stand 자세만 골라 빼서 오른 것 = 자세 규칙으로 충분, 캘브 모델 불필요)
#   (e) coverage  : 남긴 비율 >= --min_coverage                    (너무 많이 버리면 실사용 불가)
#   + all_candidates 는 within_subject_gain (같은 사람 안에서 남긴 후보 - 뺀 후보) 도 확인
#     -> 이게 0 이하면 모델은 '나쁜 calibration'이 아니라 '원래 어려운 사람'을 거른 것
#   + pooled_*      : 평균의 평균이 아니라 남긴 세션의 TP/TN/FP/FN을 합쳐 다시 계산한 지표 (참고)
#   + truth_bad_in_excluded / truth_bad_in_kept : 뺀 쪽에 정답 bad가 몰렸는가

POOL_PREFIX = {"beat_bal_acc": "beat_", "chunk_bal_acc": "chunk_", "sos_seg_acc": "sos_seg_"}


def _pooled_metric(df: pd.DataFrame, metric: str) -> float:
    """세션들의 TP/TN/FP/FN 을 합쳐 다시 계산 (beat/chunk -> balanced acc, sos_seg -> acc)."""
    pre = POOL_PREFIX.get(metric)
    if pre is None or not len(df):
        return np.nan
    cols = [pre + k for k in ("TP", "TN", "FP", "FN")]
    if not all(col in df.columns for col in cols):
        return np.nan
    tp, tn, fp, fn = (float(pd.to_numeric(df[col], errors="coerce").fillna(0).sum()) for col in cols)
    if metric == "sos_seg_acc":
        n = tp + tn + fp + fn
        return (tp + tn) / n if n else np.nan
    parts = [x for x in ((tp / (tp + fn)) if tp + fn else np.nan, (tn / (tn + fp)) if tn + fp else np.nan)
             if np.isfinite(x)]
    return float(np.mean(parts)) if parts else np.nan


def _exclusion_stats(d: pd.DataFrame, m: str, excl: np.ndarray, unit: str, args, rng) -> Optional[Dict]:
    v_all = pd.to_numeric(d[m], errors="coerce")
    ok = v_all.notna().to_numpy()
    d, v, excl = d[ok].reset_index(drop=True), v_all[ok].to_numpy(dtype=float), excl[ok]
    n, k = len(v), int(excl.sum())
    if n == 0:
        return None
    lb = lower_is_better(m)
    sg = -1.0 if lb else 1.0
    kept = ~excl
    mean_all = float(v.mean())
    mean_kept = float(v[kept].mean()) if kept.any() else np.nan
    mean_excl = float(v[excl].mean()) if excl.any() else np.nan
    rec = {"unit": unit, "metric": m, "lower_is_better": lb, "n_total": n, "n_excluded": k,
           "coverage": float(kept.mean()), "n_persons": int(d["person_id"].nunique()),
           "n_excluded_stand": int(((d["posture"] == "s").to_numpy() & excl).sum()),
           "mean_all": mean_all, "mean_kept": mean_kept, "mean_excluded": mean_excl,
           "gain": sg * (mean_kept - mean_all) if kept.any() else np.nan}

    # pooled (TP/TN/FP/FN 합산)
    pa, pk = _pooled_metric(d, m), _pooled_metric(d[kept], m)
    rec.update({"pooled_all": pa, "pooled_kept": pk, "pooled_gain": pk - pa if np.isfinite([pa, pk]).all() else np.nan})

    # 정답 라벨 분포
    tl = d["truth"].to_numpy() if "truth" in d else np.array([""] * n)
    lab = np.isin(tl, ["good", "bad"])
    rec["truth_bad_in_excluded"] = float((tl[excl & lab] == "bad").mean()) if (excl & lab).any() else np.nan
    rec["truth_bad_in_kept"] = float((tl[kept & lab] == "bad").mean()) if (kept & lab).any() else np.nan

    if 0 < k < n:
        # (c) 같은 개수 무작위 제외
        sims = np.array([np.delete(v, rng.choice(n, k, replace=False)).mean() for _ in range(args.n_boot)])
        rec["random_kept_mean"] = float(sims.mean())
        rec["random_lo"], rec["random_hi"] = float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))
        rec["p_random"] = float((1 + (sg * sims >= sg * mean_kept).sum()) / (1 + len(sims)))

        # (d) 자세별로 같은 개수 무작위 제외 (자세 효과 제거)
        post = d["posture"].to_numpy()
        strata = [(np.flatnonzero(post == p), int((excl & (post == p)).sum())) for p in np.unique(post)]
        sims_s = []
        for _ in range(args.n_boot):
            keep = np.ones(n, dtype=bool)
            for idx, kp in strata:
                if kp:
                    keep[rng.choice(idx, kp, replace=False)] = False
            sims_s.append(v[keep].mean())
        sims_s = np.array(sims_s)
        rec["posture_random_kept_mean"] = float(sims_s.mean())
        rec["posture_random_lo"], rec["posture_random_hi"] = (float(np.percentile(sims_s, 2.5)),
                                                              float(np.percentile(sims_s, 97.5)))
        rec["p_posture_random"] = float((1 + (sg * sims_s >= sg * mean_kept).sum()) / (1 + len(sims_s)))

        # (b) 사람 단위 bootstrap CI of gain
        persons = d["person_id"].to_numpy()
        ps = np.unique(persons)
        if len(ps) >= 3:
            by = {p: np.flatnonzero(persons == p) for p in ps}
            gains = []
            for _ in range(args.n_boot):
                idx = np.concatenate([by[p] for p in rng.choice(ps, len(ps), replace=True)])
                kb = kept[idx]
                if kb.any():
                    gains.append(sg * (v[idx][kb].mean() - v[idx].mean()))
            if gains:
                rec["gain_ci_low"], rec["gain_ci_high"] = float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))

    # 같은 사람(subject) 안에서: 남긴 후보 - 뺀 후보 (all_candidates 에서만 의미)
    if unit == "all_candidates":
        diffs, dpers = [], []
        for subj, idx in d.groupby("subject").indices.items():
            ke, ex = kept[idx], excl[idx]
            if ke.any() and ex.any():
                diffs.append(sg * (v[idx][ke].mean() - v[idx][ex].mean()))
                dpers.append(person_of(subj))
        rec["within_subject_n"] = len(diffs)
        rec["within_subject_gain"] = float(np.mean(diffs)) if diffs else np.nan
        if len(set(dpers)) >= 3:
            arr, pa_ = np.array(diffs), np.array(dpers)
            ups = np.unique(pa_)
            bs = [np.mean(np.concatenate([arr[pa_ == p] for p in rng.choice(ups, len(ups), replace=True)]))
                  for _ in range(args.n_boot)]
            rec["within_ci_low"], rec["within_ci_high"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    rec["verdict"] = _exclusion_verdict(rec, args)
    return rec


def _exclusion_verdict(r: Dict, args) -> str:
    if r["n_excluded"] == 0:
        return "제외된 데이터 없음 (판단 불가)"
    if r["n_excluded"] == r["n_total"]:
        return "전부 제외됨 (판단 불가)"
    gain = r.get("gain", np.nan)
    if not np.isfinite(gain) or gain <= 0:
        return "효과 없음 (빼도 정확도가 오르지 않음)"
    ci_ok = pd.notna(r.get("gain_ci_low")) and r["gain_ci_low"] > 0
    rnd_ok = pd.notna(r.get("p_random")) and r["p_random"] < args.alpha
    pst_ok = pd.notna(r.get("p_posture_random")) and r["p_posture_random"] < args.alpha
    cov_ok = r["coverage"] >= args.min_coverage
    if not rnd_ok:
        v = "개선 경향만 (무작위로 빼도 비슷한 수준)"
    elif not pst_ok:
        v = "자세 효과 (자세별 무작위 제외와 차이 없음 -> 자세 규칙으로 충분)"
    elif not ci_ok:
        v = "개선 경향 (사람 단위 CI가 0을 포함" + (", 사람 3명 미만" if pd.isna(r.get("gain_ci_low")) else "") + ")"
    else:
        v = "효과 있음"
    if not cov_ok:
        v += f" / 커버리지 부족 ({r['coverage']:.0%} < {args.min_coverage:.0%})"
    if r["unit"] == "all_candidates" and pd.notna(r.get("within_subject_gain")) and r["within_subject_gain"] <= 0:
        v += " / 같은 사람 안에서는 이득 없음 (나쁜 calibration이 아니라 어려운 사람을 거른 것)"
    return v


def exclusion_analysis(c: pd.DataFrame, metrics: List[str], args) -> pd.DataFrame:
    rng = np.random.default_rng(args.seed)
    drop_dec = ["bad"] + (["판정불가"] if args.unjudgeable == "exclude" else [])
    units = {"cali_session": c[c["calib_base"] == "cali"], "all_candidates": c}
    rows = []
    for unit, d in units.items():
        if not len(d):
            continue
        d = d.reset_index(drop=True)
        excl = d["decision"].isin(drop_dec).to_numpy()
        for m in metrics:
            rec = _exclusion_stats(d, m, excl, unit, args, rng)
            if rec is not None:
                rows.append(rec)
    return pd.DataFrame(rows)


def plot_exclusion(ex: pd.DataFrame, metric: str, out_png: str):
    a = ex[ex["metric"] == metric]
    if not len(a):
        return
    lb = lower_is_better(metric)
    fig, ax = plt.subplots(figsize=(7.6, 1.3 * len(a) + 1.8))
    fig.patch.set_facecolor(SURF)
    for i, (_, r) in enumerate(a.iterrows()):
        if pd.notna(r.get("random_lo")):
            ax.plot([r["random_lo"], r["random_hi"]], [i - 0.12] * 2, color=GRID, linewidth=7,
                    solid_capstyle="round", zorder=1)
        if pd.notna(r.get("posture_random_lo")):
            ax.plot([r["posture_random_lo"], r["posture_random_hi"]], [i + 0.12] * 2, color="#c3c2b7",
                    linewidth=7, solid_capstyle="round", zorder=1)
        ax.plot([r["mean_all"]] * 2, [i - 0.32, i + 0.32], color=INK2, linewidth=1.2, zorder=2)
        if pd.notna(r["mean_excluded"]):
            ax.plot(r["mean_excluded"], i, "o", color=C_BAD, markersize=8, zorder=3)
        if pd.notna(r["mean_kept"]):
            ax.plot(r["mean_kept"], i, "o", color=C_GOOD, markersize=8, zorder=3)
        ax.text(1.02, i, f"coverage {r['coverage']:.0%} (excluded {int(r['n_excluded'])}/{int(r['n_total'])})\n"
                         f"p_random {r.get('p_random', np.nan):.3f}, p_posture {r.get('p_posture_random', np.nan):.3f}",
                transform=ax.get_yaxis_transform(), fontsize=7, color=INK2, va="center")
    ax.set_yticks(range(len(a)))
    ax.set_yticklabels(a["unit"], fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel(metric + (" (lower is better)" if lb else ""), fontsize=8.5, color=INK2)
    ax.set_title("Exclude 'bad'-judged data: kept (blue) vs excluded (orange), black tick = all\n"
                 "light bar = kept mean if same number removed at random, dark bar = random within posture (95%)",
                 fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    _style(ax)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


# ============================================================
# [6] 같은 subject 안에서 순위를 맞히는가
# ============================================================

def ranking_within(c: pd.DataFrame, metrics: List[str], args) -> pd.DataFrame:
    """subject 안의 후보 쌍마다 p_good 순서와 실제 정확도 순서가 같은지 (동점 쌍 제외). 0.5 = 우연.
    top1_hit = p_good 최고 후보가 실제 최고 후보인 비율 (우연 = 1/후보 수)."""
    rows = []
    ok = c[c["p_good"].notna()]
    for m in metrics:
        lb = lower_is_better(m)
        per = []
        for subj, g in ok.groupby("subject"):
            g = g[pd.to_numeric(g[m], errors="coerce").notna()]
            if len(g) < 2:
                continue
            p = g["p_good"].to_numpy(dtype=float)
            y = pd.to_numeric(g[m]).to_numpy(dtype=float) * (-1 if lb else 1)
            conc = disc = 0
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    if y[i] == y[j] or p[i] == p[j]:
                        continue
                    if (p[i] - p[j]) * (y[i] - y[j]) > 0:
                        conc += 1
                    else:
                        disc += 1
            top_hit = float(y[np.argmax(p)] == y.max())
            per.append({"subject": subj, "person_id": person_of(subj), "posture": posture_of(subj),
                        "conc": conc, "disc": disc, "top1_hit": top_hit, "n_cand": len(g)})
        if not per:
            continue
        pdf = pd.DataFrame(per)
        for subset, sub in [("all", pdf), ("l", pdf[pdf["posture"] == "l"]), ("s", pdf[pdf["posture"] == "s"])]:
            if not len(sub):
                continue
            npair = sub["conc"].sum() + sub["disc"].sum()
            rec = {"metric": m, "subset": subset, "n_subjects": len(sub), "n_pairs": int(npair),
                   "pair_concordance": float(sub["conc"].sum() / npair) if npair else np.nan,
                   "top1_hit": float(sub["top1_hit"].mean()), "top1_chance": float((1 / sub["n_cand"]).mean())}
            # 사람 단위 bootstrap CI (쌍 일치율)
            rng = np.random.default_rng(args.seed)
            ps = sub["person_id"].unique()
            if len(ps) >= 3 and npair:
                by = {q: sub[sub["person_id"] == q] for q in ps}
                sims = []
                for _ in range(args.n_boot):
                    b = pd.concat([by[q] for q in rng.choice(ps, len(ps), replace=True)])
                    n_ = b["conc"].sum() + b["disc"].sum()
                    if n_:
                        sims.append(b["conc"].sum() / n_)
                rec["ci_low"], rec["ci_high"] = float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))
            rows.append(rec)
    return pd.DataFrame(rows)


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


def plot_paired(v: pd.DataFrame, metric: str, gate: str, out_png: str):
    pols = ["cali_fixed", gate, "oracle"]
    w = v[v["metric"] == metric].pivot_table(index="subject", columns="policy", values="value")
    if not set(pols).issubset(w.columns):
        return
    w = w.dropna(subset=pols)
    if not len(w):
        return
    lb = lower_is_better(metric)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    fig.patch.set_facecolor(SURF)
    n_up = n_dn = 0
    for subj, r in w.iterrows():
        gain = (r["cali_fixed"] - r[gate]) if lb else (r[gate] - r["cali_fixed"])
        c = C_UP if gain > 1e-9 else (C_DOWN if gain < -1e-9 else C_SAME)
        n_up += gain > 1e-9
        n_dn += gain < -1e-9
        ax.plot([0, 1], [r["cali_fixed"], r[gate]], color=c, linewidth=1.8 if c != C_SAME else 1.0,
                alpha=0.9 if c != C_SAME else 0.5, marker="o", markersize=5)
        ax.plot([1, 2], [r[gate], r["oracle"]], color=GRID, linewidth=1.0, linestyle="--", marker="o",
                markersize=4, markerfacecolor=SURF, markeredgecolor=MUTED)
        if gain < -1e-9:
            ax.text(-0.06, r["cali_fixed"], str(subj), fontsize=6.5, color=C_DOWN, va="center", ha="right")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["cali fixed\n(current)", gate, "oracle\n(best possible)"], fontsize=8.5, color=INK2)
    ax.set_xlim(-0.75, 2.3)
    ax.set_ylabel(metric + ("  (lower is better)" if lb else ""), fontsize=8.5, color=INK2)
    ax.set_title(f"{metric}: improved {n_up} (blue) / worse {n_dn} (orange) / same {len(w) - n_up - n_dn} (gray)",
                 fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    _style(ax)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


def plot_policy_delta(summ: pd.DataFrame, metrics: List[str], out_png: str):
    pols = [p for p in POLICIES if p != "cali_fixed"]
    ms = [m for m in metrics if m in set(summ["metric"])]
    if not ms:
        return
    ncol = min(3, len(ms))
    nrow = int(np.ceil(len(ms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 2.9 * nrow + 0.6), squeeze=False)
    fig.patch.set_facecolor(SURF)
    for ax, m in zip(axes.ravel(), ms):
        s = summ[(summ["metric"] == m) & summ["policy"].isin(pols)].set_index("policy").reindex(pols)
        for i, pol in enumerate(pols):
            r = s.loc[pol]
            if pd.isna(r.get("mean_diff_vs_cali")):
                continue
            if pd.notna(r.get("ci_low")):
                ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=C_POL[pol], linewidth=2, solid_capstyle="round")
            ax.plot(r["mean_diff_vs_cali"], i, "o", color=C_POL[pol], markersize=7)
            ax.text(1.02, i, f"+{int(r['n_better'])} / ={int(r['n_same'])} / -{int(r['n_worse'])}",
                    transform=ax.get_yaxis_transform(), fontsize=7, color=INK2, va="center")
        ax.axvline(0, color="#c3c2b7", linewidth=1)
        ax.set_yticks(range(len(pols)))
        ax.set_yticklabels(pols, fontsize=8, color=INK)
        ax.invert_yaxis()
        ax.set_title(f"{m}" + (" (lower is better)" if lower_is_better(m) else ""), fontsize=8.5, color=INK)
        ax.set_xlabel("difference vs cali fixed (mean, person-bootstrap 95% CI)", fontsize=7, color=INK2)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        _style(ax)
    for ax in axes.ravel()[len(ms):]:
        ax.axis("off")
    fig.suptitle("Policies vs current (cali fixed).  right: subjects better / same / worse", fontsize=10, color=INK)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


def plot_abstention(ab: pd.DataFrame, metric: str, out_png: str):
    a = ab[ab["metric"] == metric]
    if not len(a):
        return
    lb = lower_is_better(metric)
    fig, ax = plt.subplots(figsize=(7.2, 0.9 * len(a) + 1.6))
    fig.patch.set_facecolor(SURF)
    for i, (_, r) in enumerate(a.iterrows()):
        if pd.notna(r.get("random_lo")):
            ax.plot([r["random_lo"], r["random_hi"]], [i, i], color=GRID, linewidth=7, solid_capstyle="round", zorder=1)
        if pd.notna(r["mean_rejected"]):
            ax.plot(r["mean_rejected"], i, "o", color=C_BAD, markersize=8, zorder=3)
        ax.plot(r["mean_accepted"], i, "o", color=C_GOOD, markersize=8, zorder=3)
        ax.plot([r["mean_all"]] * 2, [i - 0.3, i + 0.3], color=INK2, linewidth=1.2, zorder=2)
        ax.text(1.02, i, f"coverage {r['coverage']:.0%}\nrejected {int(r['n_rejected'])} "
                         f"(stand {int(r['n_rejected_stand'])})",
                transform=ax.get_yaxis_transform(), fontsize=7, color=INK2, va="center")
    ax.set_yticks(range(len(a)))
    ax.set_yticklabels(a["rule"], fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel(f"{metric} with cali" + (" (lower is better)" if lb else ""), fontsize=8.5, color=INK2)
    ax.set_title("Abstain rules: accepted (blue) vs rejected (orange) sessions\n"
                 "black tick = all sessions, gray bar = accepted mean if same number rejected at random (95%)",
                 fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    _style(ax)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


def plot_classifier(c: pd.DataFrame, thr: float, out_png: str):
    ok = c[c["truth"].isin(["good", "bad"]) & c["p_good"].notna()].copy()
    if not len(ok):
        return
    ok["posture"] = ok["subject"].map(posture_of)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    fig.patch.set_facecolor(SURF)
    rng = np.random.default_rng(0)
    groups = [("good", "l"), ("bad", "l"), ("good", "s"), ("bad", "s")]
    for i, (lab, pst) in enumerate(groups):
        col = C_GOOD if lab == "good" else C_BAD
        p = ok.loc[(ok["truth"] == lab) & (ok["posture"] == pst), "p_good"].to_numpy()
        if len(p):
            ax.boxplot([p], positions=[i], widths=0.45, showfliers=False, patch_artist=True,
                       boxprops={"facecolor": col + "33", "edgecolor": col}, medianprops={"color": INK})
            ax.scatter(i + rng.uniform(-0.13, 0.13, len(p)), p, s=14, color=col, alpha=0.85, edgecolor=SURF,
                       linewidth=0.4, zorder=3)
    ax.axhline(thr, color=INK, linestyle="--", linewidth=1)
    ax.text(3.5, thr, f" thr {thr:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{lab}\n{'lay' if p == 'l' else 'stand'} (n="
                        f"{int(((ok['truth'] == lab) & (ok['posture'] == p)).sum())})" for lab, p in groups],
                       fontsize=8, color=INK2)
    ax.set_xlim(-0.6, 4.1)
    ax.set_ylabel("p_good (calibration model)", fontsize=8.5, color=INK2)
    ax.set_title("Calibration model on new test data, by true label and posture", fontsize=9.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    _style(ax)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140, facecolor=SURF)
    plt.close(fig)


# ============================================================
# main
# ============================================================

def _fmt_ci(r) -> str:
    return f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]" if pd.notna(r.get("ci_low")) else "[CI 불가]"


def main():
    ap = argparse.ArgumentParser(description="캘브 모델 효과 테스트: cali 고정 vs 캘브 모델 게이트 / 판정 보류")
    ap.add_argument("--sweep_dir", required=True, help="1126_test_sweep.py 결과 폴더")
    ap.add_argument("--model", required=True, help="calib_classifier.joblib")
    ap.add_argument("--segments_data_root", required=True)
    ap.add_argument("--test_module", default=None, help="기본: 모델 학습 때 쓴 모듈")
    ap.add_argument("--train_label_summary", default=None, help="학습 라벨의 label_summary.json (정답 기준 고정)")
    ap.add_argument("--metric", default=None, help="정답 기준 지표 직접 지정 (summary 대신)")
    ap.add_argument("--good_thr", type=float, default=None)
    ap.add_argument("--bad_thr", type=float, default=None)
    ap.add_argument("--train_labels_csv", default=None, help="학습에 쓴 calib_labels.csv (같은 사람 겹침 확인용)")
    ap.add_argument("--calib_order", nargs="+", default=["cali", "base1", "base2", "base3"], help="재측정 순서")
    ap.add_argument("--cali_fallback", default="base1",
                    help="cali 파일이 없는 subject에서 cali 대신 쓸 후보 (기본 base1). 'none'이면 대체하지 않음(그 subject는 비교 제외)")
    ap.add_argument("--threshold", type=float, default=None, help="캘브 모델 threshold (기본: 학습 때 값)")
    ap.add_argument("--switch_margin", type=float, default=0.05,
                    help="gate_margin: 교체 후보의 p_good이 cali보다 이 값 이상 높을 때만 교체")
    ap.add_argument("--margin_grid", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.08, 0.1, 0.15],
                    help="gate_margin 민감도 표에 쓸 margin 값들")
    ap.add_argument("--main_gate", default="gate_margin", choices=["gate_keep", "gate_margin", "gate_orig"],
                    help="그림에서 cali 고정과 짝지어 보여줄 게이트")
    ap.add_argument("--calib_seconds", type=float, default=90.0, help="캘브 모델 판정에 쓸 파일 앞 길이 (학습 = 90초)")
    ap.add_argument("--primary_metric", default=None, help="그림/요약 대표 지표 (기본: 정답 기준 지표)")
    ap.add_argument("--min_coverage", type=float, default=0.6,
                    help="[7] bad 제외 후 남은 비율이 이 값 미만이면 '커버리지 부족' 표시")
    ap.add_argument("--alpha", type=float, default=0.05, help="[7] 무작위 제외 비교 유의수준")
    ap.add_argument("--unjudgeable", default="keep", choices=["keep", "exclude"],
                    help="[7] 캘브 모델이 판정 못한 후보(판정불가)를 남길지(keep) 같이 뺄지(exclude)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="1126_eval_calib_benefit_outputs")
    args = ap.parse_args()

    out = Path(args.outdir)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    # ---- 입력 ----
    s, seg = load_sweep(Path(args.sweep_dir), args.calib_order)
    if not len(s):
        raise SystemExit(f"{args.sweep_dir} 에 {args.calib_order} 후보 결과가 없습니다.")
    s, fair = add_fair_metrics(s, seg)
    bundle = joblib.load(args.model)
    thr = args.threshold if args.threshold is not None else float(bundle["threshold"])
    mod = cf.load_module(args.test_module or bundle["test_module"])
    rule = load_label_rule(args)
    primary = args.primary_metric or rule["metric"]
    metrics = [m for m in BASE_METRICS + fair if m in s.columns]
    if primary in metrics:
        metrics = [primary] + [m for m in metrics if m != primary]

    print(f"[DATA] 테스트 subject {s['subject'].nunique()}개 (사람 {s['person_id'].nunique()}명), "
          f"후보 행 {len(s)}개: {s['calib_base'].value_counts().reindex(args.calib_order).fillna(0).astype(int).to_dict()}")
    print(f"[MODEL] {args.model}  threshold {thr:.2f}, feature {bundle['features']}")
    cmp = "<=" if rule["lower_is_better"] else ">="
    print(f"[TRUTH] 정답 기준 ({rule['source']}): {rule['metric']} {cmp} {rule['good_cut']:.3f} good / "
          f"{'>=' if rule['lower_is_better'] else '<='} {rule['bad_cut']:.3f} bad, 규칙 {rule['label_rule']}"
          + (", base SOS 오경보 -> bad" if rule["bad_if_false_sos"] else ""))
    if args.train_labels_csv:
        tr = pd.read_csv(args.train_labels_csv, encoding="utf-8-sig")
        both = sorted(set(tr["subject"].map(initials_of)) & set(s["subject"].map(initials_of)))
        print(f"[WARN] 학습 데이터와 이니셜이 같은 테스트 subject: {both} -> 같은 사람이면 완전한 외부 검증이 아님"
              if both else "[CHECK] 학습 데이터와 겹치는 이니셜 없음")

    # ---- [1] 정답 / [2] 판정 ----
    s = truth_labels(s, rule)
    raw_dirs = cf.find_segment_raw_dirs(args.segments_data_root)
    j = judge_candidates(s, bundle, mod, raw_dirs, args, thr)
    c = s.merge(j, on=["subject", "calib_base"], how="left")
    c["decision"] = c["decision"].fillna("판정불가")
    c["posture"] = c["subject"].map(posture_of)
    # cali 가 없는 subject -> base1 을 cali 로 사용 (판정/정답은 base1 파일 기준으로 이미 계산됨)
    c, replaced = apply_cali_fallback(c, None if args.cali_fallback == "none" else args.cali_fallback)
    n_subj = c["subject"].nunique()
    n_real = int((c["cali_source"] == "cali").sum())
    print(f"[CALI] subject {n_subj}개 중 cali 파일 있음 {n_real}개, "
          f"{args.cali_fallback}를 cali로 대체 {len(replaced)}개"
          + (f", cali 없음(비교 제외) {n_subj - n_real - len(replaced)}개" if n_subj - n_real - len(replaced) else ""))
    for s_ in replaced:
        print(f"         {s_}: cali 없음 -> {args.cali_fallback} 를 cali 로 사용")
    c["_o"] = c["calib_base"].map({k: i for i, k in enumerate(args.calib_order)})
    c = c.sort_values(["subject", "_o"]).drop(columns="_o").reset_index(drop=True)
    long_cali = c[(c["cali_source"] == "cali") & (pd.to_numeric(c.get("file_sec"), errors="coerce") > args.calib_seconds + 5)]
    if len(long_cali):
        print(f"[WARN] cali 파일이 {args.calib_seconds:.0f}초보다 긴 subject {len(long_cali)}개: 캘브 모델은 앞 "
              f"{args.calib_seconds:.0f}초로 판정, sweep은 파일 전체로 calibration. "
              f"일치시키려면 sweep을 --calib_max_seconds {args.calib_seconds:.0f} 로 다시 돌릴 것")
    if "module_match" in c and (c["module_match"] == False).any():  # noqa: E712
        print("[WARN] feature 계산 모듈의 beat 추출이 학습 때와 다른 파일이 있습니다 (module_match=False). --test_module 확인")
    keep = ["subject", "person_id", "posture", "calib_base", "orig_calib_base", "cali_source", "truth", "p_good", "decision", "judge_note", "file_sec",
            "n_beats"] + metrics + [f for f in bundle["features"] if f in c.columns]
    c[[k for k in keep if k in c.columns]].to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")

    # ---- [3] 외부 정확도 ----
    ext = classifier_external(c)
    ext_p = pd.concat([classifier_external(c[c["posture"] == p]).head(1).assign(group=f"posture_{p}")
                       for p in ("l", "s") if (c["posture"] == p).any()], ignore_index=True)
    ext = pd.concat([ext, ext_p], ignore_index=True)
    ext.to_csv(out / "classifier_external.csv", index=False, encoding="utf-8-sig")

    # ---- [4] 정책 ----
    v, ch = policy_values(c, metrics, args.calib_order, args.switch_margin)
    v.to_csv(out / "policy_values.csv", index=False, encoding="utf-8-sig")
    ch.to_csv(out / "policy_choices.csv", index=False, encoding="utf-8-sig")
    summ = pd.concat([summarize(v, args, "all")] +
                     [summarize(v[v["posture"] == p], args, f"posture_{p}") for p in ("l", "s") if (v["posture"] == p).any()],
                     ignore_index=True)
    summ.to_csv(out / "policy_summary.csv", index=False, encoding="utf-8-sig")
    sens = margin_sensitivity(c, primary, args.calib_order, args.margin_grid, args)
    sens.to_csv(out / "margin_sensitivity.csv", index=False, encoding="utf-8-sig")

    # ---- [5] 판정 보류 / [6] subject 내 순위 ----
    ab = abstention(c, ch, metrics, args)
    ab.to_csv(out / "abstention.csv", index=False, encoding="utf-8-sig")
    rk = ranking_within(c, metrics, args)
    rk.to_csv(out / "ranking_within_subject.csv", index=False, encoding="utf-8-sig")

    # ---- [7] bad 판정 데이터를 정확도에서 빼면 ----
    ex = exclusion_analysis(c, metrics, args)
    ex.to_csv(out / "exclusion.csv", index=False, encoding="utf-8-sig")

    sa = summ[summ["subset"] == "all"]
    for m in metrics[:3]:
        plot_paired(v, m, args.main_gate, str(out / "plots" / f"paired_{m}.png"))
    plot_policy_delta(sa, metrics, str(out / "plots" / "policy_delta.png"))
    plot_abstention(ab, primary, str(out / "plots" / f"abstention_{primary}.png"))
    plot_classifier(c, thr, str(out / "plots" / "classifier_scores.png"))
    plot_exclusion(ex, primary, str(out / "plots" / f"exclusion_{primary}.png"))

    # ---- 콘솔 ----
    pd.set_option("display.width", 220)
    print("\n" + "=" * 110)
    print("[1] 캘브 모델 외부 정확도 (정답 good/bad + 판정 good/bad)")
    for _, a in ext.iterrows():
        if a["group"] not in ("ALL", "posture_l", "posture_s") or not a["n_judged"]:
            continue
        auc_txt = f"{a['auc']:.2f}" if pd.notna(a["auc"]) else "불가"
        print(f"    {a['group']:10s} n={int(a['n_judged']):3d} (good {int(a['n_truth_good'])}/bad {int(a['n_truth_bad'])})  "
              f"AUC {auc_txt}, bad 검출률 {a['bad_recall']:.2f}, good 재현율 {a['good_recall']:.2f}, "
              f"good 정밀도 {a['good_precision']:.2f}")

    print("\n[2] 같은 subject 안에서 순위를 맞히는가 (캘브 선택에 필요한 능력, 0.5 = 우연)")
    for _, r in rk[rk["metric"] == primary].iterrows():
        ci = f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]" if pd.notna(r.get("ci_low")) else "[CI 불가]"
        print(f"    {r['subset']:4s} subject {int(r['n_subjects']):2d}, 쌍 {int(r['n_pairs']):3d}: 쌍 순서 일치율 "
              f"{r['pair_concordance']:.2f} {ci} / p_good 1등 = 실제 1등 {r['top1_hit']:.0%} (우연 {r['top1_chance']:.0%})")

    n = len(ch)
    print(f"\n[3] 게이트 동작 (subject {n}개)")
    for pol, desc in (("gate_orig", "처음 good, 없으면 p_good 최고 (지난 버전)"),
                      ("gate_keep", "처음 good, 없으면 cali 유지"),
                      ("gate_margin", f"good이면서 p_good이 cali보다 {args.switch_margin:.2f} 이상 높을 때만 교체")):
        sw = ch[ch[pol] != ch["cali_fixed"]]
        print(f"    {pol:12s} 교체 {len(sw):2d}개 (자세 l {int((sw['posture'] == 'l').sum())}, "
              f"s {int((sw['posture'] == 's').sum())})  - {desc}")
    print(f"    후보 4개가 전부 bad: {int(ch['all_bad'].sum())}개 "
          f"(l {int((ch['all_bad'] & (ch['posture'] == 'l')).sum())}, s {int((ch['all_bad'] & (ch['posture'] == 's')).sum())})")
    for _, r in ch[ch["gate_margin"] != ch["cali_fixed"]].iterrows():
        print(f"      gate_margin 교체: {r['subject']:16s} {r['gate_path']} => {r['gate_margin']}")

    print(f"\n[4] 무호흡 정확도: cali 고정 대비 차이 (사람 bootstrap 95% CI, 좋아짐/같음/나빠짐)")
    for subset in ("all", "posture_l", "posture_s"):
        ss = summ[summ["subset"] == subset]
        if not len(ss):
            continue
        print(f"  ({subset})")
        for m in metrics:
            sm = ss[ss["metric"] == m].set_index("policy")
            if "cali_fixed" not in sm.index:
                continue
            if subset != "all" and m != primary:
                continue
            lb = " (낮을수록 좋음)" if lower_is_better(m) else ""
            print(f"  - {m}{lb}: cali 고정 {sm.at['cali_fixed', 'mean']:.3f}  (n={int(sm.at['cali_fixed', 'n_subjects'])})")
            for pol in POLICIES[1:]:
                if pol not in sm.index or pd.isna(sm.at[pol, "mean"]):
                    continue
                if m != primary and pol in ("model_best", "mean_all", "gate_orig"):
                    continue                                   # 보조 지표는 핵심 정책만 (전체는 policy_summary.csv)
                r = sm.loc[pol]
                gc = f"  gain_captured {r['gain_captured']:.0%}" if pd.notna(r.get("gain_captured")) else ""
                print(f"      {POLICY_KO[pol]:18s} {r['mean']:.3f}  차이 {r['mean_diff_vs_cali']:+.3f} {_fmt_ci(r)}  "
                      f"+{int(r['n_better'])}/={int(r['n_same'])}/-{int(r['n_worse'])}{gc}")

    print(f"\n[5] gate_margin 민감도 ({primary})")
    for _, r in sens.iterrows():
        print(f"    margin {r['margin']:.2f}: 교체 {int(r['n_switched']):2d}개, 차이 {r['mean_diff_vs_cali']:+.3f} "
              f"{_fmt_ci(r)}  +{int(r['n_better'])}/-{int(r['n_worse'])}")

    print(f"\n[6] 판정 보류: 보류된 세션이 정말 나쁜 세션인가 ({primary}, cali로 돌린 값)")
    for _, r in ab[ab["metric"] == primary].iterrows():
        rnd = (f"무작위로 같은 수 보류 시 통과 평균 {r['random_accepted_mean']:.3f} [{r['random_lo']:.3f}, {r['random_hi']:.3f}], "
               f"p={r['p_vs_random']:.3f}") if pd.notna(r.get("random_lo")) else "무작위 비교 불가"
        print(f"    {r['rule']:16s} 커버리지 {r['coverage']:.0%} (보류 {int(r['n_rejected'])}개, stand "
              f"{int(r['n_rejected_stand'])}) | 통과 {r['mean_accepted']:.3f} / 보류 {r['mean_rejected']:.3f} "
              f"(차이 {r['accepted_minus_rejected']:+.3f}) | {rnd}")
        print(f"    {'':16s} 같은 자세 안 (통과-보류): lay {r['l_acc_minus_rej']:+.3f} (통과 {r['l_n_acc']}/보류 {r['l_n_rej']}), "
              f"stand {r['s_acc_minus_rej']:+.3f} (통과 {r['s_n_acc']}/보류 {r['s_n_rej']})".replace("+nan", " n/a"))
    print("    읽는 법: 통과-보류 차이가 크고 p가 작을수록 '나쁜 세션을 골라 보류'한 것. model 규칙이 posture_stand 규칙보다")
    print("             나아야 캘브 모델을 쓸 의미가 있음. 같은 자세 안 차이가 n/a 면 그 자세는 통째로 보류/통과된 것.")

    def _f(x, fmt="{:.3f}"):
        return fmt.format(x) if pd.notna(x) else "n/a"

    print(f"\n[7] bad 판정 데이터를 정확도에서 아예 빼면 (판정불가 = {args.unjudgeable}, "
          f"기준: gain>0, 사람 CI 하한>0, p_random<{args.alpha}, p_posture<{args.alpha}, coverage>={args.min_coverage:.0%})")
    for m in metrics:
        sub = ex[ex["metric"] == m]
        if not len(sub) or (m != primary and m not in metrics[:3]):
            continue
        lb = " (낮을수록 좋음)" if lower_is_better(m) else ""
        print(f"  - {m}{lb}")
        for _, r in sub.iterrows():
            ci = (f"[{r['gain_ci_low']:+.3f}, {r['gain_ci_high']:+.3f}]" if pd.notna(r.get("gain_ci_low"))
                  else "[CI 불가]")
            print(f"    {r['unit']:15s} 제외 {int(r['n_excluded']):3d}/{int(r['n_total']):3d} (커버리지 {r['coverage']:.0%}, "
                  f"stand {int(r['n_excluded_stand'])}) | 전체 {_f(r['mean_all'])} -> 남김 {_f(r['mean_kept'])} "
                  f"(뺀 쪽 {_f(r['mean_excluded'])}) gain {_f(r['gain'], '{:+.3f}')} {ci}")
            print(f"    {'':15s} p_random {_f(r.get('p_random'))}, p_posture {_f(r.get('p_posture_random'))} | "
                  f"pooled {_f(r['pooled_all'])} -> {_f(r['pooled_kept'])} | "
                  f"정답 bad 비율: 뺀 쪽 {_f(r['truth_bad_in_excluded'], '{:.0%}')} / 남긴 쪽 "
                  f"{_f(r['truth_bad_in_kept'], '{:.0%}')}"
                  + (f" | 같은 사람 안 gain {_f(r.get('within_subject_gain'), '{:+.3f}')} "
                     f"(n={int(r['within_subject_n'])})" if r["unit"] == "all_candidates" else ""))
            print(f"    {'':15s} => {r['verdict']}")
    print("    읽는 법: cali_session 이 '효과 있음'이면 bad 판정 세션을 빼는 운용(판단 보류)이 의미 있음.")
    print("             '자세 효과'면 stand 세션만 빼는 규칙과 다를 바 없음. all_candidates 의 같은 사람 안 gain이")
    print("             0 이하면 모델은 나쁜 calibration이 아니라 원래 어려운 사람을 거르는 중.")
    print("=" * 110)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()