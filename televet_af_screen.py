#!/usr/bin/env python3
"""Transparent RR-based screening for possible equine AF episodes.

Version 0.2.0-screening. This is a review-prioritisation tool, not a diagnostic
algorithm. Raw records are retained; physiological calculations use separate
parsed and QC-labelled representations.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


VERSION = "0.2.0-screening"
TIME_RE = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})$")


SETTINGS: dict[str, dict[str, Any]] = {
    "minimum_candidate_duration_s": {"value": 20.0, "units": "s", "explanation": "Minimum refined non-pacing episode duration."},
    "rolling_window_s": {"value": 30.0, "units": "s", "explanation": "Feature window duration."},
    "rolling_step_s": {"value": 3.0, "units": "s", "explanation": "Feature window update interval."},
    "episode_merge_gap_s": {"value": 6.0, "units": "s", "explanation": "Join brief gaps between supported irregular periods."},
    "rr_min_ms": {"value": 250.0, "units": "ms", "explanation": "Absolute lower physiological/QRS-detection plausibility bound."},
    "rr_max_ms": {"value": 6000.0, "units": "ms", "explanation": "Absolute upper physiological/QRS-detection plausibility bound."},
    "timestamp_rr_tolerance_s": {"value": 1.1, "units": "s", "explanation": "Allowed difference between rounded timestamp increment and RR."},
    "marker_padding_s": {"value": 1.0, "units": "s", "explanation": "QC time padding around user-identified Televet error records."},
    "artifact_short_ratio": {"value": 0.38, "units": "ratio", "explanation": "Very short RR relative to local baseline for detector-pair QC."},
    "artifact_long_ratio": {"value": 1.65, "units": "ratio", "explanation": "Compensating long RR relative to local baseline for detector-pair QC."},
    "artifact_pair_sum_tolerance": {"value": 0.28, "units": "fraction", "explanation": "Tolerance around two baseline cycles for short-long detector pairs."},
    "avb_multiple_tolerance": {"value": 0.22, "units": "fraction", "explanation": "Tolerance around 2x or 3x local sinus cycle for AVB-like RR."},
    "avb_surrounding_cv_max": {"value": 0.12, "units": "ratio", "explanation": "Maximum surrounding RR CV for an isolated block-like interval."},
    "avb_prepost_shift_max": {"value": 0.18, "units": "fraction", "explanation": "Maximum pre/post median shift for AVB-like labelling."},
    "ectopy_short_ratio": {"value": 0.72, "units": "ratio", "explanation": "Short interval threshold for isolated ectopy-like pair."},
    "ectopy_pair_sum_tolerance": {"value": 0.25, "units": "fraction", "explanation": "Tolerance around two baseline cycles for an isolated ectopy-like pair."},
    "burst_analysis_window_s": {"value": 10.0, "units": "s", "explanation": "Expected burst-scale window; data-driven relative criteria still apply."},
    "burst_min_duration_s": {"value": 5.0, "units": "s", "explanation": "Minimum refined duration of a likely pacing burst."},
    "burst_max_duration_s": {"value": 40.0, "units": "s", "explanation": "Maximum pacing-like run retained; allows Televet-visible paced response/recovery to extend beyond the nominal 10 s command."},
    "burst_rr_ratio_max": {"value": 0.82, "units": "ratio", "explanation": "Burst median RR must be this fraction of surrounding baseline or less."},
    "burst_cv_max": {"value": 0.15, "units": "ratio", "explanation": "Maximum RR CV for a repetitive burst signature."},
    "burst_min_beats": {"value": 5, "units": "beats", "explanation": "Minimum beats in a burst-analysis window."},
    "burst_grid_step_s": {"value": 1.0, "units": "s", "explanation": "Step for burst-signature search."},
    "burst_merge_gap_s": {"value": 3.0, "units": "s", "explanation": "Merge brief gaps inside a burst signature."},
    "af_nrmssd_low": {"value": 0.14, "units": "ratio", "explanation": "Heuristic low evidence threshold for residual normalized RMSSD."},
    "af_nrmssd_high": {"value": 0.22, "units": "ratio", "explanation": "Heuristic strong evidence threshold for residual normalized RMSSD."},
    "af_cv_low": {"value": 0.14, "units": "ratio", "explanation": "Heuristic low evidence threshold for residual RR CV."},
    "af_cv_high": {"value": 0.22, "units": "ratio", "explanation": "Heuristic strong evidence threshold for residual RR CV."},
    "af_mad_low": {"value": 0.08, "units": "ratio", "explanation": "Low threshold for normalized robust RR MAD."},
    "af_mad_high": {"value": 0.14, "units": "ratio", "explanation": "Strong threshold for normalized robust RR MAD."},
    "af_median_diff_low": {"value": 0.07, "units": "ratio", "explanation": "Low threshold for median absolute successive RR difference."},
    "af_median_diff_high": {"value": 0.12, "units": "ratio", "explanation": "Strong threshold for median absolute successive RR difference."},
    "af_pdiff10_low": {"value": 0.45, "units": "fraction", "explanation": "Low threshold for successive RR pairs differing by >10%."},
    "af_pdiff10_high": {"value": 0.65, "units": "fraction", "explanation": "Strong threshold for successive RR pairs differing by >10%."},
    "af_score_yellow": {"value": 0.45, "units": "0-1", "explanation": "Minimum composite score for possible AF review."},
    "af_score_red": {"value": 0.68, "units": "0-1", "explanation": "Composite score for high-priority review if QC caps permit."},
    "red_max_artifact_fraction": {"value": 0.15, "units": "fraction", "explanation": "Maximum artefact fraction permitted for RED."},
    "red_max_avb_score": {"value": 0.30, "units": "0-1", "explanation": "Maximum AVB-likelihood permitted for RED."},
    "minimum_window_coverage": {"value": 0.70, "units": "fraction", "explanation": "Minimum approximate RR coverage for AF scoring."},
    "minimum_residual_beats": {"value": 7, "units": "beats", "explanation": "Minimum usable non-AVB/non-artefact/non-pacing beats in a window."},
    "long_context_window_s": {"value": 600.0, "units": "s", "explanation": "Context duration used to identify sustained rhythm changes that short windows may fragment."},
    "long_context_step_s": {"value": 60.0, "units": "s", "explanation": "Time grid for sustained-context assessment."},
    "long_candidate_min_duration_s": {"value": 600.0, "units": "s", "explanation": "Minimum duration for the separate sustained-context detector."},
    "long_merge_gap_s": {"value": 180.0, "units": "s", "explanation": "Maximum brief low-evidence gap joined inside a sustained-context candidate."},
    "long_score_threshold": {"value": 0.68, "units": "0-1", "explanation": "Per-window irregularity score counted as positive in sustained-context analysis."},
    "long_score_density_threshold": {"value": 0.70, "units": "fraction", "explanation": "Required proportion of positive short windows within the long context."},
    "long_score_mean_threshold": {"value": 0.75, "units": "0-1", "explanation": "Required mean irregularity score within the long context."},
    "long_vendor_support_fraction": {"value": 0.40, "units": "fraction", "explanation": "Low sustained prevalence of non-default Televet beat codes used only as supporting evidence, never alone."},
    "long_vendor_anchor_fraction": {"value": 0.75, "units": "fraction", "explanation": "Strong sustained prevalence of non-default Televet beat codes used to anchor high-priority long candidates."},
    "long_vendor_anchor_min_duration_s": {"value": 300.0, "units": "s", "explanation": "Minimum duration of strong vendor-code support needed for a RED sustained-context candidate."},
    "long_onset_lookback_s": {"value": 300.0, "units": "s", "explanation": "Maximum onset refinement before a strong sustained-context anchor while lower evidence remains present."},
    "long_max_core_artifact_fraction": {"value": 0.15, "units": "fraction", "explanation": "Maximum impossible-RR/timestamp/error/pair artefact burden in sustained-context detection."},
    "long_max_burst_fraction": {"value": 0.20, "units": "fraction", "explanation": "Maximum pacing-like beat fraction in sustained-context detection."},
    "recording_start_date": {"value": "", "units": "YYYY-MM-DD", "explanation": "Optional date for day/time output; blank preserves recording-day labels."},
}


def setting_values(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    values = {k: v["value"] for k, v in SETTINGS.items()}
    if overrides:
        values.update({k: v for k, v in overrides.items() if k in values})
    return values


def settings_from_workbook(path: Path) -> dict[str, Any]:
    if path.suffix.lower() != ".xlsx":
        return {}
    try:
        xls = pd.ExcelFile(path)
        if "Settings" not in xls.sheet_names:
            return {}
        preview = pd.read_excel(path, sheet_name="Settings", dtype=object, header=None)
        header_row = None
        for i in range(min(20, len(preview))):
            if any(str(v).strip().lower() == "parameter" for v in preview.iloc[i].dropna()):
                header_row = i
                break
        if header_row is None:
            return {}
        frame = pd.read_excel(path, sheet_name="Settings", dtype=object, header=header_row)
        normalized = {re.sub(r"[^a-z0-9]+", "", str(c).lower()): c for c in frame.columns}
        pcol = normalized.get("parameter")
        vcol = normalized.get("currentvalue") or normalized.get("value")
        if pcol is None or vcol is None:
            return {}
        return {str(row[pcol]).strip(): row[vcol] for _, row in frame.iterrows() if pd.notna(row[pcol]) and str(row[pcol]).strip() in SETTINGS and pd.notna(row[vcol])}
    except Exception:
        return {}


def _tod_seconds(text: str) -> float:
    match = TIME_RE.match(text.strip())
    if not match:
        return np.nan
    hour, minute, second = map(int, match.groups())
    if hour > 23 or minute > 59 or second > 59:
        return np.nan
    return float(hour * 3600 + minute * 60 + second)


def _make_record(line_no: int, raw: str, tokens: list[str]) -> dict[str, Any]:
    row: dict[str, Any] = {"Source_line": line_no, "Raw_text": raw.rstrip("\r\n"), "Record_type": "UNKNOWN", "RR_ms": np.nan, "Time_text": None, "BPM_export": np.nan, "Flag_tokens": None}
    if len(tokens) >= 5 and TIME_RE.match(tokens[1]) and tokens[0] != "0":
        try:
            row.update({"Record_type": "RR", "RR_ms": float(tokens[0]), "Time_text": tokens[1], "BPM_export": float(tokens[2]), "Flag_tokens": " ".join(tokens[3:])})
        except ValueError:
            pass
    elif len(tokens) >= 4 and tokens[0] == "0" and tokens[2].startswith(":") and TIME_RE.match(tokens[1] + tokens[2]):
        try:
            row.update({"Record_type": "TELEVET_ERROR", "RR_ms": 0.0, "Time_text": tokens[1] + tokens[2], "BPM_export": float(tokens[3]), "Flag_tokens": " ".join(tokens[4:])})
        except ValueError:
            pass
    elif not tokens:
        row["Record_type"] = "BLANK"
    return row


def parse_txt(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="ascii", errors="replace") as handle:
        for line_no, raw in enumerate(handle, 1):
            rows.append(_make_record(line_no, raw, raw.strip().split()))
    return pd.DataFrame(rows)


def _find_col(columns: Iterable[Any], candidates: set[str]) -> Any | None:
    for col in columns:
        key = re.sub(r"[^a-z0-9]+", "", str(col).lower())
        if key in candidates:
            return col
    return None


def parse_xlsx(path: Path) -> pd.DataFrame:
    xls = pd.ExcelFile(path)
    sheet = "Raw_RR" if "Raw_RR" in xls.sheet_names else xls.sheet_names[0]
    src = pd.read_excel(path, sheet_name=sheet, dtype=object)
    raw_col = _find_col(src.columns, {"rawtext", "rawline", "sourcetext"})
    if raw_col is not None:
        rows = []
        for i, value in enumerate(src[raw_col], 1):
            raw = "" if pd.isna(value) else str(value)
            rows.append(_make_record(i, raw, raw.strip().split()))
        return pd.DataFrame(rows)
    rr_col = _find_col(src.columns, {"rr", "rrms", "rrinterval", "rrintervalms"})
    time_col = _find_col(src.columns, {"time", "tid", "timestamp", "datetime", "datetime"})
    hr_col = _find_col(src.columns, {"hr", "bpm", "heartrate"})
    if rr_col is None or time_col is None:
        raise ValueError(f"Could not identify RR and time columns in sheet {sheet!r}: {list(src.columns)}")
    flag_cols = [c for c in src.columns if c not in {rr_col, time_col, hr_col}]
    rows = []
    for i, record in src.iterrows():
        rr = pd.to_numeric(pd.Series([record[rr_col]]), errors="coerce").iloc[0]
        tval = record[time_col]
        if isinstance(tval, (pd.Timestamp,)):
            time_text = tval.strftime("%H:%M:%S")
        elif hasattr(tval, "strftime"):
            time_text = tval.strftime("%H:%M:%S")
        elif isinstance(tval, (int, float, np.number)) and pd.notna(tval):
            sec = int(round((float(tval) % 1.0) * 86400)) % 86400
            time_text = f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"
        else:
            time_text = None if pd.isna(tval) else str(tval).strip()
        flags = " ".join(str(record[c]) for c in flag_cols if pd.notna(record[c]))
        bpm = pd.to_numeric(pd.Series([record[hr_col]]), errors="coerce").iloc[0] if hr_col is not None else np.nan
        if pd.isna(rr) and not time_text:
            rtype = "BLANK"
        elif rr == 0 and bpm == -2:
            rtype = "TELEVET_ERROR"
        else:
            rtype = "RR" if pd.notna(rr) and time_text else "UNKNOWN"
        raw = "\t".join("" if pd.isna(record[c]) else str(record[c]) for c in src.columns)
        rows.append({"Source_line": int(i) + 2, "Raw_text": raw, "Record_type": rtype, "RR_ms": float(rr) if pd.notna(rr) else np.nan, "Time_text": time_text, "BPM_export": float(bpm) if pd.notna(bpm) else np.nan, "Flag_tokens": flags or None})
    return pd.DataFrame(rows)


def reconstruct_time(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    tod = data["Time_text"].map(lambda x: _tod_seconds(str(x)) if pd.notna(x) else np.nan).to_numpy(float)
    unwrapped = np.full(len(data), np.nan)
    day = 0
    previous = None
    for i, value in enumerate(tod):
        if not np.isfinite(value):
            continue
        if previous is not None and value - previous < -43200:
            day += 1
        unwrapped[i] = value + day * 86400.0
        previous = value
    first = np.nanmin(unwrapped)
    data["Recording_day"] = np.floor(unwrapped / 86400.0) - math.floor(first / 86400.0) + 1
    data["Unwrapped_time_s"] = unwrapped
    data["Elapsed_s"] = unwrapped - first
    return data


def robust_cv(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan
    med = np.median(values)
    return float(1.4826 * np.median(np.abs(values - med)) / med) if med > 0 else np.nan


def _groups_from_mask(times: np.ndarray, mask: np.ndarray, gap_s: float) -> list[tuple[float, float, np.ndarray]]:
    idx = np.flatnonzero(mask & np.isfinite(times))
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(times[idx]) > gap_s) + 1
    groups = np.split(idx, breaks)
    return [(float(times[g[0]]), float(times[g[-1]]), g) for g in groups if len(g)]


def marker_clusters(markers: pd.DataFrame, padding: float) -> pd.DataFrame:
    times = np.sort(markers["Elapsed_s"].dropna().to_numpy(float))
    if not len(times):
        return pd.DataFrame(columns=["Start_s", "End_s", "Duration_s", "Error_records"])
    groups = np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > 2.0) + 1)
    return pd.DataFrame([{"Start_s": float(times[g[0]] - padding), "End_s": float(times[g[-1]] + padding), "Duration_s": float(times[g[-1]] - times[g[0]] + 2 * padding), "Error_records": int(len(g))} for g in groups])


def interval_fraction(start: float, end: float, intervals: pd.DataFrame) -> float:
    if end <= start or intervals.empty:
        return 0.0
    overlap = 0.0
    for left, right in intervals[["Start_s", "End_s"]].itertuples(index=False, name=None):
        overlap += max(0.0, min(end, right) - max(start, left))
    return min(1.0, overlap / (end - start))


def local_baseline(rr: np.ndarray, half_width: int = 7) -> np.ndarray:
    out = np.full(len(rr), np.nan)
    for i in range(len(rr)):
        lo, hi = max(0, i - half_width), min(len(rr), i + half_width + 1)
        vals = np.r_[rr[lo:i], rr[i + 1 : hi]]
        vals = vals[np.isfinite(vals)]
        if len(vals) < 4:
            continue
        med = np.median(vals)
        core = vals[(vals >= 0.55 * med) & (vals <= 1.45 * med)]
        out[i] = np.median(core) if len(core) >= 3 else med
    return out


def label_beat_qc(beats: pd.DataFrame, markers: pd.DataFrame, s: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    b = beats.copy().reset_index(drop=True)
    rr = b["RR_ms"].to_numpy(float)
    t = b["Elapsed_s"].to_numpy(float)
    b["Local_baseline_RR_ms"] = local_baseline(rr)
    base = b["Local_baseline_RR_ms"].to_numpy(float)
    b["RR_ratio_local"] = rr / base
    b["QC_impossible_RR"] = (rr < s["rr_min_ms"]) | (rr > s["rr_max_ms"]) | ~np.isfinite(rr)
    dt = np.r_[np.nan, np.diff(t)]
    b["Timestamp_delta_s"] = dt
    b["Timestamp_RR_difference_s"] = dt - rr / 1000.0
    b["QC_timestamp_mismatch"] = np.abs(b["Timestamp_RR_difference_s"]) > s["timestamp_rr_tolerance_s"]
    default_flags = b["Flag_tokens"].fillna("").str.strip().isin(["", "1 0", "1.0 0", "1.0 0.0"])
    b["QC_nondefault_vendor_flag"] = ~default_flags
    clusters = marker_clusters(markers, float(s["marker_padding_s"]))
    near_marker = np.zeros(len(b), dtype=bool)
    for left, right in clusters[["Start_s", "End_s"]].itertuples(index=False, name=None):
        # An RR interval ending just after an error cluster spans that cluster
        # and is still suspect even if its displayed end timestamp is outside
        # the padding. This avoids treating a missed-QRS long RR as physiology.
        interval_start = t - rr / 1000.0
        near_marker |= (t >= left) & (interval_start <= right)
    b["QC_near_Televet_error"] = near_marker
    pair = np.zeros(len(b), dtype=bool)
    for i in range(len(b) - 1):
        if not np.isfinite(base[i]) or base[i] <= 0:
            continue
        a, c = rr[i] / base[i], rr[i + 1] / base[i]
        pair_sum = (rr[i] + rr[i + 1]) / base[i]
        if min(a, c) < s["artifact_short_ratio"] and max(a, c) > s["artifact_long_ratio"] and abs(pair_sum - 2.0) <= 2.0 * s["artifact_pair_sum_tolerance"]:
            pair[i : i + 2] = True
    b["QC_detector_pair_like"] = pair
    core_artifact = b["QC_impossible_RR"] | b["QC_timestamp_mismatch"] | b["QC_near_Televet_error"] | b["QC_detector_pair_like"]
    b["QC_core_artefact"] = core_artifact
    # Non-default Televet codes are retained as an ambiguous vendor signal.
    # They remain conservative exclusions in the short-window detector, but
    # are not equated with proven artefact in the sustained-context detector.
    b["QC_artefact_suspect"] = core_artifact | b["QC_nondefault_vendor_flag"]

    # AV block: integer-multiple long RR with stable pre/post non-error neighbours.
    avb = np.zeros(len(b), dtype=bool)
    avb_multiple = np.full(len(b), np.nan)
    for i in range(3, len(b) - 3):
        if core_artifact.iloc[i] or not np.isfinite(base[i]) or base[i] <= 0:
            continue
        multiple = int(round(rr[i] / base[i]))
        if multiple not in (2, 3):
            continue
        if abs(rr[i] / base[i] - multiple) > s["avb_multiple_tolerance"] * multiple:
            continue
        pre = rr[i - 3 : i]
        post = rr[i + 1 : i + 4]
        if np.mean(pre) <= 0 or np.mean(post) <= 0:
            continue
        pre_cv = np.std(pre, ddof=1) / np.mean(pre)
        post_cv = np.std(post, ddof=1) / np.mean(post)
        shift = abs(np.median(pre) - np.median(post)) / max(np.median(np.r_[pre, post]), 1.0)
        if max(pre_cv, post_cv) <= s["avb_surrounding_cv_max"] and shift <= s["avb_prepost_shift_max"]:
            avb[i] = True
            avb_multiple[i] = multiple
    b["AVB_like"] = avb
    b["AVB_multiple"] = avb_multiple

    # Isolated ectopy-like short/long pair; labelled separately and excluded only
    # from residual AF metrics when surrounding rhythm is regular.
    ect = np.zeros(len(b), dtype=bool)
    for i in range(3, len(b) - 4):
        if core_artifact.iloc[i] or core_artifact.iloc[i + 1] or not np.isfinite(base[i]):
            continue
        a, c = rr[i] / base[i], rr[i + 1] / base[i]
        pair_sum = (rr[i] + rr[i + 1]) / base[i]
        around = np.r_[rr[i - 3 : i], rr[i + 2 : i + 5]]
        around_cv = np.std(around, ddof=1) / np.mean(around)
        if min(a, c) < s["ectopy_short_ratio"] and max(a, c) > 1.10 and abs(pair_sum - 2.0) <= 2.0 * s["ectopy_pair_sum_tolerance"] and around_cv <= 0.14:
            ect[i : i + 2] = True
    b["Isolated_ectopy_like"] = ect
    return b, clusters


def detect_bursts(beats: pd.DataFrame, s: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    t = beats["Elapsed_s"].to_numpy(float)
    rr = beats["RR_ms"].to_numpy(float)
    art = beats["QC_artefact_suspect"].to_numpy(bool)
    start, end = float(np.nanmin(t)), float(np.nanmax(t))
    centers = np.arange(start + s["burst_analysis_window_s"] / 2, end - s["burst_analysis_window_s"] / 2 + 1e-9, s["burst_grid_step_s"])
    candidates = []
    half = s["burst_analysis_window_s"] / 2
    for center in centers:
        lo = int(np.searchsorted(t, center - half, side="left")); hi = int(np.searchsorted(t, center + half, side="right"))
        vals = rr[lo:hi][~art[lo:hi]]
        if len(vals) < s["burst_min_beats"]:
            continue
        pre_lo = int(np.searchsorted(t, center - half - 25, side="left")); pre_hi = int(np.searchsorted(t, center - half - 3, side="left"))
        post_lo = int(np.searchsorted(t, center + half + 3, side="right")); post_hi = int(np.searchsorted(t, center + half + 25, side="right"))
        pre = rr[pre_lo:pre_hi][~art[pre_lo:pre_hi]]
        post = rr[post_lo:post_hi][~art[post_lo:post_hi]]
        context = np.r_[pre, post]
        if len(context) < 6:
            continue
        med = float(np.median(vals))
        baseline = float(np.median(context))
        cv = float(np.std(vals, ddof=1) / np.mean(vals)) if len(vals) > 1 else np.nan
        if med <= s["burst_rr_ratio_max"] * baseline and cv <= s["burst_cv_max"]:
            candidates.append((center - half, center + half, med, baseline, cv, len(vals)))
    if not candidates:
        return pd.DataFrame(columns=["Burst_ID", "Start_s", "End_s", "Duration_s", "Median_RR_ms", "Baseline_RR_ms", "RR_ratio", "RR_CV"]), np.zeros(len(beats), dtype=bool)
    cand = pd.DataFrame(candidates, columns=["Start_s", "End_s", "Median_RR_ms", "Baseline_RR_ms", "RR_CV", "Beats"])
    groups = np.split(np.arange(len(cand)), np.flatnonzero(cand.Start_s.to_numpy()[1:] - cand.End_s.to_numpy()[:-1] > s["burst_merge_gap_s"]) + 1)
    bursts = []
    beat_mask = np.zeros(len(beats), dtype=bool)
    for group in groups:
        left = float(cand.iloc[group].Start_s.min())
        right = float(cand.iloc[group].End_s.max())
        region = (t >= left) & (t <= right) & ~art
        if not np.any(region):
            continue
        pre_lo = int(np.searchsorted(t, left - 25, side="left")); pre_hi = int(np.searchsorted(t, left - 3, side="left"))
        post_lo = int(np.searchsorted(t, right + 3, side="right")); post_hi = int(np.searchsorted(t, right + 25, side="right"))
        context = np.r_[rr[pre_lo:pre_hi][~art[pre_lo:pre_hi]], rr[post_lo:post_hi][~art[post_lo:post_hi]]]
        if len(context) < 6:
            continue
        baseline = float(np.median(context))
        pace_beats = region & (rr <= 0.90 * baseline)
        clusters = _groups_from_mask(t, pace_beats, s["burst_merge_gap_s"])
        for pleft, pright, idx in clusters:
            duration = pright - pleft + float(np.median(rr[idx]) / 1000.0)
            if duration < s["burst_min_duration_s"] or duration > s["burst_max_duration_s"]:
                continue
            vals = rr[idx]
            cv = float(np.std(vals, ddof=1) / np.mean(vals)) if len(vals) > 1 else 0.0
            if len(vals) < s["burst_min_beats"] or cv > s["burst_cv_max"]:
                continue
            beat_mask[idx] = True
            bursts.append({"Start_s": pleft - float(vals[0] / 1000.0), "End_s": pright, "Duration_s": duration, "Median_RR_ms": float(np.median(vals)), "Baseline_RR_ms": baseline, "RR_ratio": float(np.median(vals) / baseline), "RR_CV": cv, "Beat_count": int(len(vals))})
    out = pd.DataFrame(bursts)
    if out.empty:
        return pd.DataFrame(columns=["Burst_ID", "Start_s", "End_s", "Duration_s", "Median_RR_ms", "Baseline_RR_ms", "RR_ratio", "RR_CV", "Beat_count"]), beat_mask
    out = out.sort_values("Start_s").reset_index(drop=True)
    out.insert(0, "Burst_ID", [f"B{i:04d}" for i in range(1, len(out) + 1)])
    return out, beat_mask


def rr_features(values: np.ndarray) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return {k: np.nan for k in ["median_rr", "mean_hr", "rmssd", "nrmssd", "rr_cv", "robust_mad", "median_abs_diff", "norm_median_abs_diff", "p_diff_08", "p_diff_10", "p_diff_15"]}
    med = float(np.median(values))
    diffs = np.diff(values)
    abs_d = np.abs(diffs)
    mean = float(np.mean(values))
    return {
        "median_rr": med,
        "mean_hr": 60000.0 / mean if mean > 0 else np.nan,
        "rmssd": float(np.sqrt(np.mean(diffs**2))),
        "nrmssd": float(np.sqrt(np.mean(diffs**2)) / med) if med > 0 else np.nan,
        "rr_cv": float(np.std(values, ddof=1) / mean) if len(values) > 1 and mean > 0 else np.nan,
        "robust_mad": robust_cv(values),
        "median_abs_diff": float(np.median(abs_d)),
        "norm_median_abs_diff": float(np.median(abs_d) / med) if med > 0 else np.nan,
        "p_diff_08": float(np.mean(abs_d > 0.08 * med)),
        "p_diff_10": float(np.mean(abs_d > 0.10 * med)),
        "p_diff_15": float(np.mean(abs_d > 0.15 * med)),
    }


def score_features(f: dict[str, float], s: dict[str, Any]) -> tuple[float, int]:
    def points(value: float, low: float, high: float, weight: float) -> tuple[float, int]:
        if not np.isfinite(value):
            return 0.0, 0
        if value >= high:
            return weight, 1
        if value >= low:
            return weight / 2.0, 1
        return 0.0, 0

    parts = [
        points(f["nrmssd"], s["af_nrmssd_low"], s["af_nrmssd_high"], 2.0),
        points(f["rr_cv"], s["af_cv_low"], s["af_cv_high"], 2.0),
        points(f["robust_mad"], s["af_mad_low"], s["af_mad_high"], 1.5),
        points(f["norm_median_abs_diff"], s["af_median_diff_low"], s["af_median_diff_high"], 1.5),
        points(f["p_diff_10"], s["af_pdiff10_low"], s["af_pdiff10_high"], 1.0),
    ]
    return sum(p for p, _ in parts) / 8.0, sum(n for _, n in parts)


def rolling_windows(beats: pd.DataFrame, marker_intervals: pd.DataFrame, s: dict[str, Any]) -> pd.DataFrame:
    t = beats["Elapsed_s"].to_numpy(float)
    rr = beats["RR_ms"].to_numpy(float)
    artifact = beats["QC_artefact_suspect"].to_numpy(bool)
    core_artifact = beats["QC_core_artefact"].to_numpy(bool)
    vendor_flag = beats["QC_nondefault_vendor_flag"].to_numpy(bool)
    avb = beats["AVB_like"].to_numpy(bool)
    ect = beats["Isolated_ectopy_like"].to_numpy(bool)
    burst = beats["Burst_pacing"].to_numpy(bool)
    window, step = float(s["rolling_window_s"]), float(s["rolling_step_s"])
    centers = np.arange(np.nanmin(t) + window / 2, np.nanmax(t) - window / 2 + 1e-9, step)
    marker_starts = marker_intervals.Start_s.to_numpy(float) if len(marker_intervals) else np.array([], dtype=float)
    marker_ends = marker_intervals.End_s.to_numpy(float) if len(marker_intervals) else np.array([], dtype=float)
    rows = []
    for center in centers:
        left, right = center - window / 2, center + window / 2
        lo = int(np.searchsorted(t, left, side="left")); hi = int(np.searchsorted(t, right, side="left"))
        sl = slice(lo, hi)
        keep_raw = ~burst[sl]
        raw_vals = rr[sl][keep_raw]
        keep_residual = ~artifact[sl] & ~avb[sl] & ~ect[sl] & ~burst[sl]
        residual_vals = rr[sl][keep_residual]
        keep_long_raw = ~core_artifact[sl] & ~burst[sl]
        keep_long_residual = ~core_artifact[sl] & ~avb[sl] & ~ect[sl] & ~burst[sl]
        long_raw_vals = rr[sl][keep_long_raw]
        long_residual_vals = rr[sl][keep_long_residual]
        raw_f = rr_features(raw_vals)
        res_f = rr_features(residual_vals)
        long_raw_f = rr_features(long_raw_vals)
        long_res_f = rr_features(long_residual_vals)
        count = hi - lo
        approx_coverage = min(1.0, float(np.nansum(rr[sl]) / 1000.0 / window)) if count else 0.0
        artefact_fraction = float(np.mean(artifact[sl])) if count else 1.0
        if len(marker_starts):
            mlo = int(np.searchsorted(marker_ends, left, side="right")); mhi = int(np.searchsorted(marker_starts, right, side="left"))
            overlap = np.maximum(0.0, np.minimum(right, marker_ends[mlo:mhi]) - np.maximum(left, marker_starts[mlo:mhi]))
            marker_fraction = min(1.0, float(np.sum(overlap) / window))
        else:
            marker_fraction = 0.0
        artefact_fraction = min(1.0, artefact_fraction + marker_fraction)
        core_artefact_fraction = float(np.mean(core_artifact[sl])) if count else 1.0
        vendor_flag_fraction = float(np.mean(vendor_flag[sl])) if count else 0.0
        avb_prop = float(np.mean(avb[sl])) if count else 0.0
        burst_prop = float(np.mean(burst[sl])) if count else 0.0
        raw_score, raw_support = score_features(raw_f, s)
        af_score, support = score_features(res_f, s)
        long_raw_score, long_raw_support = score_features(long_raw_f, s)
        long_score, long_support = score_features(long_res_f, s)
        residual_drop = max(0.0, raw_score - af_score)
        avb_score = min(1.0, 2.5 * avb_prop + 1.5 * residual_drop) if avb_prop > 0 else min(0.35, residual_drop)
        long_residual_drop = max(0.0, long_raw_score - long_score)
        long_avb_score = min(1.0, 2.5 * avb_prop + 1.5 * long_residual_drop) if avb_prop > 0 else min(0.35, long_residual_drop)
        eligible = approx_coverage >= s["minimum_window_coverage"] and len(residual_vals) >= s["minimum_residual_beats"]
        long_eligible = approx_coverage >= s["minimum_window_coverage"] and len(long_residual_vals) >= s["minimum_residual_beats"]
        long_positive = long_eligible and long_score >= s["long_score_threshold"] and long_support >= 3
        if not eligible:
            classification = "GREEN"
            reason = "insufficient coverage/usable beats"
        elif burst_prop > 0.35:
            classification = "GREEN"
            reason = "pacing-dominated window"
        elif af_score >= s["af_score_red"] and support >= 4 and artefact_fraction <= s["red_max_artifact_fraction"] and avb_score <= s["red_max_avb_score"]:
            classification = "RED"
            reason = "multiple strong residual irregularity measures with low AVB/artefact burden"
        elif af_score >= s["af_score_yellow"] and support >= 3:
            classification = "YELLOW"
            reason = "residual irregularity across multiple measures; manual ECG review required"
        elif raw_score >= s["af_score_yellow"] and (avb_score > 0.30 or artefact_fraction > 0.20):
            classification = "GREEN"
            reason = "raw irregularity better explained by AVB/artefact"
        else:
            classification = "NONE"
            reason = "below screening threshold"
        rows.append({
            "Window_start_s": left, "Window_end_s": right, "Window_center_s": center,
            "Beat_count": count, "Residual_beat_count": int(len(residual_vals)), "Data_coverage": approx_coverage,
            **{f"Raw_{k}": v for k, v in raw_f.items()}, **{f"Residual_{k}": v for k, v in res_f.items()},
            "AVB_count": int(np.sum(avb[sl])), "AVB_fraction": avb_prop, "AVB_score": avb_score,
            "Artefact_fraction": artefact_fraction, "Marker_error_fraction": marker_fraction,
            "Core_artefact_fraction": core_artefact_fraction, "Vendor_nondefault_fraction": vendor_flag_fraction,
            "Burst_fraction": burst_prop, "Raw_AF_score": raw_score, "Raw_support_measures": raw_support,
            "AF_score": af_score, "Support_measures": support,
            "Long_raw_AF_score": long_raw_score, "Long_raw_support_measures": long_raw_support,
            "Long_AF_score": long_score, "Long_support_measures": long_support, "Long_AVB_score": long_avb_score,
            "Long_residual_beat_count": int(len(long_residual_vals)), "Long_window_eligible": bool(long_eligible),
            "Long_window_positive": bool(long_positive), "Long_AF_score_eligible": long_score if long_eligible else np.nan,
            "Window_class": classification, "Window_reason": reason,
        })
    return pd.DataFrame(rows)


def beat_irregularity_support(beats: pd.DataFrame, s: dict[str, Any]) -> np.ndarray:
    rr = beats["RR_ms"].to_numpy(float)
    valid = ~(beats["QC_artefact_suspect"] | beats["AVB_like"] | beats["Isolated_ectopy_like"] | beats["Burst_pacing"]).to_numpy(bool)
    support = np.zeros(len(beats), dtype=bool)
    for i in range(3, len(beats) - 3):
        idx = np.arange(i - 3, i + 4)
        vals = rr[idx[valid[idx]]]
        if len(vals) < 5:
            continue
        f = rr_features(vals)
        criteria = sum([
            f["nrmssd"] >= 0.10,
            f["rr_cv"] >= 0.10,
            f["norm_median_abs_diff"] >= 0.06,
            f["p_diff_10"] >= 0.40,
        ])
        support[i] = criteria >= 3
    return support


def format_recording_time(seconds: float, raw: pd.DataFrame, start_date: str) -> str:
    first_tod = float(raw.loc[raw["Unwrapped_time_s"].notna(), "Unwrapped_time_s"].iloc[0] % 86400)
    total = first_tod + seconds
    day = int(total // 86400) + 1
    tod = int(round(total % 86400)) % 86400
    hhmmss = f"{tod // 3600:02d}:{(tod % 3600) // 60:02d}:{tod % 60:02d}"
    if start_date:
        stamp = pd.Timestamp(start_date) + pd.Timedelta(days=day - 1, seconds=tod)
        return stamp.strftime("%Y-%m-%d %H:%M:%S")
    return f"Day {day} {hhmmss}"


def aggregate_episodes(beats: pd.DataFrame, windows: pd.DataFrame, bursts: pd.DataFrame, raw: pd.DataFrame, s: dict[str, Any]) -> pd.DataFrame:
    positive = windows.Window_class.isin(["RED", "YELLOW"]).to_numpy()
    if not np.any(positive):
        return pd.DataFrame()
    wt = windows.Window_center_s.to_numpy(float)
    groups = _groups_from_mask(wt, positive, s["episode_merge_gap_s"] + s["rolling_step_s"])
    bt = beats.Elapsed_s.to_numpy(float)
    irr = beats["Irregularity_support"].to_numpy(bool)
    rows = []
    for _, _, win_idx in groups:
        union_left = float(windows.iloc[win_idx].Window_start_s.min())
        union_right = float(windows.iloc[win_idx].Window_end_s.max())
        candidate_beats = (bt >= union_left) & (bt <= union_right) & irr
        subgroups = _groups_from_mask(bt, candidate_beats, s["episode_merge_gap_s"])
        if not subgroups:
            continue
        # Keep the supported subgroup with greatest temporal extent; positive
        # window groups can occasionally contain two separated artefact islands.
        left, right, idx = max(subgroups, key=lambda g: g[1] - g[0])
        start = max(0.0, left - float(beats.iloc[idx[0]].RR_ms) / 1000.0)
        end = right
        duration = end - start
        if duration < s["minimum_candidate_duration_s"]:
            continue
        ew = windows[(windows.Window_center_s >= start) & (windows.Window_center_s <= end)]
        eb = beats[(beats.Elapsed_s >= start) & (beats.Elapsed_s <= end)]
        nonexcluded = eb[~(eb.QC_artefact_suspect | eb.AVB_like | eb.Isolated_ectopy_like | eb.Burst_pacing)]
        f = rr_features(nonexcluded.RR_ms.to_numpy(float))
        colour = "RED" if (ew.Window_class == "RED").any() else "YELLOW"
        artefact = float(eb.QC_artefact_suspect.mean()) if len(eb) else 1.0
        avb_count = int(eb.AVB_like.sum())
        avb_score = float(ew.AVB_score.mean()) if len(ew) else np.nan
        if colour == "RED" and (artefact > s["red_max_artifact_fraction"] or avb_score > s["red_max_avb_score"]):
            colour = "YELLOW"
        preceding = bursts[bursts.End_s <= start].tail(1)
        if len(preceding):
            burst_end = float(preceding.iloc[0].End_s)
            seconds_after = start - burst_end
            burst_related = seconds_after <= 30.0
        else:
            burst_end, seconds_after, burst_related = np.nan, np.nan, False
        reasons = []
        if f["nrmssd"] >= s["af_nrmssd_high"]: reasons.append("high residual nRMSSD")
        if f["rr_cv"] >= s["af_cv_high"]: reasons.append("high residual RR CV")
        if f["p_diff_10"] >= s["af_pdiff10_high"]: reasons.append("widely distributed successive RR changes")
        if avb_count: reasons.append(f"{avb_count} AVB-like interval(s) present")
        if artefact > 0.10: reasons.append("meaningful QC burden")
        if burst_related: reasons.append("onset within 30 s after likely burst")
        rows.append({
            "Start_s": start, "End_s": end, "Duration_sec": duration, "Duration_min": duration / 60.0,
            "Detection_mode": "Short-window",
            "AF_suspicion": "High review priority" if colour == "RED" else "Possible / indeterminate",
            "Colour": colour, "Mean_AF_score": float(ew.AF_score.mean()) if len(ew) else np.nan,
            "Max_AF_score": float(ew.AF_score.max()) if len(ew) else np.nan,
            "RMSSD_ms": f["rmssd"], "Normalised_RMSSD": f["nrmssd"], "RR_CV": f["rr_cv"],
            "Robust_MAD_normalised": f["robust_mad"], "Successive_variability": f["norm_median_abs_diff"],
            "P_diff_gt10pct": f["p_diff_10"], "AVB_score": avb_score, "Number_AVB_like_intervals": avb_count,
            "Artefact_fraction": artefact,
            "Core_artefact_fraction": float(eb.QC_core_artefact.mean()) if len(eb) else 1.0,
            "Vendor_nondefault_fraction": float(eb.QC_nondefault_vendor_flag.mean()) if len(eb) else 0.0,
            "Burst_related": bool(burst_related), "Preceding_burst_end_s": burst_end,
            "Seconds_after_burst": seconds_after, "Reason_for_flag": "; ".join(reasons) or "composite residual irregularity",
            "Manual_review": "Pending", "Final_manual_classification": "", "Notes": "",
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("Start_s").reset_index(drop=True)
    out.insert(0, "Episode_ID", [f"E{i:03d}" for i in range(1, len(out) + 1)])
    out.insert(2, "Start_date_time", [format_recording_time(x, raw, str(s["recording_start_date"])) for x in out.Start_s])
    out.insert(4, "End_date_time", [format_recording_time(x, raw, str(s["recording_start_date"])) for x in out.End_s])
    out["Preceding_burst_end"] = [format_recording_time(x, raw, str(s["recording_start_date"])) if np.isfinite(x) else "" for x in out.Preceding_burst_end_s]
    return out


def detect_sustained_context_episodes(
    beats: pd.DataFrame,
    windows: pd.DataFrame,
    bursts: pd.DataFrame,
    raw: pd.DataFrame,
    s: dict[str, Any],
) -> pd.DataFrame:
    """Find long irregular periods without treating vendor codes as artefact.

    Non-default Televet codes are proprietary and not interpreted as AF. They
    are used only as sustained supporting evidence after independent RR
    irregularity, coverage, core-QC and pacing requirements are met.
    """

    if windows.empty or beats.empty:
        return pd.DataFrame()
    step = float(s["long_context_step_s"])
    first = float(windows.Window_center_s.min())
    windows = windows.copy()
    windows["Long_bin"] = np.floor((windows.Window_center_s - first) / step).astype(int)
    minute = windows.groupby("Long_bin", as_index=False).agg(
        Context_center_s=("Window_center_s", "median"),
        Mean_long_score=("Long_AF_score_eligible", "mean"),
        Long_score_density=("Long_window_positive", "mean"),
        Mean_core_artefact=("Core_artefact_fraction", "mean"),
        Mean_vendor_nondefault=("Vendor_nondefault_fraction", "mean"),
        Mean_burst_fraction=("Burst_fraction", "mean"),
        Mean_long_avb=("Long_AVB_score", "mean"),
    )
    context_bins = max(3, int(round(float(s["long_context_window_s"]) / step)))
    vendor_bins = max(3, int(round(300.0 / step)))
    min_periods = max(2, context_bins // 2)
    for source, target in [
        ("Mean_long_score", "Context_long_score"),
        ("Long_score_density", "Context_score_density"),
        ("Mean_core_artefact", "Context_core_artefact"),
        ("Mean_burst_fraction", "Context_burst_fraction"),
        ("Mean_long_avb", "Context_long_avb"),
    ]:
        minute[target] = minute[source].rolling(context_bins, center=True, min_periods=min_periods).mean()
    minute["Context_vendor_nondefault"] = minute.Mean_vendor_nondefault.rolling(
        vendor_bins, center=True, min_periods=max(2, vendor_bins // 2)
    ).mean()

    support = (
        (minute.Context_long_score >= s["long_score_mean_threshold"])
        & (minute.Context_score_density >= s["long_score_density_threshold"])
        & (minute.Context_vendor_nondefault >= s["long_vendor_support_fraction"])
        & (minute.Context_core_artefact <= s["long_max_core_artifact_fraction"])
        & (minute.Context_burst_fraction <= s["long_max_burst_fraction"])
    ).to_numpy(bool)
    anchor = support & (minute.Context_vendor_nondefault.to_numpy(float) >= s["long_vendor_anchor_fraction"])
    times = minute.Context_center_s.to_numpy(float)
    groups = _groups_from_mask(times, support, float(s["long_merge_gap_s"]) + step)
    rows = []
    for low_left, low_right, idx in groups:
        low_start = max(0.0, low_left - step / 2.0)
        low_end = low_right + step / 2.0
        if low_end - low_start < float(s["long_candidate_min_duration_s"]):
            continue
        anchor_idx = idx[anchor[idx]]
        strong_anchor = False
        anchor_start = np.nan
        if len(anchor_idx):
            anchor_groups = np.split(anchor_idx, np.flatnonzero(np.diff(times[anchor_idx]) > step * 1.5) + 1)
            qualifying = [
                group for group in anchor_groups
                if len(group) and times[group[-1]] - times[group[0]] + step >= float(s["long_vendor_anchor_min_duration_s"])
            ]
            if qualifying:
                strongest = max(qualifying, key=lambda group: times[group[-1]] - times[group[0]])
                strong_anchor = True
                anchor_start = float(times[strongest[0]])
        start = max(low_start, anchor_start - float(s["long_onset_lookback_s"])) if strong_anchor else low_start
        end = low_end
        ew = windows[(windows.Window_center_s >= start) & (windows.Window_center_s <= end)]
        eb = beats[(beats.Elapsed_s >= start) & (beats.Elapsed_s <= end)]
        usable = eb[~(eb.QC_core_artefact | eb.AVB_like | eb.Isolated_ectopy_like | eb.Burst_pacing)]
        f = rr_features(usable.RR_ms.to_numpy(float))
        colour = "RED" if strong_anchor else "YELLOW"
        preceding = bursts[bursts.End_s <= start].tail(1)
        if len(preceding):
            burst_end = float(preceding.iloc[0].End_s)
            seconds_after = start - burst_end
            burst_related = seconds_after <= 30.0
        else:
            burst_end, seconds_after, burst_related = np.nan, np.nan, False
        vendor_fraction = float(eb.QC_nondefault_vendor_flag.mean()) if len(eb) else 0.0
        core_fraction = float(eb.QC_core_artefact.mean()) if len(eb) else 1.0
        reasons = [
            "sustained irregularity across 10-minute context",
            f"non-default Televet code fraction {vendor_fraction:.0%} (supporting evidence only)",
            "low core artefact and pacing burden",
        ]
        if not strong_anchor:
            reasons.append("no prolonged strong vendor-code anchor; classified YELLOW")
        rows.append({
            "Episode_ID": "",
            "Start_s": start,
            "Start_date_time": format_recording_time(start, raw, str(s["recording_start_date"])),
            "End_s": end,
            "End_date_time": format_recording_time(end, raw, str(s["recording_start_date"])),
            "Duration_sec": end - start,
            "Duration_min": (end - start) / 60.0,
            "Detection_mode": "Sustained-context",
            "AF_suspicion": "High review priority" if colour == "RED" else "Possible / indeterminate",
            "Colour": colour,
            "Mean_AF_score": float(ew.Long_AF_score.mean()) if len(ew) else np.nan,
            "Max_AF_score": float(ew.Long_AF_score.max()) if len(ew) else np.nan,
            "RMSSD_ms": f["rmssd"],
            "Normalised_RMSSD": f["nrmssd"],
            "RR_CV": f["rr_cv"],
            "Robust_MAD_normalised": f["robust_mad"],
            "Successive_variability": f["norm_median_abs_diff"],
            "P_diff_gt10pct": f["p_diff_10"],
            "AVB_score": float(ew.Long_AVB_score.mean()) if len(ew) else np.nan,
            "Number_AVB_like_intervals": int(eb.AVB_like.sum()) if len(eb) else 0,
            "Artefact_fraction": core_fraction,
            "Core_artefact_fraction": core_fraction,
            "Vendor_nondefault_fraction": vendor_fraction,
            "Burst_related": bool(burst_related),
            "Preceding_burst_end_s": burst_end,
            "Seconds_after_burst": seconds_after,
            "Reason_for_flag": "; ".join(reasons),
            "Manual_review": "Pending",
            "Final_manual_classification": "",
            "Notes": "",
            "Preceding_burst_end": format_recording_time(burst_end, raw, str(s["recording_start_date"])) if np.isfinite(burst_end) else "",
        })
    return pd.DataFrame(rows)


def combine_episode_tables(short: pd.DataFrame, sustained: pd.DataFrame) -> pd.DataFrame:
    """Prefer a sustained candidate over short fragments contained within it."""

    if sustained.empty:
        out = short.copy()
    elif short.empty:
        out = sustained.copy()
    else:
        keep = []
        for _, episode in short.iterrows():
            duration = max(float(episode.End_s - episode.Start_s), 1e-9)
            overlap = sustained.apply(
                lambda long: max(0.0, min(float(episode.End_s), float(long.End_s)) - max(float(episode.Start_s), float(long.Start_s))),
                axis=1,
            ).max()
            keep.append(float(overlap) / duration < 0.50)
        out = pd.concat([short.loc[keep], sustained], ignore_index=True, sort=False)
    if out.empty:
        return out
    out = out.sort_values("Start_s").reset_index(drop=True)
    out["Episode_ID"] = [f"E{i:03d}" for i in range(1, len(out) + 1)]
    return out


def dropout_table(beats: pd.DataFrame, s: dict[str, Any]) -> pd.DataFrame:
    dt = beats.Elapsed_s.diff()
    gap = dt - beats.RR_ms / 1000.0
    mask = gap > max(5.0, s["timestamp_rr_tolerance_s"])
    if not mask.any():
        return pd.DataFrame(columns=["Start_s", "End_s", "Duration_s", "Reason"])
    rows = []
    for i in np.flatnonzero(mask.to_numpy()):
        rows.append({"Start_s": float(beats.iloc[i - 1].Elapsed_s), "End_s": float(beats.iloc[i].Elapsed_s), "Duration_s": float(gap.iloc[i]), "Reason": "timestamp progression exceeds RR by >5 s"})
    return pd.DataFrame(rows)


def select_plot_segments(beats: pd.DataFrame, windows: pd.DataFrame, episodes: pd.DataFrame, bursts: pd.DataFrame) -> list[tuple[str, float, float]]:
    segments: list[tuple[str, float, float]] = []
    stable = windows[(windows.Window_class == "NONE") & (windows.Raw_AF_score < 0.15) & (windows.Artefact_fraction < 0.05)]
    if len(stable):
        c = float(stable.iloc[len(stable) // 2].Window_center_s); segments.append(("stable_sinus", c - 45, c + 45))
    avb = windows.sort_values(["AVB_count", "Raw_AF_score"], ascending=False)
    if len(avb) and avb.iloc[0].AVB_count > 0:
        c = float(avb.iloc[0].Window_center_s); segments.append(("sinus_with_avb", c - 45, c + 45))
    artefact = windows.sort_values("Artefact_fraction", ascending=False)
    if len(artefact) and artefact.iloc[0].Artefact_fraction > 0:
        c = float(artefact.iloc[0].Window_center_s); segments.append(("suspected_artefact", c - 45, c + 45))
    if len(bursts):
        c = float((bursts.iloc[0].Start_s + bursts.iloc[0].End_s) / 2); segments.append(("likely_burst_pacing", c - 45, c + 45))
    if len(episodes):
        top = episodes.sort_values("Max_AF_score", ascending=False).iloc[0]
        if float(top.End_s - top.Start_s) > 300 and len(windows):
            inside = windows[(windows.Window_center_s >= top.Start_s) & (windows.Window_center_s <= top.End_s)]
            score_column = "Long_AF_score" if "Long_AF_score" in inside else "AF_score"
            center = float(inside.sort_values(score_column, ascending=False).iloc[0].Window_center_s) if len(inside) else float((top.Start_s + top.End_s) / 2)
            segments.append(("top_irregular_candidate", center - 45, center + 45))
        else:
            segments.append(("top_irregular_candidate", float(top.Start_s) - 45, float(top.End_s) + 45))
    elif len(windows):
        top = windows.sort_values("AF_score", ascending=False).iloc[0]
        c = float(top.Window_center_s); segments.append(("highest_residual_irregularity", c - 45, c + 45))
    # Deduplicate near-identical centers.
    unique = []
    for seg in segments:
        if not any(abs((seg[1] + seg[2]) / 2 - (x[1] + x[2]) / 2) < 20 for x in unique):
            unique.append(seg)
    return unique


def plot_segment(name: str, left: float, right: float, beats: pd.DataFrame, windows: pd.DataFrame, output: Path) -> None:
    b = beats[(beats.Elapsed_s >= left) & (beats.Elapsed_s <= right)]
    w = windows[(windows.Window_center_s >= left) & (windows.Window_center_s <= right)]
    if b.empty:
        return
    width, height = 1800, 1120
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 28)
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
    except OSError:
        title_font = font = small = ImageFont.load_default()
    draw.text((80, 24), name.replace("_", " ").title() + " — screening diagnostics (not an ECG diagnosis)", fill="#1F2937", font=title_font)
    panels = [(100, 100, 1720, 495), (100, 545, 1720, 775), (100, 825, 1720, 1050)]
    duration = max(right - left, 1.0)

    def axes_box(box, ylabel, ymin, ymax):
        x0, y0, x1, y1 = box
        for frac in np.linspace(0, 1, 6):
            yy = int(y1 - frac * (y1 - y0))
            draw.line((x0, yy, x1, yy), fill="#E5E7EB", width=1)
            val = ymin + frac * (ymax - ymin)
            draw.text((12, yy - 8), f"{val:.0f}" if ymax > 10 else f"{val:.1f}", fill="#4B5563", font=small)
        for frac in np.linspace(0, 1, 7):
            xx = int(x0 + frac * (x1 - x0))
            draw.line((xx, y0, xx, y1), fill="#F0F2F5", width=1)
            draw.text((xx - 18, y1 + 7), f"{frac * duration:.0f}", fill="#4B5563", font=small)
        draw.rectangle(box, outline="#9CA3AF", width=1)
        draw.text((10, y0 + (y1 - y0) // 2 - 9), ylabel, fill="#111827", font=font)

    def xy(xs, ys, box, ymin, ymax):
        x0, y0, x1, y1 = box
        xx = x0 + (np.asarray(xs, float) - left) / duration * (x1 - x0)
        yy = y1 - (np.asarray(ys, float) - ymin) / max(ymax - ymin, 1e-9) * (y1 - y0)
        return np.c_[xx, yy]

    rr_y = b.RR_ms.to_numpy(float)
    rr_min = max(0.0, float(np.nanmin(rr_y) * 0.90))
    rr_max = float(np.nanmax(rr_y) * 1.08)
    axes_box(panels[0], "RR (ms)", rr_min, rr_max)
    pts = xy(b.Elapsed_s, rr_y, panels[0], rr_min, rr_max)
    draw.line([tuple(p) for p in pts], fill="#24435B", width=3)
    for p, is_avb, is_art, is_burst in zip(pts, b.AVB_like, b.QC_artefact_suspect, b.Burst_pacing):
        x0, y0 = map(float, p)
        if is_avb:
            draw.polygon([(x0, y0 - 8), (x0 - 7, y0 + 6), (x0 + 7, y0 + 6)], fill="#E69F00")
        if is_art:
            draw.line((x0 - 6, y0 - 6, x0 + 6, y0 + 6), fill="#C73E1D", width=3); draw.line((x0 - 6, y0 + 6, x0 + 6, y0 - 6), fill="#C73E1D", width=3)
        if is_burst:
            draw.rectangle((x0 - 5, y0 - 5, x0 + 5, y0 + 5), fill="#7A5195")
    draw.text((1180, 112), "RR line   ▲ AVB-like   × QC artefact   ■ likely burst", fill="#374151", font=small)

    diff = b.RR_ms.diff().abs().fillna(0).to_numpy(float)
    diff_max = max(100.0, float(np.nanquantile(diff, 0.99) * 1.15))
    axes_box(panels[1], "|ΔRR| (ms)", 0, diff_max)
    dpts = xy(b.Elapsed_s, np.minimum(diff, diff_max), panels[1], 0, diff_max)
    draw.line([tuple(p) for p in dpts], fill="#4E79A7", width=3)

    axes_box(panels[2], "Score / fraction", 0, 1)
    if not w.empty:
        for column, color in [("AF_score", "#D62728"), ("AVB_score", "#E69F00"), ("Artefact_fraction", "#6B7280")]:
            p = xy(w.Window_center_s, w[column], panels[2], 0, 1)
            if len(p) >= 2:
                draw.line([tuple(v) for v in p], fill=color, width=4 if column == "AF_score" else 3)
    for threshold, color in [(0.45, "#D9A300"), (0.68, "#B91C1C")]:
        y = panels[2][3] - threshold * (panels[2][3] - panels[2][1])
        for x0 in range(panels[2][0], panels[2][2], 16):
            draw.line((x0, y, min(x0 + 8, panels[2][2]), y), fill=color, width=2)
    draw.text((1180, 837), "AF score   AVB score   artefact fraction", fill="#374151", font=small)
    draw.text((650, 1080), f"Seconds from segment start (segment begins at {left:.1f} s recording elapsed)", fill="#111827", font=font)
    image.save(output / f"{name}.png")


def analyze(input_path: Path, output_dir: Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    s = setting_values(overrides)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw0 = parse_txt(input_path) if input_path.suffix.lower() in {".txt", ".csv", ".tsv"} else parse_xlsx(input_path)
    raw = reconstruct_time(raw0)
    beats0 = raw[raw.Record_type == "RR"].copy()
    markers = raw[raw.Record_type == "TELEVET_ERROR"].copy()
    beats, marker_int = label_beat_qc(beats0, markers, s)
    bursts, burst_mask = detect_bursts(beats, s)
    beats["Burst_pacing"] = burst_mask
    beats["Irregularity_support"] = beat_irregularity_support(beats, s)
    windows = rolling_windows(beats, marker_int, s)
    short_episodes = aggregate_episodes(beats, windows, bursts, raw, s)
    sustained_episodes = detect_sustained_context_episodes(beats, windows, bursts, raw, s)
    episodes = combine_episode_tables(short_episodes, sustained_episodes)
    dropouts = dropout_table(beats, s)

    # Add human-readable times to key tables.
    for table, start_col, end_col in [(bursts, "Start_s", "End_s"), (marker_int, "Start_s", "End_s"), (dropouts, "Start_s", "End_s")]:
        if not table.empty:
            table.insert(1, "Start_time", [format_recording_time(x, raw, str(s["recording_start_date"])) for x in table[start_col]])
            table.insert(3, "End_time", [format_recording_time(x, raw, str(s["recording_start_date"])) for x in table[end_col]])
    duration = float(raw.Unwrapped_time_s.max() - raw.Unwrapped_time_s.min())
    usable = duration - float(marker_int.Duration_s.sum()) - float(dropouts.Duration_s.sum() if len(dropouts) else 0.0)
    suspected = episodes[episodes.Colour.isin(["RED", "YELLOW"])] if len(episodes) else episodes
    summary = {
        "Version": VERSION,
        "Input_file": str(input_path),
        "Total_source_rows": int(len(raw)),
        "RR_rows": int(len(beats)),
        "Televet_error_rows": int(len(markers)),
        "Unknown_rows": int((raw.Record_type == "UNKNOWN").sum()),
        "Recording_duration_s": duration,
        "Usable_recording_duration_s": max(0.0, usable),
        "Midnight_rollovers": int(raw.Recording_day.max() - 1),
        "Duplicate_RR_timestamps": int((beats.Timestamp_delta_s == 0).sum()),
        "Timestamp_RR_mismatches": int(beats.QC_timestamp_mismatch.sum()),
        "Likely_AVB_intervals": int(beats.AVB_like.sum()),
        "Likely_pacing_bursts": int(len(bursts)),
        "Sustained_context_candidates": int((episodes.Detection_mode == "Sustained-context").sum()) if len(episodes) and "Detection_mode" in episodes else 0,
        "Major_dropout_periods": int(len(dropouts)),
        "Major_dropout_duration_s": float(dropouts.Duration_s.sum()) if len(dropouts) else 0.0,
        "RED_candidates": int((episodes.Colour == "RED").sum()) if len(episodes) else 0,
        "YELLOW_candidates": int((episodes.Colour == "YELLOW").sum()) if len(episodes) else 0,
        "Suspected_AF_total_duration_s": float(suspected.Duration_sec.sum()) if len(suspected) else 0.0,
        "Longest_suspected_AF_episode_s": float(suspected.Duration_sec.max()) if len(suspected) else 0.0,
        "Conclusion": f"No candidate met the configured >={float(s['minimum_candidate_duration_s']):g} s screening criteria." if not len(suspected) else "One or more RR-based candidates require manual review in the original Televet ECG.",
    }
    raw.to_csv(output_dir / "raw_records.csv", index=False)
    raw[["Source_line", "Raw_text", "Record_type", "RR_ms", "Time_text", "BPM_export", "Flag_tokens"]].to_csv(output_dir / "raw_workbook.csv", index=False)
    raw.loc[raw.Record_type == "TELEVET_ERROR", ["Source_line", "Raw_text", "Record_type", "RR_ms", "Time_text", "BPM_export", "Flag_tokens"]].to_csv(output_dir / "televet_error_records.csv", index=False)
    beats.to_csv(output_dir / "processed_rr.csv", index=False)
    windows.to_csv(output_dir / "rolling_windows.csv", index=False)
    windows[windows.Window_class.isin(["RED", "YELLOW"])].to_csv(output_dir / "candidate_windows.csv", index=False)
    episodes.to_csv(output_dir / "episodes.csv", index=False)
    sustained_episodes.to_csv(output_dir / "sustained_context_candidates.csv", index=False)
    bursts.to_csv(output_dir / "pacing_bursts.csv", index=False)
    marker_int.to_csv(output_dir / "televet_error_clusters.csv", index=False)
    dropouts.to_csv(output_dir / "dropouts.csv", index=False)
    settings_rows = [{"Parameter": k, "Current_value": s[k], "Units": v["units"], "Explanation": v["explanation"]} for k, v in SETTINGS.items()]
    pd.DataFrame(settings_rows).to_csv(output_dir / "settings.csv", index=False)
    with (output_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    with (output_dir / "settings.json").open("w") as f:
        json.dump(s, f, indent=2)
    for name, left, right in select_plot_segments(beats, windows, episodes, bursts):
        plot_segment(name, max(0.0, left), min(duration, right), beats, windows, output_dir)
    return summary


def _parse_validation_time(value: Any, raw: pd.DataFrame, start_date: str) -> float:
    if isinstance(value, (int, float, np.number)) and np.isfinite(value):
        return float(value)
    text = str(value).strip()
    if not text:
        return np.nan
    try:
        return float(text)
    except ValueError:
        pass
    match = re.match(r"^Day\s+(\d+)\s+(\d{1,2}:\d{2}:\d{2})$", text, re.I)
    first_tod = float(raw.loc[raw.Unwrapped_time_s.notna(), "Unwrapped_time_s"].iloc[0] % 86400)
    if match:
        return (int(match.group(1)) - 1) * 86400 + _tod_seconds(match.group(2)) - first_tod
    if TIME_RE.match(text):
        elapsed = _tod_seconds(text) - first_tod
        return elapsed if elapsed >= 0 else elapsed + 86400
    if start_date:
        try:
            return float((pd.Timestamp(text) - pd.Timestamp(start_date) - pd.Timedelta(seconds=first_tod)).total_seconds())
        except Exception:
            return np.nan
    return np.nan


def compare_validation(validation_path: Path, raw_csv: Path, episode_csv: Path, output_dir: Path, start_date: str = "") -> dict[str, Any]:
    labels = pd.read_csv(validation_path)
    raw = pd.read_csv(raw_csv)
    episodes = pd.read_csv(episode_csv) if episode_csv.exists() and episode_csv.stat().st_size else pd.DataFrame()
    normalized = {re.sub(r"[^a-z0-9]+", "", c.lower()): c for c in labels.columns}
    start_col = normalized.get("startseconds") or normalized.get("starts") or normalized.get("starttimestamp") or normalized.get("start")
    end_col = normalized.get("endseconds") or normalized.get("ends") or normalized.get("endtimestamp") or normalized.get("end")
    class_col = normalized.get("manualclassification") or normalized.get("classification")
    if not start_col or not end_col or not class_col:
        raise ValueError("Validation CSV needs start, end, and manual classification columns.")
    rows = []
    for _, label in labels.iterrows():
        start = _parse_validation_time(label[start_col], raw, start_date)
        end = _parse_validation_time(label[end_col], raw, start_date)
        best = None
        best_overlap = 0.0
        if np.isfinite(start) and np.isfinite(end) and end > start and not episodes.empty:
            for _, ep in episodes.iterrows():
                overlap = max(0.0, min(end, ep.End_s) - max(start, ep.Start_s))
                if overlap > best_overlap:
                    best_overlap, best = overlap, ep
        predicted = "NONE" if best is None else str(best.Colour)
        manual = str(label[class_col]).strip()
        rows.append({**label.to_dict(), "Parsed_start_s": start, "Parsed_end_s": end, "Automatic_classification": predicted, "Matched_episode_ID": "" if best is None else best.Episode_ID, "Overlap_s": best_overlap, "Manual_AF": manual.upper() == "AF", "Screen_positive": predicted in {"RED", "YELLOW"}})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "validation_comparison.csv", index=False)
    valid = comparison[np.isfinite(comparison.Parsed_start_s) & np.isfinite(comparison.Parsed_end_s)]
    tp = int(np.sum(valid.Manual_AF & valid.Screen_positive)); fn = int(np.sum(valid.Manual_AF & ~valid.Screen_positive))
    fp = int(np.sum(~valid.Manual_AF & valid.Screen_positive)); tn = int(np.sum(~valid.Manual_AF & ~valid.Screen_positive))
    metrics = {"labelled_segments": int(len(valid)), "TP": tp, "FN": fn, "FP": fp, "TN": tn, "sensitivity": tp / (tp + fn) if tp + fn else None, "specificity": tn / (tn + fp) if tn + fp else None, "PPV": tp / (tp + fp) if tp + fp else None, "NPV": tn / (tn + fn) if tn + fn else None}
    (output_dir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Televet TXT/CSV export or workbook containing Raw_RR")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_output"))
    parser.add_argument("--settings-json", type=Path)
    parser.add_argument("--validation-csv", type=Path, help="Optional manual labels: start, end, manual classification")
    args = parser.parse_args()
    overrides = json.loads(args.settings_json.read_text()) if args.settings_json else settings_from_workbook(args.input)
    summary = analyze(args.input, args.output_dir, overrides)
    if args.validation_csv:
        metrics = compare_validation(args.validation_csv, args.output_dir / "raw_records.csv", args.output_dir / "episodes.csv", args.output_dir, str(setting_values(overrides)["recording_start_date"]))
        summary["Validation"] = metrics
    else:
        pd.DataFrame(columns=["Horse", "Start", "End", "Manual_classification", "Notes"]).to_csv(args.output_dir / "validation_template.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
