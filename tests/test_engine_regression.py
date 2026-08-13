#!/usr/bin/env python3
"""Deterministic synthetic checks for Televet AF screening v0.1.0."""

from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from televet_af_screen import (
    aggregate_episodes,
    beat_irregularity_support,
    detect_bursts,
    label_beat_qc,
    reconstruct_time,
    rolling_windows,
    setting_values,
)


def make_raw(rr_values, start_tod=12 * 3600, extra_gap_at=None):
    elapsed = np.cumsum(np.asarray(rr_values, float)) / 1000.0
    if extra_gap_at is not None:
        elapsed[extra_gap_at:] += 10.0
    rows = []
    for i, (rr, sec) in enumerate(zip(rr_values, elapsed), 1):
        tod = int(round(start_tod + sec)) % 86400
        text = f"{tod // 3600:02d}:{(tod % 3600) // 60:02d}:{tod % 60:02d}"
        rows.append({"Source_line": i, "Raw_text": f"{rr}\t{text}\t{int(60000/rr)}\t1\t0", "Record_type": "RR", "RR_ms": float(rr), "Time_text": text, "BPM_export": float(int(60000 / rr)), "Flag_tokens": "1 0"})
    return reconstruct_time(pd.DataFrame(rows))


def run_case(rr_values, extra_gap_at=None):
    s = setting_values()
    raw = make_raw(rr_values, extra_gap_at=extra_gap_at)
    beats, markers = label_beat_qc(raw.copy(), raw.iloc[0:0].copy(), s)
    bursts, burst_mask = detect_bursts(beats, s)
    beats["Burst_pacing"] = burst_mask
    beats["Irregularity_support"] = beat_irregularity_support(beats, s)
    windows = rolling_windows(beats, markers, s)
    episodes = aggregate_episodes(beats, windows, bursts, raw, s)
    return beats, bursts, windows, episodes


def main():
    results = []

    beats, bursts, windows, episodes = run_case([1800] * 90)
    assert episodes.empty, "Stable sinus generated an AF candidate"
    results.append("PASS stable sinus: no candidate")

    sequence = [1800] * 12 + [3600] + [1800] * 20
    beats, bursts, windows, episodes = run_case(sequence)
    assert beats.AVB_like.sum() >= 1, "Isolated 2x interval was not labelled AVB-like"
    assert episodes.empty, "Isolated AVB generated an AF candidate"
    results.append("PASS isolated AVB: labelled and no candidate")

    frequent_avb = ([1800] * 7 + [3600]) * 12
    beats, bursts, windows, episodes = run_case(frequent_avb)
    assert beats.AVB_like.sum() >= 3, "Frequent block-like intervals were not recognized"
    assert not ((windows.Window_class == "RED") & (windows.AVB_score > 0.30)).any(), "AVB-dominated window became RED"
    results.append("PASS frequent AVB: no AVB-dominated RED window")

    pacing = [1800] * 30 + [600] * 17 + [1800] * 30
    beats, bursts, windows, episodes = run_case(pacing)
    assert len(bursts) >= 1 and beats.Burst_pacing.sum() >= 10, "10 s repetitive faster run was not detected as pacing"
    assert episodes.empty, "Pacing burst generated an AF candidate"
    results.append("PASS 10 s pacing: detected and excluded")

    irregular = [1800] * 25 + ([900, 1750, 1100, 2050, 1250, 800, 1650] * 8) + [1800] * 20
    beats, bursts, windows, episodes = run_case(irregular)
    assert len(episodes) >= 1 and episodes.Duration_sec.max() >= 20, "Sustained synthetic irregular rhythm was missed"
    results.append("PASS sustained irregular rhythm: >=20 s candidate detected")

    beats, bursts, windows, episodes = run_case([1800] * 90, extra_gap_at=45)
    assert beats.QC_timestamp_mismatch.sum() >= 1, "Injected dropout was not flagged"
    assert not (windows.Window_class == "RED").any(), "Dropout created a RED candidate"
    results.append("PASS dropout: timestamp mismatch flagged and no RED")

    raw = make_raw([1800] * 20, start_tod=23 * 3600 + 59 * 60 + 45)
    assert int(raw.Recording_day.max()) == 2 and raw.Elapsed_s.is_monotonic_increasing, "Midnight rollover failed"
    results.append("PASS midnight: recording day incremented and elapsed time monotonic")

    print("\n".join(results))


if __name__ == "__main__":
    main()
