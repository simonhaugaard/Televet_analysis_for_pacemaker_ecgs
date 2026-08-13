"""I/O helpers for the Streamlit interface.

The scientific analysis remains in ``televet_af_screen.py``. This module only
manages temporary uploads, human-readable reports, and downloadable bundles.
"""

from __future__ import annotations

import html
import io
import json
import re
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from televet_af_screen import VERSION, analyze


ALLOWED_SUFFIXES = {".txt", ".csv", ".tsv"}
APP_VERSION = "0.3.0"


def safe_stem(filename: str) -> str:
    """Return a conservative output stem without trusting the upload path."""

    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned[:80] or "televet_recording"


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def _duration_text(seconds: Any) -> str:
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "—"
    hours, remainder = divmod(max(0, int(round(value))), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d} h {minutes:02d} min {secs:02d} s"


def build_html_report(summary: dict[str, Any], episodes: pd.DataFrame, horse_name: str) -> str:
    """Build a portable, self-contained screening summary."""

    display = episodes.copy()
    wanted = [
        "Episode_ID", "Start_date_time", "End_date_time", "Duration_sec", "Detection_mode",
        "Colour", "Mean_AF_score", "RMSSD_ms", "Normalised_RMSSD",
        "RR_CV", "AVB_score", "Artefact_fraction", "Burst_related",
        "Seconds_after_burst", "Reason_for_flag",
    ]
    display = display[[c for c in wanted if c in display.columns]]
    table = "<p>No episode met the configured screening criteria.</p>" if display.empty else display.to_html(
        index=False, escape=True, classes="episodes", border=0, float_format=lambda value: f"{value:.3f}"
    )
    title = html.escape(horse_name.strip() or "Unnamed recording")
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Televet RR screening — {title}</title>
<style>
body{{font-family:Arial,sans-serif;color:#172033;max-width:1500px;margin:32px auto;padding:0 24px}}
h1{{color:#17365d}} .warning{{background:#fff4ce;border-left:6px solid #b7791f;padding:14px}}
.cards{{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}} .card{{border:1px solid #d8dee9;border-radius:8px;padding:12px 18px;min-width:170px}}
.value{{font-size:1.6rem;font-weight:700}} table{{border-collapse:collapse;width:100%;font-size:0.86rem}}
th,td{{border:1px solid #d8dee9;padding:7px;text-align:left}} th{{background:#17365d;color:white;position:sticky;top:0}}
tr:has(td:nth-child(5)){{background:#fff}} footer{{margin-top:24px;color:#5d6678;font-size:.85rem}}
</style></head><body>
<h1>Televet RR screening report — {title}</h1>
<div class="warning"><strong>Screening only:</strong> RED and YELLOW are ECG review priorities, not AF diagnoses or probabilities.</div>
<div class="cards">
<div class="card"><div>Recording duration</div><div class="value">{_duration_text(summary.get('Recording_duration_s'))}</div></div>
<div class="card"><div>RED candidates</div><div class="value">{summary.get('RED_candidates', 0)}</div></div>
<div class="card"><div>YELLOW candidates</div><div class="value">{summary.get('YELLOW_candidates', 0)}</div></div>
<div class="card"><div>Longest flag</div><div class="value">{_duration_text(summary.get('Longest_suspected_AF_episode_s', 0))}</div></div>
</div>
<h2>Candidate episodes</h2>{table}
<footer>Generated {generated} with web interface {APP_VERSION} and screening engine {html.escape(VERSION)}. Confirm every candidate in the original Televet ECG.</footer>
</body></html>"""


def run_uploaded_analysis(
    uploaded_bytes: bytes,
    original_name: str,
    overrides: dict[str, Any],
    horse_name: str = "",
) -> dict[str, Any]:
    """Run one uploaded recording in an isolated temporary directory."""

    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError("The web app accepts Televet TXT, CSV, or TSV exports. Use the original TXT when available.")
    if not uploaded_bytes:
        raise ValueError("The uploaded file is empty.")

    with tempfile.TemporaryDirectory(prefix="televet_af_") as temporary:
        work = Path(temporary)
        input_path = work / f"input{suffix}"
        output_dir = work / "analysis"
        input_path.write_bytes(uploaded_bytes)
        summary = analyze(input_path, output_dir, overrides)

        episodes = _read_csv(output_dir / "episodes.csv")
        bursts = _read_csv(output_dir / "pacing_bursts.csv")
        dropouts = _read_csv(output_dir / "dropouts.csv")
        qc_events = _read_csv(output_dir / "televet_error_clusters.csv")
        settings = _read_csv(output_dir / "settings.csv")

        report_html = build_html_report(summary, episodes, horse_name)
        (output_dir / "screening_report.html").write_text(report_html, encoding="utf-8")
        metadata = {
            "horse_or_recording": horse_name.strip(),
            "original_filename": Path(original_name).name,
            "processed_utc": datetime.now(timezone.utc).isoformat(),
            "app_version": APP_VERSION,
            "screening_engine_version": VERSION,
            "screening_not_diagnosis": True,
        }
        (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        archive_buffer = io.BytesIO()
        with zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for file_path in sorted(output_dir.iterdir()):
                if file_path.is_file():
                    archive.write(file_path, arcname=file_path.name)

        plots = {
            path.stem: path.read_bytes()
            for path in sorted(output_dir.glob("*.png"))
        }
        episodes_csv = episodes.to_csv(index=False).encode("utf-8-sig")

        return {
            "summary": summary,
            "episodes": episodes,
            "bursts": bursts,
            "dropouts": dropouts,
            "qc_events": qc_events,
            "settings": settings,
            "plots": plots,
            "archive": archive_buffer.getvalue(),
            "episodes_csv": episodes_csv,
            "html_report": report_html.encode("utf-8"),
            "download_stem": safe_stem(original_name),
            "metadata": metadata,
        }
