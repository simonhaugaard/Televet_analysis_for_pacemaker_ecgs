"""Streamlit interface for transparent equine Televet RR screening."""

from __future__ import annotations

import traceback
from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

from app_utils import APP_VERSION, run_uploaded_analysis
from televet_af_screen import SETTINGS, VERSION, setting_values


st.set_page_config(
    page_title="Televet RR screening",
    page_icon="🐴",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {border: 1px solid #d9e0ea; border-radius: .6rem; padding: .7rem 1rem; background: #fbfcfe;}
.screening-banner {background:#fff7df; border-left:6px solid #b7791f; padding:14px 16px; border-radius:4px; margin-bottom:18px;}
.small-note {color:#536174; font-size:.9rem;}
</style>
""",
    unsafe_allow_html=True,
)


def duration_label(seconds: Any) -> str:
    try:
        total = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return "—"
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours} h {minutes:02d} min {secs:02d} s"


def episode_style(row: pd.Series) -> list[str]:
    colour = str(row.get("Colour", ""))
    background = {"RED": "#ffd9d9", "YELLOW": "#fff1b8", "GREEN": "#ddf3e4"}.get(colour, "")
    return [f"background-color: {background}" if background else "" for _ in row]


def expert_setting_input(name: str, definition: dict[str, Any], current: Any) -> Any:
    label = name.replace("_", " ").capitalize()
    help_text = f"{definition['explanation']} Units: {definition['units']}."
    if isinstance(current, int) and not isinstance(current, bool):
        return st.number_input(label, value=int(current), step=1, help=help_text, key=f"setting_{name}")
    if isinstance(current, float):
        step = 0.01 if abs(current) < 10 else 1.0
        return st.number_input(label, value=float(current), step=step, format="%.4f", help=help_text, key=f"setting_{name}")
    return st.text_input(label, value=str(current), help=help_text, key=f"setting_{name}")


defaults = setting_values()

with st.sidebar:
    st.header("Analysis settings")
    horse_name = st.text_input("Horse or recording name", placeholder="e.g. Calito")
    minimum_duration = st.number_input(
        "Minimum candidate duration (seconds)", min_value=10.0, max_value=600.0,
        value=float(defaults["minimum_candidate_duration_s"]), step=5.0,
        help="Default: 20 seconds. Shorter values increase the number of review flags.",
    )
    use_date = st.checkbox("Recording date is known")
    recording_date = st.date_input("Recording start date", value=date.today(), disabled=not use_date)

    overrides: dict[str, Any] = {
        "minimum_candidate_duration_s": minimum_duration,
        "recording_start_date": recording_date.isoformat() if use_date else "",
    }

    with st.expander("Expert settings", expanded=False):
        st.warning("Change these only as part of documented validation. Defaults are not clinically validated thresholds.")
        simple_names = {"minimum_candidate_duration_s", "recording_start_date"}
        for parameter, definition in SETTINGS.items():
            if parameter in simple_names:
                continue
            overrides[parameter] = expert_setting_input(parameter, definition, defaults[parameter])

    st.divider()
    st.caption(f"Web interface {APP_VERSION} · screening engine {VERSION}")
    st.caption("Uploaded data are processed in a temporary working directory. Deployment logging and backups remain the host administrator's responsibility.")

st.title("Equine Televet RR screening")
st.markdown(
    "<div class='screening-banner'><strong>Screening only:</strong> this tool does not diagnose atrial fibrillation. "
    "RED and YELLOW results are timestamps for review in the original Televet ECG.</div>",
    unsafe_allow_html=True,
)
st.write("Upload the original Televet RR text export. The app reconstructs time across midnight, assesses QC, AV-block-like intervals and pacing-like periods, and lists sustained irregular intervals for manual ECG review.")

uploaded = st.file_uploader(
    "Drag the Televet RR TXT file here",
    type=["txt", "csv", "tsv"],
    accept_multiple_files=False,
    help="Prefer the unmodified TXT export because it may contain Televet error-code rows that are absent from Excel.",
)

if uploaded is not None:
    st.caption(f"Selected: {uploaded.name} · {uploaded.size / (1024 * 1024):.2f} MB")
    upload_identity = (uploaded.name, uploaded.size)
    if st.session_state.get("upload_identity") not in (None, upload_identity):
        st.session_state.pop("result", None)
        st.session_state.pop("manual_review_editor", None)
    st.session_state["upload_identity"] = upload_identity

left, right = st.columns([1, 5])
run_clicked = left.button("Analyse recording", type="primary", disabled=uploaded is None, width="stretch")
if right.button("Clear results", disabled="result" not in st.session_state):
    st.session_state.pop("result", None)
    st.rerun()

if run_clicked and uploaded is not None:
    try:
        with st.spinner("Analysing RR intervals. Long recordings may take a minute…"):
            st.session_state["result"] = run_uploaded_analysis(
                uploaded.getvalue(), uploaded.name, overrides, horse_name=horse_name
            )
    except Exception as exc:
        st.error(f"The recording could not be analysed: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())

result = st.session_state.get("result")
if result:
    summary = result["summary"]
    episodes = result["episodes"]

    st.divider()
    st.subheader("Screening result")
    st.caption(
        f"Analysed file: {result['metadata']['original_filename']} · "
        f"processed {result['metadata']['processed_utc'][:19].replace('T', ' ')} UTC · "
        "click Analyse recording again after changing settings."
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Recording duration", duration_label(summary.get("Recording_duration_s")))
    c2.metric("RED", int(summary.get("RED_candidates", 0)))
    c3.metric("YELLOW", int(summary.get("YELLOW_candidates", 0)))
    c4.metric("Longest flag", duration_label(summary.get("Longest_suspected_AF_episode_s", 0)))
    c5.metric("Likely pacing periods", int(summary.get("Likely_pacing_bursts", 0)))

    if episodes.empty:
        st.success(summary.get("Conclusion", "No candidate met the configured criteria."))
    else:
        st.warning(f"{len(episodes)} interval(s) require ECG review. This count is not an AF episode count.")

    result_tab, plot_tab, qc_tab, download_tab, about_tab = st.tabs(
        ["Episodes", "Diagnostic plots", "Quality control", "Downloads", "About"]
    )

    with result_tab:
        if episodes.empty:
            st.info("No episode met the configured minimum duration and screening rules.")
        else:
            priorities = st.multiselect("Show priority", ["RED", "YELLOW", "GREEN"], default=["RED", "YELLOW"])
            display = episodes[episodes["Colour"].isin(priorities)].copy()
            columns = [
                "Episode_ID", "Start_date_time", "End_date_time", "Duration_sec", "Detection_mode", "Colour",
                "Mean_AF_score", "RMSSD_ms", "Normalised_RMSSD", "RR_CV", "AVB_score",
                "Artefact_fraction", "Vendor_nondefault_fraction", "Burst_related", "Seconds_after_burst", "Reason_for_flag",
            ]
            display = display[[column for column in columns if column in display.columns]]
            st.dataframe(display.style.apply(episode_style, axis=1), hide_index=True, width="stretch", height=520)

            st.markdown("#### Manual review worksheet")
            review = episodes.copy()
            review["Reviewed"] = False
            if "Final_manual_classification" not in review:
                review["Final_manual_classification"] = ""
            if "Notes" not in review:
                review["Notes"] = ""
            review_columns = ["Episode_ID", "Start_date_time", "End_date_time", "Colour", "Reviewed", "Final_manual_classification", "Notes"]
            edited = st.data_editor(
                review[review_columns], hide_index=True, width="stretch", num_rows="fixed",
                disabled=["Episode_ID", "Start_date_time", "End_date_time", "Colour"],
                column_config={
                    "Reviewed": st.column_config.CheckboxColumn("Reviewed"),
                    "Final_manual_classification": st.column_config.SelectboxColumn(
                        "Manual classification", options=["", "SR", "SR+AVB", "AF", "artefact", "pacing", "other"]
                    ),
                },
                key="manual_review_editor",
            )
            reviewed_export = episodes.copy()
            edited_by_id = edited.set_index("Episode_ID")
            reviewed_export["Reviewed"] = reviewed_export["Episode_ID"].map(edited_by_id["Reviewed"])
            reviewed_export["Final_manual_classification"] = reviewed_export["Episode_ID"].map(edited_by_id["Final_manual_classification"])
            reviewed_export["Notes"] = reviewed_export["Episode_ID"].map(edited_by_id["Notes"])
            st.download_button(
                "Download reviewed episode table",
                reviewed_export.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{result['download_stem']}_manual_review.csv",
                mime="text/csv",
            )

    with plot_tab:
        if not result["plots"]:
            st.info("No diagnostic plot was generated for this recording.")
        else:
            labels = {
                "stable_sinus": "Stable sinus example",
                "sinus_with_avb": "Sinus rhythm with AV-block-like interval",
                "suspected_artefact": "QC/artefact example",
                "likely_burst_pacing": "Likely pacing example",
                "top_irregular_candidate": "Highest-priority irregular candidate",
            }
            for name, image_bytes in result["plots"].items():
                st.markdown(f"#### {labels.get(name, name.replace('_', ' ').title())}")
                st.image(image_bytes, width="stretch")

    with qc_tab:
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("RR rows", int(summary.get("RR_rows", 0)))
        q2.metric("Televet error rows", int(summary.get("Televet_error_rows", 0)))
        q3.metric("Timestamp/RR mismatches", int(summary.get("Timestamp_RR_mismatches", 0)))
        q4.metric("Major dropouts", int(summary.get("Major_dropout_periods", 0)))
        st.caption("Televet error rows are retained as QC evidence and are not interpreted as physiological RR intervals.")
        if not result["dropouts"].empty:
            st.markdown("#### Major dropout periods")
            st.dataframe(result["dropouts"], hide_index=True, width="stretch")
        if not result["bursts"].empty:
            st.markdown("#### Likely pacing periods")
            st.dataframe(result["bursts"], hide_index=True, width="stretch", height=360)

    with download_tab:
        st.write("The complete ZIP contains raw parsed records, beat-level QC, all rolling windows, episode tables, settings, plots and a portable HTML report.")
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "Download episode table",
            result["episodes_csv"],
            file_name=f"{result['download_stem']}_episodes.csv",
            mime="text/csv",
            width="stretch",
        )
        d2.download_button(
            "Download HTML report",
            result["html_report"],
            file_name=f"{result['download_stem']}_screening_report.html",
            mime="text/html",
            width="stretch",
        )
        d3.download_button(
            "Download complete analysis ZIP",
            result["archive"],
            file_name=f"{result['download_stem']}_analysis_v{APP_VERSION}.zip",
            mime="application/zip",
            width="stretch",
        )
        st.info("CSV files open directly in Excel. A server-generated formatted XLSX is not included in this web prototype; the ZIP is the complete reproducibility record.")

    with about_tab:
        st.markdown(
            """
This is an interpretable RR-based screening workflow for equine recordings. It combines several variability measures and separately assesses AV-block-like intervals, likely pacing and QC artefact. It deliberately avoids black-box machine learning.

Version 0.2 adds a sustained-context screen for long rhythm changes. Non-default Televet beat codes are proprietary and are never interpreted as AF by themselves; they can only support a long candidate when independent RR irregularity is sustained and core artefact/pacing burden is low.

Important limitations:

- RR intervals cannot establish AF; ECG morphology and atrial activity remain decisive.
- Thresholds are heuristic and have not been clinically validated.
- Equine sinus arrhythmia, ectopy, second-degree AV block, pacing transitions and artefact may imitate AF-like variability.
- Calito was manually judged to have no AF, despite producing multiple screening flags. That recording is therefore a useful negative example.
"""
        )
