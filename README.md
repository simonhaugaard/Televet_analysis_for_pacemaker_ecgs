# Televet RR screening — Streamlit app

Version: **0.2.0-screening / 0.3.0 web interface**

This app turns an original Televet RR TXT export into a short list of timestamps for manual ECG review. It is a screening and review-prioritisation tool, not an AF diagnostic system.

The detector has two transparent layers: 30-second rolling windows for short candidates and a 10-minute sustained-context layer for long rhythm changes. The latter prevents hours-long irregular rhythms from being fragmented into isolated seconds. Proprietary non-default Televet beat codes are retained as ambiguous supporting evidence; they never create a candidate without independent sustained RR irregularity and low core artefact/pacing burden.

## User workflow

1. Open the app in a browser.
2. Drag in the unmodified Televet TXT file.
3. Enter the horse/recording name and optional recording date.
4. Keep the default settings unless a documented validation protocol specifies otherwise.
5. Click **Analyse recording**.
6. Review RED first, then YELLOW, in the original Televet ECG.
7. Download the episode CSV, portable HTML report, or complete audit ZIP.

The app processes each upload in a temporary working directory. A host can still maintain access logs, temporary disk snapshots or backups, so deployment must follow the host organisation's research-data policy.

## Run locally on Windows

Python 3 must be installed and allowed by local IT policy.

1. Copy this project folder to the Windows computer.
2. Double-click `run_windows.bat`.
3. The first run creates `.venv` and installs the packages in `requirements.txt`.
4. The browser opens automatically. Later starts reuse the same environment.

On a managed KU computer, package installation may be blocked. In that case, do not bypass the restriction; request KU IT assistance or use an internally hosted version.

## Run locally on macOS/Linux

```bash
chmod +x run_mac.command
./run_mac.command
```

Or manually:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Container deployment

The included `Dockerfile` runs the app on port 8501:

```bash
docker build -t televet-rr-screen .
docker run --rm -p 8501:8501 televet-rr-screen
```

For KU deployment, add authentication and HTTPS in the approved reverse proxy/platform. Do not expose the raw Streamlit port directly to the public internet. Confirm logging, temporary storage, backups, retention and deletion behaviour with the hosting administrator.

## Outputs

- colour-coded episode table in the browser;
- editable manual-review worksheet and CSV;
- Excel-readable episode CSV;
- self-contained HTML summary;
- complete ZIP with raw parsing, beat-level QC, rolling windows, settings, episodes and plots.

This prototype deliberately does not generate the previous formatted XLSX workbook on the server. The XLSX builder depended on a separate Node runtime. The CSV files open in Excel, while the ZIP preserves the complete audit trail.

## Test

```bash
python tests/test_engine_regression.py
python -m unittest tests/test_app_utils.py
```

## Scientific limitation

Calito contained no AF but generated multiple RED/YELLOW screening flags. The interface therefore consistently uses “review priority” and “flagged interval,” never confirmed AF. Threshold changes must be evaluated with manually labelled recordings from multiple horses.
