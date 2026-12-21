# SentinelAI — AI-Powered Hybrid Intrusion Detection System

A Streamlit portfolio MVP combining network-flow anomaly detection, transparent network heuristics, and host-log pattern detection.

## Features
- Isolation Forest anomaly detection on numeric network-flow columns.
- Heuristic indicators for repeated login failures, high connection rates, selected unusual ports, and SYN-volume indicators.
- Host-log pattern checks for authentication failures, suspicious commands, malware keywords, port-scan indicators, and privilege escalation.
- Demo network dataset, interactive dashboard, and downloadable CSV reports.

## Run locally
```bash
python -m venv .venv
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app**, select this repository, branch `main`, and main file `app.py`.
3. Deploy. The app uses no secrets or external services.

## Input formats
### Network CSV
Upload a CSV with at least 10 rows and at least one numeric feature. Common useful columns include `duration`, `src_bytes`, `dst_bytes`, `packet_count`, `failed_logins`, `connection_rate`, `destination_port`, `flow_duration`, `tot_fwd_pkts`, `tot_bwd_pkts`, and `flow_byts_s`.

The detector uses numeric columns automatically. Rules activate only when relevant column names are present.

### Host logs
Upload `.txt` or `.log` files (one log entry per line), or a CSV whose first column contains log messages.

## Security and model notes
This is a defensive prototype, not a production network sensor. It does not sniff packets, block traffic, quarantine files, or guarantee detection. Isolation Forest is fitted to the current upload, so anomalies are relative to that sample. Pattern rules are illustrative and can produce false positives or negatives. For a serious evaluation, train and validate with labelled datasets such as CIC-IDS2017 or CSE-CIC-IDS2018, split by time or host to reduce leakage, report precision, recall, F1 and false-positive rate, and calibrate thresholds. Do not upload sensitive production logs to a public demo without authorization and data minimization.
