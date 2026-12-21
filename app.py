import re
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="SentinelAI | Hybrid IDS", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.main {background-color:#0b1220}
[data-testid="stMetric"] {background:linear-gradient(135deg,#17243a,#101a2b);padding:15px;border:1px solid #26364d;border-radius:12px}
.block-container {padding-top:1.5rem}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ SentinelAI — AI-Powered Hybrid Intrusion Detection")
st.caption("Network anomaly detection + host-log threat indicators | Portfolio MVP")

HOST_PATTERNS = {
    "authentication_failure": (r"failed password|authentication failure|login failed|invalid user", 25, "Medium"),
    "privilege_escalation": (r"sudo|privilege escalation|administrator", 20, "High"),
    "suspicious_command": (r" powershell.*-enc|cmd\.exe|/dev/tcp|nc -e|netcat", 35, "High"),
    "malware_indicator": (r" ransomware| trojan| malware| virus detected", 50, "Critical"),
    "account_lockout": (r"account locked|too many attempts|lockout", 25, "Medium"),
    "port_scan_indicator": (r"port scan|nmap|masscan", 30, "High"),
}

def demo_network_data(n=600, seed=7):
    rng = np.random.default_rng(seed)
    normal = pd.DataFrame({
        "duration": rng.exponential(2.0, n),
        "src_bytes": rng.lognormal(7.0, 0.7, n),
        "dst_bytes": rng.lognormal(7.2, 0.8, n),
        "packet_count": rng.poisson(35, n) + 1,
        "failed_logins": rng.poisson(0.15, n),
        "connection_rate": rng.gamma(2.0, 4.0, n),
        "destination_port": rng.choice([22, 53, 80, 443, 8080], n, p=[.08,.12,.25,.45,.10]),
    })
    k = max(12, n // 20)
    attack = pd.DataFrame({
        "duration": rng.uniform(0, .2, k),
        "src_bytes": rng.lognormal(10.5, 0.8, k),
        "dst_bytes": rng.lognormal(4.5, 0.7, k),
        "packet_count": rng.integers(150, 1500, k),
        "failed_logins": rng.integers(5, 30, k),
        "connection_rate": rng.uniform(50, 300, k),
        "destination_port": rng.choice([21, 22, 23, 445, 3389, 4444], k),
    })
    df = pd.concat([normal, attack], ignore_index=True)
    df["source"] = [f"10.0.{i%20}.{i%240+1}" for i in range(len(df))]
    df["destination"] = [f"192.168.{i%10}.{i%200+1}" for i in range(len(df))]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)

def numeric_features(df):
    candidates = df.drop(columns=[c for c in df.columns if df[c].dtype == "object"], errors="ignore")
    if candidates.empty:
        candidates = df.apply(pd.to_numeric, errors="coerce")
    candidates = candidates.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    return candidates.loc[:, candidates.notna().any()]

def detect_network(df, contamination):
    features = numeric_features(df)
    if features.shape[1] == 0 or len(features) < 10:
        raise ValueError("At least 10 rows and one numeric network feature are required.")
    x = SimpleImputer(strategy="median").fit_transform(features)
    x_scaled = StandardScaler().fit_transform(x)
    model = IsolationForest(n_estimators=180, contamination=contamination, random_state=42)
    labels = model.fit_predict(x_scaled)
    scores = -model.decision_function(x_scaled)
    result = df.copy()
    result["anomaly_score"] = scores
    result["network_anomaly"] = labels == -1
    result["network_status"] = np.where(labels == -1, "Suspicious", "Normal")
    return result, features.columns.tolist()

def detect_host_logs(df):
    text_col = df.columns[0]
    records = []
    for idx, value in df[text_col].fillna("").astype(str).items():
        hits, score, severity = [], 0, "Low"
        for name, (pattern, weight, level) in HOST_PATTERNS.items():
            if re.search(pattern, value, flags=re.I):
                hits.append(name)
                score += weight
                if ["Critical", "High", "Medium", "Low"].index(level) < ["Critical", "High", "Medium", "Low"].index(severity):
                    severity = level
        records.append({"row": idx + 1, "log_message": value, "host_score": min(score, 100),
                        "host_indicators": ", ".join(hits), "host_status": "Suspicious" if hits else "Normal",
                        "severity": severity if hits else "Info"})
    return pd.DataFrame(records)

def add_network_rules(result):
    out = result.copy()
    rules = []
    for _, row in out.iterrows():
        hits = []
        for col in out.columns:
            key = col.lower().replace(" ", "_")
            try:
                num = float(row[col])
            except (TypeError, ValueError):
                continue
            if any(s in key for s in ["failed_login", "login_fail"]) and num >= 5:
                hits.append("Repeated login failures")
            if any(s in key for s in ["connection_rate", "flow_rate", "packets_per_second"]) and num >= 100:
                hits.append("High connection rate")
            if "destination_port" in key and int(num) in [23, 445, 3389, 4444, 5555]:
                hits.append("Sensitive/unusual destination port")
            if any(s in key for s in ["syn_count", "syn_packets"]) and num >= 100:
                hits.append("Possible SYN flood")
        rules.append(", ".join(dict.fromkeys(hits)))
    out["rule_indicators"] = rules
    out["rule_alert"] = out["rule_indicators"].ne("")
    out["final_status"] = np.where(out["network_anomaly"] | out["rule_alert"], "Suspicious", "Normal")
    return out

with st.sidebar:
    st.header("⚙️ Detection settings")
    mode = st.radio("Analysis mode", ["Demo data", "Upload network CSV", "Upload host logs", "Network + host logs"])
    contamination = st.slider("Expected network anomaly fraction", 0.01, 0.20, 0.05, 0.01)
    st.divider()
    st.caption("This is a defensive analytics prototype. It does not block traffic or modify systems.")

network_df = None
host_df = None

if mode == "Demo data":
    network_df = demo_network_data()
elif mode in ["Upload network CSV", "Network + host logs"]:
    file = st.file_uploader("Upload network-flow CSV", type=["csv"], key="network")
    if file:
        network_df = pd.read_csv(file)

if mode in ["Upload host logs", "Network + host logs"]:
    file = st.file_uploader("Upload host log CSV or text file", type=["csv", "txt", "log"], key="host")
    if file:
        if file.name.lower().endswith(".csv"):
            host_df = pd.read_csv(file)
        else:
            host_df = pd.DataFrame({"log_message": file.getvalue().decode("utf-8", errors="replace").splitlines()})

network_result = None
host_result = None
if network_df is not None:
    try:
        network_result, used_features = detect_network(network_df, contamination)
        network_result = add_network_rules(network_result)
    except Exception as exc:
        st.error(f"Network analysis could not run: {exc}")

if host_df is not None and not host_df.empty:
    host_result = detect_host_logs(host_df)

if network_result is not None:
    total = len(network_result)
    flagged = int((network_result["final_status"] == "Suspicious").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Network records", f"{total:,}")
    c2.metric("Suspicious records", f"{flagged:,}")
    c3.metric("Normal records", f"{total-flagged:,}")
    c4.metric("Threat rate", f"{flagged/total:.1%}" if total else "0%")
    st.subheader("Network traffic analysis")
    left, right = st.columns([1.2, 1])
    with left:
        fig = px.scatter(network_result.reset_index(), x="index", y="anomaly_score", color="final_status",
                         title="Anomaly score by traffic record", labels={"index":"Record","anomaly_score":"Anomaly score"})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        counts = network_result["final_status"].value_counts().rename_axis("Status").reset_index(name="Records")
        st.plotly_chart(px.pie(counts, names="Status", values="Records", hole=.55, title="Traffic classification"),
                        use_container_width=True)
    st.caption("Numeric features used: " + ", ".join(used_features))
    st.subheader("Network detection results")
    st.dataframe(network_result, use_container_width=True, height=350)
    st.download_button("⬇️ Download network report", network_result.to_csv(index=False).encode("utf-8"),
                       "network_detection_report.csv", "text/csv")

if host_result is not None:
    st.subheader("Host log analysis")
    flagged_host = int((host_result["host_status"] == "Suspicious").sum())
    a, b, c = st.columns(3)
    a.metric("Log entries", len(host_result))
    b.metric("Suspicious entries", flagged_host)
    c.metric("Host alert rate", f"{flagged_host/len(host_result):.1%}" if len(host_result) else "0%")
    st.dataframe(host_result, use_container_width=True, height=300)
    st.download_button("⬇️ Download host report", host_result.to_csv(index=False).encode("utf-8"),
                       "host_detection_report.csv", "text/csv")

if network_result is None and host_result is None:
    st.info("Choose a mode in the sidebar and load data to begin. Demo data is selected by default.")

st.divider()
st.markdown("""
**How detection works**
- **Network:** Isolation Forest learns the traffic profile in the uploaded sample and flags outliers.
- **Network rules:** Transparent heuristics highlight repeated login failures, high connection rates, and selected unusual ports when those fields exist.
- **Host:** Keyword/pattern rules flag authentication failures, suspicious commands, malware indicators, and possible privilege escalation.

**Important limitations:** This MVP is not a production IDS, does not capture packets, and does not automatically prevent attacks. Isolation Forest is fitted to the current upload, so its results are relative to that dataset. Validate against labelled data, tune thresholds, and add authenticated ingestion, drift monitoring, and alert delivery before operational use.
""")
