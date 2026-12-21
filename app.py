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

st.components.v1.html("""
<div class="sentinel-hero">
  <div class="hero-grid">
    <div class="shield-wrap"><div class="shield">⬡<span>✓</span></div><div class="orbit orbit-a"></div><div class="orbit orbit-b"></div></div>
    <div class="hero-copy"><div class="eyebrow"><i></i> SENTINELAI // DEFENSE GRID ONLINE</div><h2>Threats don't <em>hide</em> here.</h2><p>AI-assisted network intelligence · Host telemetry · Real-time visual monitoring</p><div class="hero-tags"><b>● ENGINE ACTIVE</b><b>● SENSOR READY</b><b>● ANALYTICS LIVE</b></div></div>
    <div class="globe-panel"><canvas id="sentinel-globe" aria-label="Animated network globe"></canvas><div class="globe-label">GLOBAL NETWORK MAP <small>SIMULATED VISUALIZATION</small></div></div>
  </div>
  <div class="terminal"><div class="terminal-head"><span>●</span><span>●</span><span>●</span><label>sentinel@security-core:~</label><b>LIVE FEED</b></div><div id="sentinel-log" class="terminal-body" aria-live="polite"></div></div>
</div>
<style>
.sentinel-hero{font-family:Inter,system-ui,sans-serif;color:#e5f2ff;background:radial-gradient(ellipse at 75% 15%,#12345a 0%,#0b1629 38%,#080f1c 100%);border:1px solid #1c4260;border-radius:18px;padding:22px;margin:8px 0 25px;overflow:hidden;position:relative}
.sentinel-hero:before{content:"";position:absolute;inset:0;background-image:linear-gradient(#2b63801a 1px,transparent 1px),linear-gradient(90deg,#2b63801a 1px,transparent 1px);background-size:28px 28px;pointer-events:none}
.hero-grid{position:relative;display:grid;grid-template-columns:145px minmax(220px,1fr) 210px;gap:22px;align-items:center;min-height:190px}
.shield-wrap{height:155px;display:grid;place-items:center;position:relative;perspective:500px}
.shield{width:88px;height:105px;display:grid;place-items:center;position:relative;font-size:76px;color:#49d9ff;text-shadow:0 0 18px #20baff;transform:rotateY(-18deg);animation:shieldFloat 4s ease-in-out infinite}
.shield span{position:absolute;font-size:29px;color:#b6fff1;text-shadow:0 0 15px #28ffc5}
.orbit{position:absolute;border:1px solid #39c9ff70;border-radius:50%;width:130px;height:48px;transform:rotate(-28deg);animation:orbit 7s linear infinite}
.orbit-b{transform:rotate(55deg);width:145px;height:55px;animation-direction:reverse;border-color:#25f2b56b}
.eyebrow{font-size:10px;letter-spacing:2px;color:#62e8ff;font-weight:800}.eyebrow i{display:inline-block;width:7px;height:7px;background:#32f0a4;border-radius:50%;box-shadow:0 0 12px #32f0a4;margin-right:8px;animation:pulse 1.3s infinite}
.hero-copy h2{font-size:clamp(25px,4vw,40px);line-height:1.08;margin:12px 0 8px;color:#f0f8ff;font-weight:850}.hero-copy h2 em{font-style:normal;color:#47d8ff;text-shadow:0 0 22px #0aa7e8}.hero-copy p{color:#9bb8d0;font-size:12px;margin:0 0 18px}
.hero-tags{display:flex;gap:7px;flex-wrap:wrap}.hero-tags b{font-size:8px;letter-spacing:.8px;color:#7cf5c1;border:1px solid #278d7770;background:#0b3b354f;border-radius:20px;padding:6px 8px}
.globe-panel{height:175px;position:relative;min-width:0}.globe-panel canvas{width:100%;height:100%;display:block}.globe-label{position:absolute;bottom:0;left:0;right:0;text-align:center;font-size:8px;letter-spacing:1.5px;color:#8bcce9}.globe-label small{display:block;color:#557d98;font-size:7px;margin-top:3px}
.terminal{position:relative;margin-top:15px;border:1px solid #204660;border-radius:9px;background:#050b13d9;overflow:hidden}.terminal-head{height:29px;display:flex;align-items:center;gap:6px;padding:0 10px;background:#10243a;border-bottom:1px solid #204660}.terminal-head>span{font-size:9px;color:#4f91a8}.terminal-head label{font:10px ui-monospace,monospace;color:#8caec2;margin-left:8px}.terminal-head b{margin-left:auto;font:8px ui-monospace,monospace;color:#40e6a5;letter-spacing:1px}.terminal-body{height:78px;padding:9px 12px;overflow:hidden;font:10px/1.7 ui-monospace,monospace;color:#8bd9c0}.terminal-body div{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.terminal-body span{color:#48baff;margin-right:7px}.terminal-body strong{color:#ffca72;font-weight:600}
@keyframes shieldFloat{50%{transform:translateY(-7px) rotateY(18deg)}}@keyframes orbit{to{transform:rotate(332deg)}}@keyframes pulse{50%{opacity:.35;box-shadow:0 0 2px #32f0a4}}
@media(max-width:650px){.hero-grid{grid-template-columns:90px 1fr;gap:12px}.shield-wrap{transform:scale(.75)}.globe-panel{grid-column:1/-1;height:135px}.hero-copy p{font-size:11px}.hero-tags b{font-size:7px}}
@media(prefers-reduced-motion:reduce){.shield,.orbit,.eyebrow i{animation:none}}
</style>
<script>
(function(){
 const canvas=document.getElementById('sentinel-globe'),ctx=canvas.getContext('2d'),log=document.getElementById('sentinel-log');
 if(!canvas||!ctx||!log)return;
 const lines=['[MODEL] Isolation Forest inference engine initialized','[NETWORK] Traffic telemetry stream synchronized','[GUARD] Host-log signature rules loaded','[SCAN] Inspecting connection behavior','[AI] Anomaly scoring pipeline ready','[STATUS] Defensive monitoring interface active','[ALERT] Simulated suspicious flow isolated for review'];
 let li=0;function addLine(){const d=document.createElement('div');d.innerHTML='<span>›</span>'+lines[li%lines.length].replace('ALERT','<strong>ALERT</strong>');log.appendChild(d);while(log.children.length>4)log.removeChild(log.firstChild);li++}for(let i=0;i<4;i++)addLine();setInterval(addLine,1900);
 let w=0,h=0,angle=0,raf=0;function resize(){const r=canvas.getBoundingClientRect();w=Math.max(1,r.width);h=Math.max(1,r.height);const d=Math.min(devicePixelRatio||1,2);canvas.width=w*d;canvas.height=h*d;ctx.setTransform(d,0,0,d,0,0)}
 resize();if('ResizeObserver'in window)new ResizeObserver(resize).observe(canvas);
 function draw(){ctx.clearRect(0,0,w,h);const cx=w/2,cy=h/2-2,R=Math.min(w,h)*.39;const pts=[];
 for(let lat=-60;lat<=60;lat+=30)for(let lon=0;lon<360;lon+=20){const a=lat*Math.PI/180,b=(lon+angle)*Math.PI/180;const x=cx+R*Math.cos(a)*Math.sin(b),y=cy+R*Math.sin(a),z=Math.cos(a)*Math.cos(b);pts.push({x,y,z})}
 ctx.strokeStyle='rgba(57,204,255,.23)';ctx.lineWidth=.6;
 for(let j=0;j<pts.length;j++){const p=pts[j];if(p.z<-.1)continue;for(let k=j+1;k<pts.length;k++){const q=pts[k];if(q.z<-.1)continue;const dx=p.x-q.x,dy=p.y-q.y;if(dx*dx+dy*dy<=(R*.42)**2){ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke()}}}
 ctx.beginPath();ctx.arc(cx,cy,R,0,Math.PI*2);ctx.strokeStyle='rgba(58,204,255,.65)';ctx.lineWidth=1.2;ctx.stroke();
 pts.forEach((p,i)=>{if(p.z>.1&&i%3===0){ctx.beginPath();ctx.arc(p.x,p.y,p.z>0.7?2:1,0,Math.PI*2);ctx.fillStyle=p.z>.7?'#9df8ff':'#37bde8';ctx.fill()}});
 ctx.beginPath();ctx.ellipse(cx,cy,R*1.28,R*.32,-.35,0,Math.PI*2);ctx.strokeStyle='rgba(48,232,181,.65)';ctx.stroke();
 angle+=.35;if(!window.matchMedia('(prefers-reduced-motion: reduce)').matches)raf=requestAnimationFrame(draw);else{angle=0}
 }
 draw();window.addEventListener('pagehide',()=>cancelAnimationFrame(raf),{once:true});
})();
</script>
""", height=330, scrolling=False)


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
