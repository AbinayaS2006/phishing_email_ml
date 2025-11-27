# app.py
"""
Phishing Detector Dashboard (Streamlit)
Place this file in your project root (phishing_email_ml/) and run:
    pip install streamlit seaborn matplotlib plotly pandas joblib
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import joblib
import os
import io
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import numpy as np
from datetime import datetime
from whatsapp_alert import send_whatsapp_alert

st.set_page_config(
    page_title="Phishing Detector Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- Paths / Constants ----------------
MODEL_PATH = "model/phishing_pipeline.pkl"
ALERT_LOG = "alerts.csv"
DATA_PATH = "data.csv"

# ---------------- Helpers & Caching ----------------
@st.cache_resource
def load_pipeline():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

@st.cache_data(ttl=60)
def load_alerts_df():
    if not os.path.exists(ALERT_LOG):
        return pd.DataFrame(columns=["timestamp","sender","subject","snippet","reason","ml_prob"])
    df = pd.read_csv(ALERT_LOG, parse_dates=["timestamp"])
    return df

@st.cache_data(ttl=360)
def load_data_df():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

def safe_predict(pipeline, text):
    if pipeline is None:
        return None, None
    pred = pipeline.predict([text])[0]
    prob = pipeline.predict_proba([text])[0].max() if hasattr(pipeline, "predict_proba") else None
    return ("Phishing" if pred==1 else "Legitimate"), float(prob) if prob is not None else None

def top_features(pipeline, top_n=10):
    try:
        vec = pipeline.named_steps["tfidf"]
        clf = pipeline.named_steps["clf"]
        feat = vec.get_feature_names_out()
        coefs = clf.coef_[0]
        top_pos = np.argsort(coefs)[-top_n:][::-1]
        top_neg = np.argsort(coefs)[:top_n]
        return [feat[i] for i in top_pos], [feat[i] for i in top_neg], coefs[top_pos], coefs[top_neg]
    except Exception:
        return [], [], None, None

# ---------------- Sidebar ----------------
st.sidebar.title("Controls")
pipeline = load_pipeline()
alerts_df = load_alerts_df()
data_df = load_data_df()

st.sidebar.markdown("**Model**")
st.sidebar.write("Loaded" if pipeline is not None else "Not found")
st.sidebar.markdown("---")

check_interval = st.sidebar.number_input("Monitor check interval (s)", value=60, min_value=10, step=5)
ml_threshold = st.sidebar.slider("ML alert threshold (prob)", 0.0, 1.0, 0.6, 0.05)

st.sidebar.markdown("---")
st.sidebar.header("Quick actions")
if st.sidebar.button("Reload alerts & model"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.experimental_rerun()

# ---------------- Header ----------------
st.title("📧 Phishing Detector — Live Dashboard")
st.markdown("Monitor, inspect and test the phishing detection system. Alerts are logged to `alerts.csv` by the monitor.")

# ---------------- Top-row KPIs ----------------
col1, col2, col3, col4 = st.columns(4)
total_alerts = len(alerts_df)
unique_senders = alerts_df["sender"].nunique() if total_alerts>0 else 0
last_alert_time = alerts_df["timestamp"].max() if total_alerts>0 else None
col1.metric("Total Alerts", total_alerts)
col2.metric("Unique Senders", unique_senders)
col3.metric("Model Loaded", "Yes" if pipeline is not None else "No")
col4.metric("Last Alert", last_alert_time.strftime("%Y-%m-%d %H:%M:%S") if last_alert_time is not None else "—")

st.markdown("---")

# ---------------- Left: Alerts & Stats ----------------
left, right = st.columns([2,1])

with left:
    st.subheader("Recent Alerts (most recent first)")
    if total_alerts == 0:
        st.info("No alerts yet. The monitor will populate alerts.csv on detections.")
    else:
        df_show = alerts_df.sort_values("timestamp", ascending=False).reset_index(drop=True)
        # Search/filter controls
        q_sender = st.text_input("Filter by sender (substring)", "")
        q_subject = st.text_input("Filter by subject (substring)", "")
        if q_sender:
            df_show = df_show[df_show["sender"].str.contains(q_sender, case=False, na=False)]
        if q_subject:
            df_show = df_show[df_show["subject"].str.contains(q_subject, case=False, na=False)]

        # paginated display (simple)
        rows_to_show = st.number_input("Rows to show", 5, 100, 20)
        st.dataframe(df_show.head(rows_to_show), use_container_width=True)

        # Show expanded details for selected row
        if not df_show.empty:
            sel = st.selectbox("Open alert details (select index)", df_show.index[:rows_to_show])
            row = df_show.loc[sel]
            st.markdown("**Alert details**")
            st.write("Timestamp:", row["timestamp"])
            st.write("Sender:", row["sender"])
            st.write("Subject:", row["subject"])
            st.write("Reason:", row["reason"])
            st.write("ML Probability:", row["ml_prob"])
            st.code(row["snippet"])

    st.markdown("---")
    st.subheader("Manual Prediction / Test")
    input_text = st.text_area("Paste email body or subject+body here to test:", height=200)
    predict_btn = st.button("Predict")
    if predict_btn:
        if not input_text.strip():
            st.warning("Please paste some text.")
        else:
            label, prob = safe_predict(pipeline, input_text)
            if label is None:
                st.error("Model not loaded. Train and save pipeline at model/phishing_pipeline.pkl")
            else:
                st.success(f"Prediction: {label}")
                if prob is not None:
                    st.info(f"Confidence: {prob:.3f}")
            # show top features
            pos, neg, pos_coefs, neg_coefs = top_features(pipeline, top_n=8)
            if pos:
                st.write("Top positive features (increase phishing score):")
                st.write(pos[:8])
            if neg:
                st.write("Top negative features (decrease phishing score):")
                st.write(neg[:8])

    st.markdown("---")
    st.subheader("Download Alerts CSV")
    if total_alerts > 0:
        to_download = df_show.to_csv(index=False).encode("utf-8")
        st.download_button("Download filtered alerts CSV", to_download, "alerts_filtered.csv", "text/csv")
    else:
        st.info("No alerts to download yet.")

with right:
    st.subheader("Alert Visualizations")
    if total_alerts == 0:
        st.info("No alerts to visualize yet.")
    else:
        # Time series
        df_ts = alerts_df.copy()
        df_ts["ts_date"] = pd.to_datetime(df_ts["timestamp"]).dt.floor("min")
        ts_counts = df_ts.set_index("ts_date").resample("1T").size().rename("count").reset_index()
        fig = px.line(ts_counts, x="ts_date", y="count", title="Alerts per minute")
        st.plotly_chart(fig, use_container_width=True)

        # Pie chart reasons
        reason_counts = alerts_df["reason"].value_counts().reset_index()
        reason_counts.columns = ["reason","count"]
        fig2 = px.pie(reason_counts, names="reason", values="count", title="Alerts by reason")
        st.plotly_chart(fig2, use_container_width=True)

        # Top senders
        send_counts = alerts_df["sender"].value_counts().reset_index().rename(columns={"index":"sender","sender":"count"})
        st.write("Top senders (most alerts):")
        st.dataframe(send_counts.head(10))

        # ML prob distribution
        if "ml_prob" in alerts_df.columns:
            fig3 = px.histogram(alerts_df, x="ml_prob", nbins=20, title="ML probability distribution")
            st.plotly_chart(fig3, use_container_width=True)

    st.markdown("---")
    st.subheader("Training Data & Confusion Matrix")
    if data_df is None:
        st.info("No training data (data.csv) found")
    else:
        st.write("Training dataset sample:")
        st.dataframe(data_df.head(10))

        # Compute simple confusion matrix using current pipeline if labels present
        try:
            df_clean = data_df.dropna(subset=["label","text"]).copy()
            df_clean["label_bin"] = df_clean["label"].apply(lambda v: 1 if str(v).lower().strip()=="phishing" else 0)
            # apply pipeline if available
            if pipeline is not None:
                preds = pipeline.predict(df_clean["text"].astype(str).tolist())
                from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
                cm = confusion_matrix(df_clean["label_bin"], preds)
                acc = accuracy_score(df_clean["label_bin"], preds)
                st.write(f"Train-set accuracy (approx): {acc:.3f}")
                fig_cm, ax = plt.subplots(figsize=(4,3))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig_cm)
                # verbose classification report hidden behind expander
                with st.expander("Classification report (train data)"):
                    st.text(classification_report(df_clean["label_bin"], preds))
        except Exception as e:
            st.warning("Unable to compute confusion matrix: " + str(e))

st.markdown("---")
st.subheader("Quick Test: Send Test WhatsApp (uses whatsapp_alert.py)")
test_sender = st.text_input("Test sender (for WhatsApp body)", value="test@sender")
test_subject = st.text_input("Test subject", value="Test phishing alert")
test_snippet = st.text_area("Test snippet", value="This is a test alert from the phishing detector.", height=120)
if st.button("Send test WhatsApp"):
    ok = send_whatsapp_alert(test_sender, test_subject, test_snippet)
    if ok:
        st.success("Test WhatsApp sent (or queued).")
    else:
        st.error("Failed to send. Check Twilio credentials in .env and twilio package installation.")

st.markdown("---")
st.caption("Dashboard built for the Phishing Detector project — Abi ❤️")

# ---------------- Footer / Troubleshooting ----------------
with st.expander("Troubleshooting & Tips"):
    st.write("""
    - If model is not found, run `python train_model.py` to create `model/phishing_pipeline.pkl`.
    - Alerts are created by `realtime_monitor.py` and appended to `alerts.csv`.
    - If Twilio fails: rotate keys and ensure numbers are in E.164 format (WhatsApp uses 'whatsapp:+<number>').
    - To host: Streamlit Cloud or a small VM. Store secrets in platform secret manager (do NOT upload .env).
    - Want authentication? Use Streamlit-Authenticator or simple header checks before showing dashboard.
    """)
