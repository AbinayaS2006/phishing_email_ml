# realtime_monitor.py

import os
import time
import logging
import imaplib
import email
from email.header import decode_header
import joblib
import csv
import re
from datetime import datetime
from dotenv import load_dotenv

# Load .env
load_dotenv()

# --------------- ENV VARIABLES -------------------

EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
EMAIL_APP_PASSWORD = os.getenv("EMAIL_APP_PASSWORD")

CHECK_INTERVAL_SECONDS = int(os.getenv("CHECK_INTERVAL_SECONDS") or 60)
ML_CONFIDENCE_THRESHOLD = float(os.getenv("ML_CONFIDENCE_THRESHOLD") or 0.6)

MODEL_PATH = "model/phishing_pipeline.pkl"
ALERT_LOG = "alerts.csv"

# --------------- LOGGING -------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# --------------- INITIALIZE ALERT LOG ------------

def init_alert_log():
    """
    Creates the alerts.csv file if it does not exist.
    """
    if not os.path.exists(ALERT_LOG):
        with open(ALERT_LOG, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "sender", "subject", "snippet", "reason", "ml_prob"])

init_alert_log()

# --------------- LOG ALERT FUNCTION --------------

def log_alert(sender, subject, snippet, reason, ml_prob):
    """
    Appends a new row to alerts.csv when an alert is triggered.
    """
    ts = datetime.utcnow().isoformat()
    with open(ALERT_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([ts, sender, subject, snippet[:800], reason, ml_prob])

# --------------- LOAD ML MODEL -------------------

if not os.path.exists(MODEL_PATH):
    logging.error("Model not found. Run train_model.py first.")
    pipeline = None
else:
    pipeline = joblib.load(MODEL_PATH)
    logging.info("Loaded model from %s", MODEL_PATH)

# --------------- IMPORT WHATSAPP ALERT -----------

from whatsapp_alert import send_whatsapp_alert


# --------------- EMAIL UTILITIES -----------------

def safe_decode_subject(msg):
    try:
        subject_data, enc = decode_header(msg.get("Subject", ""))[0]
        if isinstance(subject_data, bytes):
            return subject_data.decode(enc or "utf-8", errors="ignore")
        return subject_data
    except:
        return msg.get("Subject", "")


def get_body_from_email(msg):
    try:
        if msg.is_multipart():
            for part in msg.walk():
                ctype = part.get_content_type()
                cdisp = str(part.get("Content-Disposition", ""))
                if ctype == "text/plain" and "attachment" not in cdisp:
                    return part.get_payload(decode=True).decode("utf-8", errors="ignore")
        return msg.get_payload(decode=True).decode("utf-8", errors="ignore")
    except:
        return ""


# --------------- RULE-BASED CHECKER --------------

def is_phishing_rule(subject, body):
    subject_lower = subject.lower()
    body_lower = body.lower()
    score = 0

    suspicious_keywords = [
        "verify your account", "urgent action required", "password reset",
        "unauthorized login", "click below", "security alert", "verify now",
        "update your", "won", "claim now", "congratulations", "login attempt"
    ]

    for kw in suspicious_keywords:
        if kw in subject_lower or kw in body_lower:
            score += 10

    urls = re.findall(r'https?://[^\s<>"]+', body)

    if urls:
        score += 5
        for url in urls:
            if any(short in url for short in ["bit.ly", "goo.gl", "t.co", "tinyurl"]):
                score += 10
            if re.search(r'\b(paypal|amazon|google|netflix|apple|bank)\b', url, re.I) and "https://" not in url:
                score += 15

    if re.search(r'urgent|immediately|asap|important', body_lower):
        score += 8

    return score >= 20


# --------------- ML CHECKER -----------------------

def is_phishing_ml(body):
    if pipeline is None:
        return False, 0.0

    try:
        pred = pipeline.predict([body])[0]

        if hasattr(pipeline, "predict_proba"):
            prob = pipeline.predict_proba([body])[0].max()
        else:
            prob = 1.0 if pred == 1 else 0.0

        return pred == 1, float(prob)
    except:
        return False, 0.0


# --------------- ANALYZE SINGLE EMAIL -------------

def analyze_and_alert_single(msg):

    sender = msg.get("From", "Unknown")
    subject = safe_decode_subject(msg)
    body = get_body_from_email(msg)

    logging.info("Checking email from: %s | Subject: %s", sender, subject)

    # Rule-based detection
    rule_flag = is_phishing_rule(subject, body)

    # ML detection
    ml_flag, ml_prob = is_phishing_ml(body)

    should_alert = False
    reasons = []

    if rule_flag:
        should_alert = True
        reasons.append("rule-based")

    if ml_flag and ml_prob >= ML_CONFIDENCE_THRESHOLD:
        should_alert = True
        reasons.append(f"ml({ml_prob:.2f})")

    logging.info("Decision → alert=%s | reasons=%s", should_alert, reasons)

    if should_alert:
        snippet = body[:800]
        send_whatsapp_alert(sender, subject, snippet)

        # Log alert
        log_alert(sender, subject, snippet, ";".join(reasons), ml_prob)

        logging.info("Alert logged to alerts.csv")


# --------------- FETCH + PROCESS EMAILS -----------

def fetch_unseen_and_process():
    try:
        mail = imaplib.IMAP4_SSL("imap.gmail.com")
        mail.login(EMAIL_ADDRESS, EMAIL_APP_PASSWORD)
        mail.select("inbox")

        status, data = mail.search(None, "(UNSEEN)")

        if status != "OK":
            logging.warning("IMAP search failed.")
            return

        email_ids = data[0].split()

        if not email_ids:
            logging.info("No new emails.")
            return

        logging.info("Found %d unseen emails", len(email_ids))

        for eid in email_ids:
            _, raw = mail.fetch(eid, "(RFC822)")
            msg = email.message_from_bytes(raw[0][1])

            analyze_and_alert_single(msg)

            # Mark as read
            mail.store(eid, "+FLAGS", "\\Seen")

        mail.close()
        mail.logout()

    except Exception as e:
        logging.exception("Error while fetching emails: %s", e)


# --------------- MAIN LOOP -------------------------

def run_loop():
    logging.info("Real-time monitor started.")
    logging.info("Checking every %d seconds", CHECK_INTERVAL_SECONDS)

    while True:
        fetch_unseen_and_process()
        time.sleep(CHECK_INTERVAL_SECONDS)


if __name__ == "__main__":
    run_loop()
