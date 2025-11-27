# whatsapp_alert.py
import os
import logging
from dotenv import load_dotenv

# Try load local .env (won't be committed)
load_dotenv()

try:
    from twilio.rest import Client
except Exception as e:
    Client = None
    logging.warning("Twilio not installed or unavailable: %s", e)

# Environment variables (set these in your local .env)
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")       # e.g. "whatsapp:+14155238886"
RECIPIENT_PHONE_NUMBER = os.getenv("RECIPIENT_PHONE_NUMBER") # e.g. "whatsapp:+91XXXXXXXXXX"

def send_whatsapp_alert(sender, subject, snippet):
    """
    Send a WhatsApp alert via Twilio. Returns True if sent (or False with error).
    """
    logging.info("Preparing WhatsApp alert...")
    if not Client:
        logging.error("Twilio client not available. Install twilio package to send messages.")
        return False

    if not (TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_PHONE_NUMBER and RECIPIENT_PHONE_NUMBER):
        logging.error("Twilio credentials or phone numbers missing in environment.")
        return False

    client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

    message_body = (
        "⚠️ PHISHING EMAIL DETECTED ⚠️\n\n"
        f"Sender: {sender}\n"
        f"Subject: {subject}\n"
        f"Snippet: {snippet[:200]}...\n\n"
        "⚠️ DO NOT click links or reply."
    )

    try:
        message = client.messages.create(
            from_=TWILIO_PHONE_NUMBER,
            to=RECIPIENT_PHONE_NUMBER,
            body=message_body
        )
        logging.info("WhatsApp alert sent; sid=%s", getattr(message, "sid", "unknown"))
        return True
    except Exception as e:
        logging.exception("Failed to send WhatsApp alert: %s", e)
        return False
