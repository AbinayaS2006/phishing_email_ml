📧 Phishing Email Detection using Machine Learning

Real-Time Monitoring • WhatsApp Alerts • Streamlit Dashboard

📌 Overview

This project identifies phishing emails using a machine learning classifier, monitors a Gmail inbox in real time, and sends WhatsApp alerts for suspicious messages.
A Streamlit dashboard is included to visualize alerts, sender patterns, and email activity trends.

⭐ Features

* ML-based phishing detection (TF-IDF + Logistic Regression)
* Real-time email monitoring via IMAP
* Automated WhatsApp notifications (Twilio API)
* Interactive Streamlit dashboard
* Alerts logged to CSV for analysis
* Clean and modular Python codebase

🧠 Machine Learning Model

* Algorithm: Logistic Regression
* Feature Extraction: TF-IDF (1–2 n-grams)
* Dataset: Custom phishing + legitimate email samples
* Accuracy: ~95%
* Model File: model/phishing_pipeline.pkl

📂 Project Structure

```
phishing_email_ml/
│── model/
│     └── phishing_pipeline.pkl
│── alerts.csv
│── data.csv
│── train_model.py
│── predict.py
│── realtime_monitor.py
│── whatsapp_alert.py
│── app.py
│── requirements.txt
│── .gitignore
│── .env   (not included)
```

⚙️ Installation

```
git clone https://github.com/AbinayaS2006/phishing_email_ml.git
cd phishing_email_ml
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

🔐 Environment Setup

Create a .env file in the project root:

```
EMAIL_ADDRESS=your_email@gmail.com
EMAIL_APP_PASSWORD=your_app_password

TWILIO_ACCOUNT_SID=your_sid
TWILIO_AUTH_TOKEN=your_token
TWILIO_PHONE_NUMBER=whatsapp:+14155238886
RECIPIENT_PHONE_NUMBER=whatsapp:+91XXXXXXXXXX
```

▶️ Running the Application

1. Start Real-Time Email Monitor
```
python realtime_monitor.py
```

2. Launch Dashboard
```
streamlit run app.py
```

📦 Requirements

* Python 3.8+
* IMAP enabled on Gmail
* Twilio WhatsApp Sandbox configured
* Stable internet connection
  
🚀 Future Improvements

* Deep learning models (LSTM / BERT)
* Multi-user authentication
* Online deployment
* URL reputation scoring
* Threat-level classification

👩‍💻 Author

   Abinaya S

