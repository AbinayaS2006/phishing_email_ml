# predict.py

import joblib
import os
import sys

MODEL_PATH = "model/phishing_pipeline.pkl"

# Load model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Model not found! Run train_model.py first.")

pipeline = joblib.load(MODEL_PATH)

def predict_email(text):
    """Return prediction label and confidence."""
    prediction = pipeline.predict([text])[0]

    # If classifier supports probabilities
    if hasattr(pipeline, "predict_proba"):
        confidence = pipeline.predict_proba([text])[0].max()
    else:
        confidence = 1.0

    label = "Phishing" if prediction == 1 else "Legitimate"
    return label, confidence

if __name__ == "__main__":
    # if text passed as argument
    if len(sys.argv) > 1:
        email_text = " ".join(sys.argv[1:])
    else:
        # read multi-line input
        print("Enter the email text (press Ctrl+Z to finish):")
        email_text = sys.stdin.read()

    label, conf = predict_email(email_text)

    print("\n🔍 Prediction Result:")
    print("----------------------------")
    print("Category:", label)
    print("Confidence:", f"{conf:.2f}")
