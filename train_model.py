"""
Train the SMS + Email spam classifier.
Run from the project folder:
    python train_model.py

Downloads the official UCI SMS Spam Collection ZIP directly, avoiding
the ucimlrepo import issue. Internet is required for the first run.
"""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import requests
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def load_sms_data():
    print("Downloading SMS dataset from the UCI repository...")
    try:
        response = requests.get(UCI_ZIP_URL, timeout=60)
        response.raise_for_status()

        with ZipFile(BytesIO(response.content)) as archive:
            # The official archive contains a file named SMSSpamCollection.
            data_file = next(
                name for name in archive.namelist()
                if name.endswith("SMSSpamCollection")
            )
            with archive.open(data_file) as file:
                df = pd.read_csv(
                    file,
                    sep="\t",
                    header=None,
                    names=["label", "text"],
                    encoding="utf-8"
                )

        df["label"] = df["label"].astype(str).str.lower().replace(
            {"ham": "not_spam", "spam": "spam"}
        )
        df["text"] = df["text"].astype(str)
        df = df[df["label"].isin(["spam", "not_spam"])]
        print(f"Loaded {len(df)} SMS messages from UCI.")
        return df[["text", "label"]]

    except Exception as exc:
        raise RuntimeError(
            "UCI dataset download failed. Check internet connection and retry. "
            f"Details: {exc}"
        ) from exc


def load_email_examples():
    path = DATA_DIR / "email_samples.csv"
    if not path.exists():
        raise FileNotFoundError(f"Email examples file not found: {path}")
    df = pd.read_csv(path)
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.lower().replace(
        {"ham": "not_spam"}
    )
    return df


def main():
    sms = load_sms_data()
    email = load_email_examples()

    data = pd.concat([sms, email], ignore_index=True)
    data = data.drop_duplicates(subset=["text"])
    data = data[data["text"].str.strip().ne("")]
    data = data[data["label"].isin(["spam", "not_spam"])]

    print("\nCombined dataset:", len(data), "messages")
    print("\nClass counts:")
    print(data["label"].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=0.20,
        random_state=42,
        stratify=data["label"]
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000
        )),
        ("classifier", MultinomialNB())
    ])

    print("\nTraining model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\nModel evaluation")
    print("----------------")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(
        y_test, predictions, labels=["not_spam", "spam"]
    ))

    model_path = MODEL_DIR / "spam_model.joblib"
    joblib.dump(model, model_path)
    print(f"\nSUCCESS: Trained model saved at:\n{model_path}")


if __name__ == "__main__":
    main()
