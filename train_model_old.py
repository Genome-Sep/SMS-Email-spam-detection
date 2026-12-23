"""
Train a simple SMS + email text spam classifier.
Run: python train_model.py
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def load_sms_data():
    """Fetch the public UCI SMS Spam Collection."""
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=228)
        X = dataset.data.features
        y = dataset.data.targets
        # UCI feature/target column names can vary; use the first column.
        texts = X.iloc[:,  0].astype(str)
        labels = y.iloc[:, 0].astype(str).str.lower()
        df = pd.DataFrame({"text": texts, "label": labels})
        df["label"] = df["label"].replace({"ham": "not_spam", "spam": "spam"})
        df = df[df["label"].isin(["spam", "not_spam"])]
        print(f"Loaded {len(df)} SMS records from UCI.")
        return df
    except Exception as exc:
        raise RuntimeError(
            "Could not download the UCI SMS dataset. Check your internet connection "
            "and try again. Original error: " + str(exc)
        )

def load_email_examples():
    path = DATA_DIR / "email_samples.csv"
    df = pd.read_csv(path)
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].str.lower().replace({"ham": "not_spam"})
    return df

def main():
    sms = load_sms_data()
    email = load_email_examples()
    data = pd.concat([sms, email], ignore_index=True)
    data = data.drop_duplicates(subset=["text"])
    data = data[data["text"].str.strip().ne("")]
    print("\nCombined data:", len(data), "messages")
    print(data["label"].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.20,
        random_state=42, stratify=data["label"]
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english",
                                  ngram_range=(1, 2), max_features=10000)),
        ("classifier", MultinomialNB())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nAccuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
    print("\nClassification report:\n", classification_report(y_test, predictions))
    print("Confusion matrix (rows=true, columns=predicted):\n",
          confusion_matrix(y_test, predictions, labels=["not_spam", "spam"]))

    joblib.dump(model, MODEL_DIR / "spam_model.joblib")
    print("\nModel saved to models/spam_model.joblib")

if __name__ == "__main__":
    main()
