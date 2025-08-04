"""
Training script for SMS spam classifier.

This script loads the SMS Spam Collection dataset (either as a
headered CSV named `spam.csv` or a tab-separated file named
`SMSSpamCollection`), builds a text‐classification pipeline using
a TF-IDF vectorizer and a Multinomial Naive Bayes classifier,
splits the data into training and test sets, trains the model,
evaluates it using simple metrics, and saves the trained pipeline
to disk as `spam_classifier.joblib`.

It will automatically detect and handle:
  • A CSV file `spam.csv` with columns `v1` (label) and `v2` (message) 
    (e.g. the Kaggle format), dropping any extra columns.
  • A tab‐separated file `SMSSpamCollection` with no header.

Instructions:
1. If your data is a CSV, name it `spam.csv` and place it in this
   directory.  Otherwise, rename the plain TXT file to `SMSSpamCollection`.
2. Install dependencies:
     pip install pandas scikit-learn joblib
3. Run:
     python train_model.py
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn import metrics
import joblib


def load_data(filename: str) -> pd.DataFrame:
    """
    Load the SMS spam collection dataset, handling either CSV or TSV.

    Parameters
    ----------
    filename : str
        Path to the dataset file. If it's a CSV with headers `v1`,`v2`,
        those columns will be used. Otherwise, it's read as a two-column
        tab-separated file with no header.

    Returns
    -------
    pd.DataFrame
        A DataFrame with columns ['label', 'message'].
    """
    # Try reading as headered CSV
    try:
        df = pd.read_csv(filename, encoding="latin-1")
        if {"v1", "v2"}.issubset(df.columns):
            df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
            return df
    except Exception:
        pass

    # Fallback: tab-separated, no header
    df = pd.read_csv(
        filename,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="latin-1",
        engine="python",
    )
    return df


def train_and_save_model(
    data_file: str,
    model_file: str = "spam_classifier.joblib"
) -> None:
    """
    Train a text classifier and save the trained model to disk.

    Steps:
    1. Load dataset from `data_file`.
    2. Split into train/test (80/20, stratified).
    3. Build a Pipeline: TF-IDF vectorizer + MultinomialNB.
    4. Fit on training data.
    5. Evaluate on test set (accuracy + classification report).
    6. Persist the pipeline via joblib.

    Parameters
    ----------
    data_file : str
        Path to the dataset file (CSV or TSV).
    model_file : str
        Output path for the saved model pipeline.
    """
    print(f"Loading data from '{data_file}'...")
    df = load_data(data_file)
    print(f"  -> {len(df)} messages loaded.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

    text_clf = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", MultinomialNB()),
    ])

    print("Training classifier...")
    text_clf.fit(X_train, y_train)
    print("  Training complete.")

    print("Evaluating on test set...")
    y_pred = text_clf.predict(X_test)
    acc = metrics.accuracy_score(y_test, y_pred)
    print(f"  Accuracy: {acc:.4f}")
    print("\nClassification report:")
    print(metrics.classification_report(y_test, y_pred))

    print(f"Saving trained model to '{model_file}'...")
    joblib.dump(text_clf, model_file)
    print("  Model saved.")


if __name__ == "__main__":
    # Try CSV first, then TSV
    for fname in ("spam.csv", "SMSSpamCollection"):
        if os.path.exists(fname):
            data_path = fname
            break
    else:
        raise FileNotFoundError(
            "No dataset file found. Please add either:\n"
            "  • 'spam.csv' (CSV with columns v1,v2), or\n"
            "  • 'SMSSpamCollection' (tab-separated, no header)."
        )

    train_and_save_model(data_path)
