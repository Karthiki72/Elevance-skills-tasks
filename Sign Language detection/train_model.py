"""
train_model.py
---------------
Step 2 of the pipeline: train a classifier on the hand-landmark
dataset collected by collect_data.py, and save it for use in app.py.

Usage:
    python train_model.py

Outputs:
    model/sign_model.pkl   -> trained RandomForestClassifier
    model/label_encoder.pkl -> maps class indices back to word strings
    Prints accuracy / classification report on a held-out test split.
"""

import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATASET_PATH = os.path.join("data", "dataset.csv")
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "sign_model.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")


def main():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"No dataset found at {DATASET_PATH}. Run collect_data.py first, "
            "e.g. python collect_data.py --labels hello,thanks,yes,no --samples 200"
        )

    df = pd.read_csv(DATASET_PATH)
    if df.empty or df["label"].nunique() < 2:
        raise ValueError(
            "Dataset needs at least 2 distinct labels with samples to train a classifier. "
            "Collect more data with collect_data.py."
        )

    X = df.drop(columns=["label"]).values
    y_raw = df["label"].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
    print(f"Classes: {list(encoder.classes_)}")

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved label encoder to {ENCODER_PATH}")
    print("\nNext step: python app.py")


if __name__ == "__main__":
    main()
