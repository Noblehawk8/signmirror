"""Train the classifier from data/raw/samples.csv and save it to models/.

Run from the src/ folder:   python -m asl_trainer.train
"""
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from asl_trainer import config


def main():
    if not config.SAMPLES_CSV.exists():
        sys.exit(f"No data found at {config.SAMPLES_CSV}. Run collect_data first.")

    df = pd.read_csv(config.SAMPLES_CSV)
    counts = df["label"].value_counts().sort_index()
    print("Samples per letter:\n", counts.to_string(), "\n", sep="")
    if len(counts) < 2:
        sys.exit("Need at least 2 different letters to train a classifier (try A and B).")

    X = df[config.FEATURE_COLUMNS].to_numpy()
    y = df["label"].to_numpy()

    if df["session"].nunique() >= 2:
        # Hold out whole sessions: a much more honest test.
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(splitter.split(X, y, groups=df["session"]))
        X_train, X_test, y_train, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
        print("Test set = held-out session(s).")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        print("WARNING: only one session recorded, so test frames are near-copies of "
              "training frames. Accuracy will look better than it really is.")

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)
    print(f"\nAccuracy: {accuracy_score(y_test, pred):.1%}")
    print("Confusion matrix (rows = true, cols = predicted), order:", list(clf.classes_))
    print(confusion_matrix(y_test, pred, labels=clf.classes_))

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, config.MODEL_PATH)
    print(f"\nSaved model to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()