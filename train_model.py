"""Train and evaluate the URL classifier from a real, labeled CSV dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from feature_extraction import FEATURE_NAMES, extract_features, normalize_url

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "phishing_model.joblib"
METRICS_PATH = ROOT / "model" / "training_metrics.json"

PHISHING_LABELS = {"phishing", "phish", "malicious", "unsafe", "bad", "1", "-1"}
LEGITIMATE_LABELS = {"legitimate", "benign", "safe", "good", "0"}


def parse_label(value: object, signed_binary: bool = False) -> int:
    label = str(value).strip().lower()
    if signed_binary and label == "1":
        return 0
    if label in PHISHING_LABELS:
        return 1
    if label in LEGITIMATE_LABELS:
        return 0
    raise ValueError(
        f"Unrecognized label {value!r}. Use 1/phishing/malicious for phishing and "
        "0/legitimate/benign for legitimate URLs."
    )


def train(dataset: Path, url_column: str, label_column: str) -> dict[str, object]:
    frame = pd.read_csv(dataset)
    missing = {url_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required column(s): {', '.join(sorted(missing))}")
    frame = frame[[url_column, label_column]].dropna()
    if frame.empty:
        raise ValueError("The dataset contains no labeled URL rows.")
    raw_labels = set(frame[label_column].astype(str).str.strip())
    signed_binary = {"-1", "1"}.issubset(raw_labels)

    rows: list[dict[str, int]] = []
    labels: list[int] = []
    skipped = 0
    for url, raw_label in frame.itertuples(index=False, name=None):
        label = parse_label(raw_label, signed_binary=signed_binary)
        try:
            features = extract_features(normalize_url(str(url)))
        except ValueError:
            skipped += 1
            continue
        rows.append(features)
        labels.append(label)

    if len(rows) < 20 or len(set(labels)) != 2:
        raise ValueError("At least 20 valid URL rows and examples of both classes are required.")
    counts = pd.Series(labels).value_counts()
    if counts.min() < 2:
        raise ValueError("Each class needs at least two valid examples for stratified evaluation.")

    x = pd.DataFrame(rows, columns=FEATURE_NAMES)
    y = pd.Series(labels, name="is_phishing")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1,
    )
    classifier.fit(x_train, y_train)
    predictions = classifier.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", zero_division=0
    )
    metrics: dict[str, object] = {
        "dataset": dataset.name,
        "rows_used": len(rows),
        "rows_skipped": skipped,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "class_report": classification_report(
            y_test, predictions, labels=[0, 1], target_names=["legitimate", "phishing"],
            output_dict=True, zero_division=0,
        ),
        "feature_names": FEATURE_NAMES,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=ROOT / "dataset" / "phishing_dataset.csv")
    parser.add_argument("--url-column", default="url")
    parser.add_argument("--label-column", default="label")
    args = parser.parse_args()
    metrics = train(args.dataset, args.url_column, args.label_column)
    print(json.dumps({key: value for key, value in metrics.items() if key != "class_report"}, indent=2))
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
