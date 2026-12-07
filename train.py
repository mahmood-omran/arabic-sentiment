"""Train and evaluate classical machine-learning models for Arabic sentiment.

The data is LABR (Large Arabic Book Reviews), 63,257 Goodreads book reviews
rated 1 to 5 stars. This script uses the dataset's own balanced two-class
split: ratings 1-2 are negative, ratings 4-5 are positive, and rating 3 is
excluded. The split files that ship with LABR list row numbers into
reviews.tsv, so the train and test sets here are the published ones and the
numbers are comparable with the LABR paper.

Run it with: python train.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from text_normalization import normalize_documents

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = PROJECT_ROOT / "models" / "arabic_sentiment.joblib"
FIGURE_PATH = PROJECT_ROOT / "docs" / "confusion_matrix.png"

BASE_URL = "https://raw.githubusercontent.com/mohamedadaly/LABR/master/data"
REVIEWS_FILE = "reviews.tsv"
TRAIN_INDEX_FILE = "2class-balanced-train.txt"
TEST_INDEX_FILE = "2class-balanced-test.txt"

LABEL_NAMES = ("negative", "positive")
RANDOM_STATE = 42
DEV_SIZE = 0.1


def download_dataset(data_dir: Path = DATA_DIR) -> tuple[Path, Path, Path]:
    """Download the LABR reviews file and its balanced split indices if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for file_name in (REVIEWS_FILE, TRAIN_INDEX_FILE, TEST_INDEX_FILE):
        path = data_dir / file_name
        if not path.exists():
            print(f"downloading {file_name}")
            urllib.request.urlretrieve(f"{BASE_URL}/{file_name}", path)
        paths.append(path)
    return paths[0], paths[1], paths[2]


def load_reviews(reviews_path: Path) -> pd.DataFrame:
    """Read reviews.tsv into a frame of ratings and texts, one row per line.

    The split files point at line positions, so every line is kept in order
    even if its text is empty.
    """
    ratings, texts = [], []
    with reviews_path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t", 4)
            if len(fields) != 5:
                ratings.append(np.nan)
                texts.append("")
                continue
            ratings.append(float(fields[0]))
            texts.append(fields[4].strip())
    return pd.DataFrame({"rating": ratings, "text": texts})


def load_split(reviews: pd.DataFrame, index_path: Path) -> tuple[list[str], list[int]]:
    """Return the texts and binary labels named by a LABR split index file."""
    texts, labels = [], []
    for line in index_path.read_text(encoding="utf-8").split():
        row = reviews.iloc[int(line)]
        if row["rating"] in (1.0, 2.0):
            label = 0
        elif row["rating"] in (4.0, 5.0):
            label = 1
        else:
            continue
        if row["text"]:
            texts.append(row["text"])
            labels.append(label)
    return texts, labels


def build_pipeline(estimator) -> Pipeline:
    """Combine word and character TF-IDF features with a linear classifier."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=200_000,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=3,
                    sublinear_tf=True,
                    max_features=300_000,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("normalize", FunctionTransformer(normalize_documents, validate=False)),
            ("features", features),
            ("classifier", estimator),
        ]
    )


def candidate_models() -> dict:
    """Return the classifiers that are compared against each other."""
    return {
        "LinearSVC": LinearSVC(C=1.0, random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(
            C=10.0, max_iter=2000, random_state=RANDOM_STATE
        ),
    }


def select_on_dev(x_train: list[str], y_train: list[int]) -> tuple[str, dict]:
    """Pick the model with the best macro F1 on a held-out slice of the training set."""
    x_fit, x_dev, y_fit, y_dev = train_test_split(
        x_train,
        y_train,
        test_size=DEV_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
    scores = {}
    for name, estimator in candidate_models().items():
        pipeline = build_pipeline(estimator).fit(x_fit, y_fit)
        scores[name] = f1_score(
            y_dev, pipeline.predict(x_dev), average="macro", zero_division=0
        )
        print(f"dev macro F1  {name:<20} {scores[name]:.4f}")
    return max(scores, key=scores.get), scores


def evaluate(name: str, model, texts: list[str], labels: list[int]) -> dict:
    """Measure accuracy, macro F1 and per-class scores for one fitted model."""
    predictions = model.predict(texts)
    return {
        "name": name,
        "labels": labels,
        "predictions": predictions,
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "report": classification_report(
            labels,
            predictions,
            target_names=list(LABEL_NAMES),
            digits=4,
            zero_division=0,
        ),
    }


def print_results(results: list[dict]) -> None:
    """Print the comparison table and the per-class report of every model."""
    print(f"\n{'model':<20} {'accuracy':>9} {'macro F1':>9}")
    for result in results:
        print(
            f"{result['name']:<20} {result['accuracy']:>9.4f} {result['macro_f1']:>9.4f}"
        )
    for result in results:
        print(f"\n{result['name']}\n{result['report']}")


def save_model(model, path: Path = MODEL_PATH) -> None:
    """Persist the fitted pipeline together with its label names."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "label_names": LABEL_NAMES}, path)
    print(f"\nsaved {path.relative_to(PROJECT_ROOT)}")


def plot_confusion_matrices(results: list[dict], path: Path = FIGURE_PATH) -> None:
    """Save a confusion matrix for every evaluated model, as PNG and SVG."""
    figure, axes = plt.subplots(1, len(results), figsize=(4.8 * len(results), 4.4))
    for axis, result in zip(axes, results):
        ConfusionMatrixDisplay.from_predictions(
            result["labels"],
            result["predictions"],
            display_labels=list(LABEL_NAMES),
            values_format="d",
            colorbar=False,
            ax=axis,
        )
        axis.set_title(f"{result['name']}\nmacro F1 {result['macro_f1']:.3f}")
        axis.set_xlabel("predicted label")
        axis.set_ylabel("true label")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    figure.savefig(path.with_suffix(".svg"))
    plt.close(figure)
    print(f"saved {path.relative_to(PROJECT_ROOT)} and its SVG copy")


def main() -> None:
    """Train the candidates, report the test metrics and write the artifacts."""
    reviews_path, train_index_path, test_index_path = download_dataset()
    reviews = load_reviews(reviews_path)
    train_texts, train_labels = load_split(reviews, train_index_path)
    test_texts, test_labels = load_split(reviews, test_index_path)
    print(f"train: {len(train_texts)} reviews, test: {len(test_texts)} reviews")

    best_name, _ = select_on_dev(train_texts, train_labels)
    print(f"selected on dev: {best_name}")

    fitted = {
        "Majority baseline": DummyClassifier(strategy="most_frequent").fit(
            train_texts, train_labels
        )
    }
    for name, estimator in candidate_models().items():
        fitted[name] = build_pipeline(estimator).fit(train_texts, train_labels)

    results = [
        evaluate(name, model, test_texts, test_labels) for name, model in fitted.items()
    ]
    print_results(results)
    plot_confusion_matrices(results)
    save_model(fitted[best_name])


if __name__ == "__main__":
    main()
