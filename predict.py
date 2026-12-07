"""Print the predicted sentiment of one Arabic sentence with a confidence.

Usage: python predict.py "الرواية دي جميلة جدا"
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "arabic_sentiment.joblib"


def load_bundle(path: Path = MODEL_PATH) -> dict:
    """Load the trained pipeline and its label names written by train.py."""
    return joblib.load(path)


def score_text(text: str, bundle: dict) -> tuple[str, float]:
    """Return the predicted label and a confidence for one sentence.

    LogisticRegression gives calibrated class probabilities. LinearSVC only
    gives a margin, which is squashed through a sigmoid here, so read that
    number as a relative confidence rather than a true probability.
    """
    model = bundle["model"]
    label_names = bundle["label_names"]
    documents = [text]
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(documents)[0]
        index = int(np.argmax(probabilities))
        return label_names[index], float(probabilities[index])
    margin = float(model.decision_function(documents)[0])
    positive_probability = 1.0 / (1.0 + np.exp(-margin))
    index = 1 if positive_probability >= 0.5 else 0
    return label_names[index], float(max(positive_probability, 1.0 - positive_probability))


def main(argv: list[str]) -> int:
    """Read one sentence from the arguments or stdin and print the result."""
    text = " ".join(argv).strip()
    if not text:
        print('usage: python predict.py "نص عربي"', file=sys.stderr)
        return 1
    label, confidence = score_text(text, load_bundle())
    print(f"{label}  confidence {confidence:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
