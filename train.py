import csv
import math
import pathlib
import pickle
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_reviews.csv"
MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.pkl"
WORD_PATTERN = re.compile(r"[a-zA-Z']+")


@dataclass
class SentimentModel:
    """A small, readable multinomial Naive Bayes sentiment model."""

    labels: List[str] = field(default_factory=lambda: ["negative", "positive"])
    class_doc_counts: Counter = field(default_factory=Counter)
    class_token_counts: Dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    class_total_tokens: Counter = field(default_factory=Counter)
    vocabulary: set = field(default_factory=set)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> None:
        for text, label in zip(texts, labels):
            tokens = self._tokenize(text)
            self.class_doc_counts[label] += 1
            self.class_token_counts[label].update(tokens)
            self.class_total_tokens[label] += len(tokens)
            self.vocabulary.update(tokens)

    def predict(self, texts: Sequence[str]) -> List[str]:
        return [self._predict_one(text)[0] for text in texts]

    def predict_proba(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._predict_one(text)[1] for text in texts]

    def _predict_one(self, text: str):
        tokens = self._tokenize(text)
        if not tokens:
            tokens = ["<empty>"]

        vocab_size = max(len(self.vocabulary), 1)
        total_docs = max(sum(self.class_doc_counts.values()), 1)
        token_counts = Counter(tokens)

        log_scores = []
        for label in self.labels:
            prior = (self.class_doc_counts[label] + 1) / (total_docs + len(self.labels))
            log_prob = math.log(prior)

            denom = self.class_total_tokens[label] + vocab_size
            for token, freq in token_counts.items():
                num = self.class_token_counts[label][token] + 1
                log_prob += freq * math.log(num / denom)

            log_scores.append(log_prob)

        max_log = max(log_scores)
        exp_scores = [math.exp(score - max_log) for score in log_scores]
        normalizer = sum(exp_scores)
        probabilities = [score / normalizer for score in exp_scores]

        best_idx = max(range(len(probabilities)), key=lambda i: probabilities[i])
        return self.labels[best_idx], probabilities

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return WORD_PATTERN.findall((text or "").lower())


def _read_csv_rows(path: pathlib.Path):
    # Try UTF-8 first, then Windows cp1252 for common smart-quote CSVs.
    for encoding in ("utf-8", "cp1252"):
        try:
            with path.open("r", encoding=encoding, newline="") as file:
                yield from csv.DictReader(file)
            return
        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError("csv", b"", 0, 1, "Unable to decode CSV with utf-8 or cp1252")


def load_dataset(path: pathlib.Path):
    rows = list(_read_csv_rows(path))
    if not rows:
        raise ValueError("Dataset is empty.")

    required_columns = {"text", "label"}
    if not required_columns.issubset(set(rows[0].keys())):
        raise ValueError("CSV must include 'text' and 'label' columns.")

    texts: List[str] = []
    labels: List[str] = []

    for row in rows:
        text = (row.get("text") or "").strip()
        label = (row.get("label") or "").strip().lower()
        if not text or label not in {"positive", "negative"}:
            continue
        texts.append(text)
        labels.append(label)

    if len(texts) < 4:
        raise ValueError("Dataset is too small. Add more labeled rows to data/sample_reviews.csv.")

    return texts, labels


def split_dataset(texts: Sequence[str], labels: Sequence[str], test_ratio: float = 0.2):
    indices = list(range(len(texts)))
    random.Random(42).shuffle(indices)

    test_size = max(1, int(len(indices) * test_ratio))
    test_indices = set(indices[:test_size])

    x_train, y_train, x_test, y_test = [], [], [], []
    for idx, text in enumerate(texts):
        if idx in test_indices:
            x_test.append(text)
            y_test.append(labels[idx])
        else:
            x_train.append(text)
            y_train.append(labels[idx])

    return x_train, y_train, x_test, y_test


def evaluate(model: SentimentModel, texts: Sequence[str], labels: Sequence[str]) -> float:
    predictions = model.predict(texts)
    correct = sum(pred == true for pred, true in zip(predictions, labels))
    return correct / max(len(labels), 1)


def train_model() -> SentimentModel:
    texts, labels = load_dataset(DATA_PATH)
    x_train, y_train, x_test, y_test = split_dataset(texts, labels)

    model = SentimentModel()
    model.fit(x_train, y_train)

    accuracy = evaluate(model, x_test, y_test)
    print(f"Holdout accuracy: {accuracy:.2%}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)

    print(f"Saved model to: {MODEL_PATH}")
    return model


if __name__ == "__main__":
    train_model()
