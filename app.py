import csv
import difflib
import pickle
import pathlib
import re
from collections import Counter

from flask import Flask, jsonify, render_template, request

from train import MODEL_PATH, SentimentModel, train_model

BASE_DIR = pathlib.Path(__file__).resolve().parent
RESTAURANT_REVIEWS_PATH = BASE_DIR / "data" / "restaurant_reviews.csv"
TOKEN_PATTERN = re.compile(r"[a-zA-Z']+")
STOP_WORDS = {
    "the", "and", "for", "was", "with", "this", "that", "have", "had", "our", "their",
    "were", "from", "very", "but", "not", "you", "your", "they", "them", "his", "her",
    "its", "all", "are", "just", "too", "out", "about", "into", "over", "under", "after",
    "before", "there", "here", "what", "when", "where", "which", "would", "could", "should",
    "been", "being", "food", "place", "restaurant", "staff", "service", "really", "also",
}

app = Flask(__name__, template_folder="templates", static_folder="static")


def load_pipeline() -> SentimentModel:
    if MODEL_PATH.exists():
        try:
            with MODEL_PATH.open("rb") as file:
                return pickle.load(file)
        except (AttributeError, pickle.PickleError, EOFError):
            pass
    return train_model()


def read_csv_rows(path: pathlib.Path):
    for encoding in ("utf-8", "cp1252"):
        try:
            with path.open("r", encoding=encoding, newline="") as file:
                return list(csv.DictReader(file))
        except UnicodeDecodeError:
            continue
    return []


def load_restaurant_reviews():
    rows = read_csv_rows(RESTAURANT_REVIEWS_PATH)
    valid_rows = []

    for row in rows:
        name = (row.get("restaurant") or "").strip()
        text = (row.get("text") or "").strip()
        if name and text:
            valid_rows.append({"restaurant": name, "text": text})

    return valid_rows


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def extract_top_terms(texts, limit=5):
    counter = Counter()
    for text in texts:
        tokens = TOKEN_PATTERN.findall(text.lower())
        for token in tokens:
            if len(token) > 2 and token not in STOP_WORDS:
                counter[token] += 1
    return [word for word, _ in counter.most_common(limit)]


def match_restaurant_names(query: str, all_names):
    query_norm = normalize(query)
    if not query_norm:
        return []

    normalized_map = {name: normalize(name) for name in all_names}

    contains_matches = [
        name for name, name_norm in normalized_map.items()
        if query_norm in name_norm or name_norm in query_norm
    ]
    if contains_matches:
        return sorted(set(contains_matches))

    query_tokens = set(query_norm.split())
    token_matches = []
    for name, name_norm in normalized_map.items():
        name_tokens = set(name_norm.split())
        overlap = len(query_tokens & name_tokens)
        if overlap >= 1:
            token_matches.append((overlap, name))
    if token_matches:
        token_matches.sort(key=lambda item: item[0], reverse=True)
        return [name for _, name in token_matches[:4]]

    close_norm = difflib.get_close_matches(query_norm, list(normalized_map.values()), n=4, cutoff=0.55)
    if close_norm:
        matched = [name for name, name_norm in normalized_map.items() if name_norm in close_norm]
        return sorted(set(matched))

    return []


pipeline = load_pipeline()
restaurant_reviews = load_restaurant_reviews()


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/analyze-restaurant")
def analyze_restaurant():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()

    if not name:
        return jsonify({"error": "Please enter a restaurant name."}), 400

    if not restaurant_reviews:
        return jsonify({"error": "Restaurant review dataset is empty."}), 500

    all_names = sorted({row["restaurant"] for row in restaurant_reviews})
    matched_names = match_restaurant_names(name, all_names)

    if not matched_names:
        return jsonify(
            {
                "found": False,
                "message": "No close match found in local dataset.",
                "suggestions": all_names[:8],
            }
        )

    matched = [row for row in restaurant_reviews if row["restaurant"] in matched_names]

    texts = [row["text"] for row in matched]
    predictions = pipeline.predict(texts)
    probabilities = pipeline.predict_proba(texts)

    scored_reviews = []
    positive_texts = []
    negative_texts = []

    for row, label, probs in zip(matched, predictions, probabilities):
        confidence = float(max(probs))
        scored_reviews.append(
            {
                "restaurant": row["restaurant"],
                "text": row["text"],
                "label": label,
                "confidence": round(confidence, 4),
            }
        )
        if label == "positive":
            positive_texts.append(row["text"])
        else:
            negative_texts.append(row["text"])

    total = len(scored_reviews)
    positive_count = len(positive_texts)
    negative_count = len(negative_texts)

    positive_ratio = positive_count / total if total else 0.0
    negative_ratio = negative_count / total if total else 0.0

    if positive_ratio >= 0.65:
        overall_sentiment = "Strongly Positive"
    elif positive_ratio >= 0.55:
        overall_sentiment = "Positive"
    elif positive_ratio <= 0.35:
        overall_sentiment = "Strongly Negative"
    elif positive_ratio <= 0.45:
        overall_sentiment = "Negative"
    else:
        overall_sentiment = "Mixed"

    average_confidence = sum(item["confidence"] for item in scored_reviews) / total if total else 0.0

    top_examples = sorted(scored_reviews, key=lambda item: item["confidence"], reverse=True)[:4]

    return jsonify(
        {
            "found": True,
            "restaurant_query": name,
            "matched_restaurant_names": matched_names,
            "total_reviews": total,
            "positive_reviews": positive_count,
            "negative_reviews": negative_count,
            "positive_ratio": round(positive_ratio, 4),
            "negative_ratio": round(negative_ratio, 4),
            "overall_sentiment": overall_sentiment,
            "average_confidence": round(average_confidence, 4),
            "top_positive_terms": extract_top_terms(positive_texts),
            "top_negative_terms": extract_top_terms(negative_texts),
            "sample_reviews": top_examples,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
