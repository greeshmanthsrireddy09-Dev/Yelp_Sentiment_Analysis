# Yelp Sentiment Analysis

A full-stack sentiment analysis project for Yelp-style restaurant reviews.

## What is included
- `train.py`: trains a pure-Python Naive Bayes model from CSV data.
- `app.py`: Flask server with restaurant analysis API and UI route.
- `data/sample_reviews.csv`: labeled training dataset.
- `data/restaurant_reviews.csv`: restaurant-level review corpus for insight reports.
- `templates/index.html`: custom frontend layout focused on restaurant search.
- `static/css/styles.css`: bold, responsive design with animations.
- `static/js/app.js`: restaurant API integration and UI behavior.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
python app.py
```

Open `http://127.0.0.1:5000`.

## API

`POST /analyze-restaurant`

```json
{
  "name": "Sunset Grill"
}
```

The endpoint returns review volume, positive/negative rates, overall sentiment, confidence, top terms, and representative reviews.

## Notes
- This app currently analyzes restaurants from `data/restaurant_reviews.csv`.
- Add or replace rows in `data/restaurant_reviews.csv` to make reports realistic for your use case.
