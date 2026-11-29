# Fake News Detector (ML + FastAPI + React)

A web app that classifies a news article as **Real** or **Fake** using TF-IDF and Logistic Regression, served through a FastAPI backend and a React frontend.

**Live demo:** _coming soon_

## Screenshots

| Real-style article            | Sensational article           |
| ----------------------------- | ----------------------------- |
| ![Real](screenshots/real.png) | ![Fake](screenshots/fake.png) |

## Dataset

WELFake dataset (72,134 articles, merged from Kaggle, McIntire, Reuters and BuzzFeed Political sources).
Kaggle: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
After removing missing values and duplicates: **63,121 articles** (about 55% label 0, 45% label 1).
In this file, label 0 = real and label 1 = fake (verified by reading samples and class counts).

## Approach

1. Cleaned data: dropped nulls and duplicates, combined title and text, lowercased, removed punctuation and numbers.
2. Stratified 80/20 train-test split **before** fitting, so TF-IDF does not leak test data.
3. TF-IDF (20,000 features, 1-2 word phrases) inside a scikit-learn Pipeline.
4. Compared three models and deployed Logistic Regression because it gives probabilities for the confidence bar.

## Results

| Model                          | Accuracy | Macro-F1 |
| ------------------------------ | -------- | -------- |
| Linear SVM                     | 96.05%   | 0.9601   |
| Logistic Regression (deployed) | 94.99%   | 0.9494   |
| Naive Bayes                    | 86.78%   | 0.8670   |

Logistic Regression: ROC-AUC **0.988**, 3-fold CV macro-F1 **0.9425 (+/- 0.0018)**.

## Limitations

The top predictive words show the model partly learns **source and writing style**, not truth.
Label 0 (real) is driven by words like "reuters", "said" and "washington reuters".
Label 1 (fake) is driven by words like "watch", "breaking", "video" and "image".
It does not verify facts, so treat results as a style-based signal, not a fact-check.

## Run locally

```bash
# Backend
cd backend
pip install -r requirements.txt
python train.py            # needs fake_news.csv in backend/
uvicorn main:app --reload  # http://localhost:8000/docs

# Frontend (new terminal)
cd frontend
npm install
npm run dev                # http://localhost:5173
```

## Tech stack

Python, pandas, scikit-learn, FastAPI, React, Vite
