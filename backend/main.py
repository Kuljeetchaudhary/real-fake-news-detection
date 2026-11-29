import re
import string

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Fake News Detector API")

# Tighten this to your real frontend URL after deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

bundle = joblib.load("model.joblib")
model = bundle["model"]
REAL_LABEL = bundle["real_label"]

_punct = str.maketrans("", "", string.punctuation)


def clean(text: str) -> str:
    text = text.lower().translate(_punct)
    text = re.sub(r"\d+", "", text)
    return " ".join(text.split())


class News(BaseModel):
    title: str = ""
    text: str


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(news: News):
    content = clean(f"{news.title} {news.text}")
    if len(content.split()) < 20:
        raise HTTPException(
            status_code=400,
            detail="Please enter at least 20 words for a reliable prediction.",
        )

    proba = model.predict_proba([content])[0]
    classes = list(model.classes_)
    p_real = float(proba[classes.index(REAL_LABEL)])
    is_real = p_real >= 0.5

    return {
        "label": "Real" if is_real else "Fake",
        "confidence": round((p_real if is_real else 1 - p_real) * 100, 2),
        "real_probability": round(p_real * 100, 2),
    }
