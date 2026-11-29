# Fake News Detector (ML + FastAPI + React)

Classifies a news article as Real or Fake using TF-IDF (1-2 grams) and Logistic Regression
trained on a Kaggle fake-news dataset (~63K articles after cleaning).

## Run it
```bash
# 1. Train (put fake_news.csv inside backend/)
cd backend
pip install -r requirements.txt
python train.py            # read the label sanity check, set REAL_LABEL if needed
uvicorn main:app --reload  # API on http://localhost:8000

# 2. Frontend (new terminal)
cd frontend
npm install
npm run dev                # http://localhost:5173
```

## Deploy
- Backend: Render / Railway / Hugging Face Spaces / your own VPS behind Nginx
  (start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`)
- Frontend: Vercel / Netlify, with env var `VITE_API_URL=<your backend URL>`

## Results
Add your final accuracy, ROC-AUC, confusion matrix and model comparison table here.

## Limitations
The model learns writing patterns in this dataset (and possibly publisher style).
It does not verify facts.
