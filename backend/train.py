# %% [markdown]
# # Fake News Detection: TF-IDF + Logistic Regression
# Run top to bottom (works as a script, or cell-by-cell in VS Code / Jupyter).
# Put your Kaggle file next to this script as `fake_news.csv`
# (columns: Unnamed: 0, title, text, label).

# %% Imports
import re
import string

import joblib
import matplotlib

matplotlib.use("Agg")  # saves charts to files; remove this line in Jupyter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# %% Config
# IMPORTANT: check the sample printout below, then set this.
# The dataset description says 1 = Real, but many copies of this dataset
# are the other way round. If the "label 1" samples look like fake news
# (all caps, conspiracy, clickbait), change this to 0.
REAL_LABEL = 0

# %% 1. Load data
df = pd.read_csv("fake_news.csv")
print("Shape:", df.shape)
print(df.isnull().sum())

# %% 2. Clean data
df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.dropna()
df = df.drop_duplicates()
print("After cleaning:", df.shape)
print(df["label"].value_counts(normalize=True) * 100)

# %% 3. Label sanity check (READ THIS OUTPUT)
for lab in [0, 1]:
    print(f"\n===== 5 samples with label {lab} =====")
    for t in df[df["label"] == lab]["title"].sample(5, random_state=1):
        print(" -", t[:110])

# %% 4. EDA charts
counts = df["label"].value_counts().sort_index()
names = ["Real" if i == REAL_LABEL else "Fake" for i in counts.index]

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(names, counts.values, color=["#4c78a8", "#e45756"])
ax[0].set_title("Fake vs Real News")
ax[0].set_ylabel("Articles")
ax[1].pie(counts.values, labels=names, autopct="%1.1f%%", startangle=90)
ax[1].set_title("Class distribution")
plt.tight_layout()
plt.savefig("eda_distribution.png", dpi=150)

# %% 5. Text preprocessing
df["content"] = df["title"] + " " + df["text"]

_punct = str.maketrans("", "", string.punctuation)


def clean(text: str) -> str:
    text = text.lower().translate(_punct)
    text = re.sub(r"\d+", "", text)
    return " ".join(text.split())


df["content"] = df["content"].apply(clean)
df = df[df["content"] != ""]

# %% 6. Train / test split (stratified) BEFORE any fitting, so no leakage
X_train, X_test, y_train, y_test = train_test_split(
    df["content"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)
print("Train:", len(X_train), "Test:", len(X_test))


# %% 7. Compare models (each is a Pipeline, so TF-IDF is fit on train only)
def make_pipe(clf):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=3,
                ),
            ),
            ("clf", clf),
        ]
    )


candidates = {
    "Logistic Regression": make_pipe(LogisticRegression(max_iter=1000)),
    "Linear SVM": make_pipe(LinearSVC()),
    "Naive Bayes": make_pipe(MultinomialNB()),
}

rows = []
for name, pipe in candidates.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    rows.append(
        {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "f1_macro": f1_score(y_test, pred, average="macro"),
        }
    )
results = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
print("\nModel comparison:\n", results.round(4).to_string(index=False))

# %% 8. Final model: Logistic Regression (gives probabilities for the app)
model = candidates["Logistic Regression"]
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print(f"\nTest accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
print(classification_report(y_test, y_pred, target_names=["label 0", "label 1"]))

cv = cross_val_score(model, X_train, y_train, cv=3, scoring="f1_macro", n_jobs=-1)
print(f"3-fold CV macro-F1: {cv.mean():.4f} (+/- {cv.std():.4f})")

fig, ax = plt.subplots(figsize=(5, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["label 0", "label 1"], cmap="Blues", ax=ax
)
ax.set_title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

# %% 9. What is the model actually learning? (check for source leakage)
tfidf = model.named_steps["tfidf"]
clf = model.named_steps["clf"]
vocab = np.array(tfidf.get_feature_names_out())
order = np.argsort(clf.coef_[0])
print("\nTop words pushing toward label 0:", list(vocab[order[:15]]))
print("Top words pushing toward label 1:", list(vocab[order[-15:]]))
print(
    "If you see publisher names (e.g. 'reuters'), note in your README that "
    "the model partly learns source style, not just truthfulness."
)

# %% 10. Save the model
joblib.dump({"model": model, "real_label": REAL_LABEL}, "model.joblib")
print("\nSaved model.joblib")
