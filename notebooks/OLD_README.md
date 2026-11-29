# Real vs Fake News Detection using Machine Learning

## 📌 Project Overview
Fake news spreads rapidly across social media and online platforms, making it critical to distinguish between authentic and false information. This project builds a Machine Learning pipeline to automatically classify news articles as **Real (1)** or **Fake (0)** based on news titles and article content.

## 🎯 Objectives
- Preprocess and clean textual news data.
- Extract numerical features using **TF-IDF Vectorization**.
- Train a **Logistic Regression** classifier for text classification.
- Evaluate model performance using Accuracy Score, Confusion Matrix, and Classification Report.

## 📊 Dataset Information
- **Dataset Source:** [Fake News Detection Dataset on Kaggle](https://www.kaggle.com/datasets/mahdimashayekhi/fake-news-detection-dataset)
- **Key Columns:**
  - `title`: Headline of the news article
  - `text`: Complete content of the news article
  - `label`: Target variable (`0` → Fake News, `1` → Real News)
- **Setup Instruction:** Download `fake_news.csv` from Kaggle and place it in the project root directory before running the notebook.

## 🛠️ Project Workflow
1. **Data Loading & Exploratory Data Analysis (EDA):** Checked dataset shape, missing values, duplicates, and visualized target label distributions using bar and pie charts.
2. **Text Preprocessing:** Combined title and text features, lowercased all text, and removed punctuation, numbers, and extra whitespaces.
3. **Feature Engineering & Data Split:** Converted processed text into TF-IDF numerical vectors and split data into **80% Training** and **20% Testing** sets.
4. **Model Training & Evaluation:** Trained a **Logistic Regression** model and evaluated it using Accuracy Score, Confusion Matrix, Classification Report, and Accuracy Visualizations.

## 💻 Tech Stack
- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Scikit-Learn
- **Algorithms & Techniques:** TF-IDF Vectorization, Logistic Regression Classification


## Future scope
** Currently, my project uses TF-IDF and Logistic Regression for fake news classification. In the future, it can be deployed as a web application using Streamlit or Flask. The system can also be improved by using advanced NLP and deep-learning models, adding multilingual support, URL-based news analysis, explainable AI, confidence scores, and continuous retraining with newly available data.
