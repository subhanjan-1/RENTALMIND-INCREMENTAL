# Day 13 – Amazon Review Sentiment Analysis

## 1. TF-IDF + Logistic Regression Model

Built an Amazon Review Sentiment Analysis model using classical NLP techniques and Machine Learning.

- **Text Vectorization:** TF-IDF
- **N-grams:** Unigrams and Bigrams `(1, 2)`
- **Maximum Features:** 50,000
- **Minimum Document Frequency:** 2
- **Classification Algorithm:** Logistic Regression
- **Maximum Iterations:** 1,000

**Model Performance:**

| Metric | Score |
|---|---:|
| Accuracy | 87.62% |
| Precision | 87.73% |
| Recall | 87.62% |
| F1-Score | 87.62% |

The model classifies customer reviews into Positive and Negative sentiment categories.

## 2. Streamlit Deployment

Developed an interactive Streamlit application where users can enter Amazon product reviews and instantly receive sentiment predictions.

**Live Application:** [Amazon Review Sentiment Analyzer](https://rentalmind-incremental-nlp.streamlit.app/)

**Run Locally:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Tech Stack:** Python, NLTK, Scikit-learn, TF-IDF, Logistic Regression, Streamlit.