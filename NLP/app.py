
import streamlit as st
import pickle
import re
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Amazon Review Analyzer",
    page_icon="🛒",
    layout="centered"
)


@st.cache_resource
def load_nltk_resources():
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)

    # Required by some newer NLTK versions
    try:
        nltk.download("punkt_tab", quiet=True)
    except Exception:
        pass

    return set(stopwords.words("english"))

stop_words = load_nltk_resources()


@st.cache_resource
def load_model():
    with open("review_sentiment_model.pkl", "rb") as file:
        return pickle.load(file)

try:
    loaded_model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# -------------------------------
# Text Cleaning
# -------------------------------
def clean_text(text):
    text = str(text).lower()

    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    return ' '.join(tokens)


st.title("🛒 Amazon Review Sentiment Analyzer")

st.markdown(
    "### Understand customer opinions using Machine Learning."
)

st.write(
    "Enter an Amazon product review below to analyze "
    "whether the customer sentiment is Positive or Negative."
)

st.divider()

# Review Input
review = st.text_area(
    "✍️ Enter your Amazon Review",
    placeholder="Example: This product is amazing! The quality is excellent and delivery was fast.",
    height=150
)

# Prediction Button
if st.button("Analyze Sentiment", use_container_width=True):

    if not review.strip():
        st.warning("Please enter a review first.")

    else:
        cleaned_review = clean_text(review)

        if not cleaned_review.strip():
            st.warning("Please enter a meaningful review.")

        else:
            # Model Prediction
            prediction = loaded_model.predict([cleaned_review])[0]

            st.divider()
            st.subheader("Prediction Result")

            # Handle common binary label formats
            label = str(prediction).lower()

            if label in ["1", "positive", "pos"]:
                st.success("😊 Positive Review")
                st.write("The customer has expressed a positive sentiment.")

            elif label in ["0", "negative", "neg"]:
                st.error("😞 Negative Review")
                st.write("The customer has expressed a negative sentiment.")

            else:
                st.info(f"Predicted Class: {prediction}")

            # Probability, if supported by model
            if hasattr(loaded_model, "predict_proba"):
                probabilities = loaded_model.predict_proba(
                    [cleaned_review]
                )[0]

                st.write("### Prediction Confidence")

                confidence = max(probabilities) * 100

                st.progress(float(max(probabilities)))

                st.write(f"Confidence: {confidence:.2f}%")

st.divider()

st.caption("Powered by Python, NLTK, Machine Learning and Streamlit.")
