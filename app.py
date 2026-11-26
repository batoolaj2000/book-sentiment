import re
from html import unescape
from pathlib import Path

import streamlit as st
import tensorflow as tf


def clean_text(text):
    text = unescape(text).lower()
    text = text.replace("’", "'")
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return " ".join(text.split())


@st.cache_resource
def load_model():
    model_path = Path(__file__).with_name("book_sentiment.keras")
    return tf.keras.models.load_model(model_path, compile=False)


st.title("Book Review Sentiment Analysis")

with st.form("review_form"):
    review = st.text_area("Enter an English book review")
    submitted = st.form_submit_button("Analyse")

if submitted:
    cleaned = clean_text(review)

    if not re.search(r"[a-z0-9]", cleaned):
        st.warning("Please enter a review with letters or numbers.")
    else:
        model = load_model()
        score = float(model(tf.constant([cleaned]), training=False).numpy()[0, 0])
        result = "Positive review" if score >= 0.5 else "Negative review"
        st.write(result)
