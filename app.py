import os
import pickle

import altair as alt
import nltk
import pandas as pd
import streamlit as st

from sentiment_model import predict, process_tweet, train

nltk.download("twitter_samples", quiet=True)
nltk.download("stopwords", quiet=True)

from nltk.corpus import twitter_samples

MODEL_CACHE = "model.pkl"


@st.cache_resource(show_spinner=False)
def load_model():
    if os.path.exists(MODEL_CACHE):
        with open(MODEL_CACHE, "rb") as f:
            return pickle.load(f)

    pos = twitter_samples.strings("positive_tweets.json")
    neg = twitter_samples.strings("negative_tweets.json")
    freqs, theta = train(pos, neg)

    with open(MODEL_CACHE, "wb") as f:
        pickle.dump((freqs, theta), f)

    return freqs, theta


def word_counts(tweet, freqs):
    words = process_tweet(tweet)
    pos = sum(freqs.get((w, 1.0), 0) for w in words)
    neg = sum(freqs.get((w, 0.0), 0) for w in words)
    return int(pos), int(neg)


st.set_page_config(page_title="Tweet Sentiment Analyzer", layout="centered")

with st.sidebar:
    st.header("How it works")
    st.write(
        "Logistic regression trained from scratch on the NLTK twitter_samples corpus "
        "(5k positive + 5k negative tweets). No sklearn."
    )
    st.write(
        "Each tweet is cleaned and stemmed, then turned into a 3-value feature vector: "
        "bias, sum of positive word frequencies, sum of negative word frequencies. "
        "Gradient descent learns the weights."
    )
    st.caption("Based on the DeepLearning.AI NLP Specialization, course 1 week 1.")

st.title("Tweet Sentiment Analyzer")
st.write("Type a tweet below and see whether the model thinks it's positive or negative.")

with st.spinner("Loading model..."):
    freqs, theta = load_model()

tweet_input = st.text_area(
    label="Your tweet",
    placeholder="e.g. I absolutely love this  or  This is the worst thing ever",
    height=100,
)

if st.button("Analyze", type="primary", use_container_width=True):
    text = tweet_input.strip()
    if not text:
        st.warning("Please enter some text first.")
    else:
        score = predict(text, freqs, theta)

        if score >= 0.5:
            sentiment = "Positive"
            confidence = score
        else:
            sentiment = "Negative"
            confidence = 1.0 - score

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Sentiment", sentiment)
        with col2:
            st.metric("Confidence", f"{confidence:.1%}")

        pos_cnt, neg_cnt = word_counts(text, freqs)

        st.subheader("Word frequency breakdown")

        if pos_cnt == 0 and neg_cnt == 0:
            st.info("No words from this tweet appeared in the training vocabulary.")
        else:
            chart_df = pd.DataFrame({
                "Category": ["Positive", "Negative"],
                "Frequency": [pos_cnt, neg_cnt],
            })
            chart = (
                alt.Chart(chart_df)
                .mark_bar()
                .encode(
                    x=alt.X("Category:N", sort=["Positive", "Negative"], axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Frequency:Q"),
                    color=alt.Color(
                        "Category:N",
                        scale=alt.Scale(
                            domain=["Positive", "Negative"],
                            range=["#4CAF50", "#F44336"],
                        ),
                        legend=None,
                    ),
                )
                .properties(height=300)
            )
            st.altair_chart(chart, use_container_width=True)

        with st.expander("Details"):
            st.write(f"Raw score: `{score:.6f}`")
            st.write(f"Weights (bias, pos, neg): `{theta.flatten().tolist()}`")
            st.write(f"Tokens: `{process_tweet(text)}`")

st.markdown("---")
st.caption("NLTK twitter_samples · logistic regression from scratch")
