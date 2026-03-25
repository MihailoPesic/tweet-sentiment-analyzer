# Tweet Sentiment Analyzer

A small project I built while working through the [DeepLearning.AI NLP Specialisation](https://www.coursera.org/specializations/natural-language-processing). The first week of course 1 walks you through building a logistic regression sentiment classifier from scratch, and I thought it'd be fun to wrap it in a proper UI instead of leaving it as a notebook.

![App screenshot](screenshot.png)

---

## What it does

- Takes any text (ideally a tweet) and predicts whether the sentiment is **positive** or **negative**
- Shows a **confidence score** derived from the raw sigmoid output
- Renders a **bar chart** comparing how much the words in your input weigh on the positive side vs. the negative side in the training vocabulary
- Exposes a collapsible debug panel with the raw score, learned weights, and the preprocessed token list

## How the model works

No scikit-learn, no pre-trained embeddings — everything is implemented by hand.

1. **Preprocessing** (`process_tweet`): strips URLs, handles, hashtag symbols and stock tickers; tokenises with NLTK's `TweetTokenizer`; removes English stop-words; applies Porter stemming.

2. **Frequency dictionary** (`build_freqs`): iterates over the training corpus and counts how often each `(word, label)` pair appears.

3. **Feature extraction** (`extract_features`): represents every tweet as a 3-element vector `[1, Σ pos-freqs, Σ neg-freqs]`.

4. **Training** (`gradient_descent`): minimises binary cross-entropy with plain gradient descent for 1 500 iterations at α = 1e-9.

The dataset is the NLTK `twitter_samples` corpus — 5 000 positive and 5 000 negative tweets. I use an 80/20 split (4 000 / 1 000 per class), which gives around 99 % accuracy on the held-out test set, which honestly surprised me a bit given how simple the features are.

---

## Setup

```bash
# 1. clone the repo
git clone https://github.com/<your-username>/tweet-sentiment-analyzer.git
cd tweet-sentiment-analyzer

# 2. create a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt

# 4. run the app
streamlit run app.py
```

The first time you run it the app will download the NLTK data and train the model (~5 seconds). After that it saves `model.pkl` to disk and subsequent starts are instant.

---

## Project structure

```
.
├── app.py               # Streamlit UI
├── sentiment_model.py   # preprocessing, feature extraction, training
├── requirements.txt
└── README.md
```

---

## Things I might add later

- A batch mode where you can paste multiple tweets at once
- TSNE / PCA plot of the feature space
- Comparison against a Naive Bayes baseline
