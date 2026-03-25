import re
import string
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TweetTokenizer


def process_tweet(tweet):
    stemmer = PorterStemmer()
    stopwords_english = stopwords.words('english')

    tweet = re.sub(r'\$\w*', '', tweet)
    tweet = re.sub(r'^RT[\s]+', '', tweet)
    tweet = re.sub(r'https?://.*[\r\n]*', '', tweet)
    tweet = re.sub(r'#', '', tweet)

    tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
    tokens = tokenizer.tokenize(tweet)

    clean = []
    for word in tokens:
        if word not in stopwords_english and word not in string.punctuation:
            clean.append(stemmer.stem(word))

    return clean


def build_freqs(tweets, ys):
    yslist = np.squeeze(ys).tolist()
    freqs = {}
    for y, tweet in zip(yslist, tweets):
        for word in process_tweet(tweet):
            pair = (word, y)
            freqs[pair] = freqs.get(pair, 0) + 1
    return freqs


def extract_features(tweet, freqs):
    # feature vector: [bias, sum of positive freqs, sum of negative freqs]
    words = process_tweet(tweet)
    x = np.zeros(3)
    x[0] = 1

    for word in words:
        x[1] += freqs.get((word, 1.0), 0)
        x[2] += freqs.get((word, 0.0), 0)

    return x[np.newaxis, :]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def gradient_descent(X, Y, theta, alpha, num_iters):
    m = X.shape[0]
    for _ in range(num_iters):
        z = np.dot(X, theta)
        h = sigmoid(z)
        J = (-1 / m) * (np.dot(Y.T, np.log(h)) + np.dot((1 - Y).T, np.log(1 - h)))
        theta -= (alpha / m) * np.dot(X.T, h - Y)

    return float(J.item()), theta


def train(pos_tweets, neg_tweets, alpha=1e-9, num_iters=1500):
    # 4000/1000 train/test split
    train_pos = pos_tweets[:4000]
    train_neg = neg_tweets[:4000]

    train_x = train_pos + train_neg
    train_y = np.append(
        np.ones((len(train_pos), 1)),
        np.zeros((len(train_neg), 1)),
        axis=0,
    )

    freqs = build_freqs(train_x, train_y)

    X = np.zeros((len(train_x), 3))
    for i, tweet in enumerate(train_x):
        X[i, :] = extract_features(tweet, freqs)

    theta = np.zeros((3, 1))
    J, theta = gradient_descent(X, train_y, theta, alpha, num_iters)

    print(f"training done, final cost: {J:.6f}")
    return freqs, theta


def predict(tweet, freqs, theta):
    x = extract_features(tweet, freqs)
    return float(sigmoid(np.dot(x, theta)).item())
