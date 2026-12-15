
import re

from nltk.tag import pos_tag
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords


lemmatizer = WordNetLemmatizer()

eng_stopwords = set(stopwords.words("english")) - {
    "no", "not", "nor"
}


def get_tag(tag):
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("R"):
        return "r"
    return "n"


def preprocess_sentence(text):
    text = re.sub(r"♥+", " censored ", text.lower())

    tokens = word_tokenize(text)

    tokens = [
        "not" if t == "n't" else t
        for t in tokens
    ]

    tokens = [
        t for t in tokens
        if t.isalpha() and t not in eng_stopwords
    ]

    return [
        lemmatizer.lemmatize(w, get_tag(t))
        for w, t in pos_tag(tokens)
    ]
