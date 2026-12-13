# Game Review Classifier
Predicts whether a Steam review is **Recommended** or **Not Recommended** from its text alone.

## Contents
- [Why](#why)
- [Pipeline](#pipeline)
- [Dataset](#dataset)
- [Setup](#setup)
- [How to run](#how-to-run)
- [Method](#method)

## Why
Picture a small indie developer. Their game has 50 Steam reviews, and 45 are positive. Once they've read the 5 negative ones, the rest of the criticism they need is scattered across Reddit threads, Discord servers and YouTube comments, mixed in with jokes, questions and praise. Finding it means digging through everything by hand.

Those platforms don't record whether a commenter likes the game. Upvotes only show whether other readers agree with a comment. Steam reviewers state it themselves, which makes Steam reviews good training data.

**The goal:** paste in a batch of comments and get back the share of positive vs. negative feedback, with the negative comments pulled out to read first.

**Test game:** [**Muck**](https://store.steampowered.com/app/1625450/Muck/).
The code doesn't depend on the game, so another game's reviews in the same format work too.

## Pipeline
Built on the five KDD (Knowledge Discovery in Databases) stages:

| #   | Stage          | What it does                                                                                | File                                            | Owner                      |
| --- | -------------- | ------------------------------------------------------------------------------------------- | ----------------------------------------------- | -------------------------- |
| 1   | Selection      | Collect Steam reviews of Muck                                                               | `steam_muck_review.csv`                         | Hazel Nathanael Ong [@hazelnathanael](https://github.com/hazelnathanael)        |
| 2   | Preprocessing  | Remove noise: BBCode, URLs, copypasta, ASCII art, non-English, duplicates, one-word reviews | `preprocess.py`                                 | Kevin Hansen Tejawijaya [@KevinHansenT](https://github.com/KevinHansenT)    |
| 3   | Transformation | Tokenize, lemmatize, TF-IDF features                                                        | `transformation_pipeline.ipynb` *(in progress)* | Saverio Kusuma [@EmptyRiogaming](https://github.com/EmptyRiogaming)             |
| 4   | Data Mining    | Train and compare classifiers                                                               | *(in progress)*                                 | Christian Sidharta Sadewo [@Sylvoir](https://github.com/Sylvoir)  |
| 5   | Evaluation     | Score models, analyse errors                                                                | *(in progress)*                                 | Nicholas Sebastian Budiman [@Nicholas-SB](https://github.com/Nicholas-SB) |

## Dataset

| File | Reviews | Recommended / Not Recommended |
|---|---:|---|
| `steam_muck_review.csv` (raw) | 30,000 | 91% / 9% |
| `steam_muck_review_preprocessed.csv` | 14,288 | 87.5% / 12.5% |

Columns: `review` (text) and `voted_up` (True = Recommended).

## Setup
Requires Python 3.11+. Then:

```bash
git clone https://github.com/Nicholas-SB/Game-Review-Classifier.git
cd Game-Review-Classifier
python -m pip install -r requirements.txt
```

## How to run
Run from the repository root:

```bash
python preprocess.py
```

Reads `steam_muck_review.csv` and writes `steam_muck_review_preprocessed.csv` (prints `Saved 14288 reviews`). Language detection uses a fixed seed (42), so the output is identical on every run.

## Method
- **Split:** 80/20 stratified train/test split (seed 42) **before** fitting TF-IDF, so no test data leaks into the features.
- **Models:** Multinomial Naive Bayes, Logistic Regression, Linear SVM, Random Forest, XGBoost, plus a most-frequent-class baseline.
- **Validation:** 5-fold stratified cross-validation on the training set, with TF-IDF refitted inside each fold.
- **Main metric:** macro F1, with *Not Recommended* as the positive class. Accuracy, precision, recall and confusion matrices are reported too.
