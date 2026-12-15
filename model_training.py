
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, f1_score


# 1. Load dataset
df = pd.read_csv("steam_muck_review_preprocessed.csv")

X = df["review"]
y = df["voted_up"].map({True: 0, False: 1})

print("Total reviews:", len(df))
print("Class distribution:")
print(y.value_counts())


# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# 3. Define classification models
models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Multinomial Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric="logloss"
    )
}


# 4. Train and test each model
trained_models = {}
predictions = {}
results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Baseline does not require TF-IDF
    if name == "Dummy Classifier":
        pipeline = model
    else:
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", model)
        ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Generate predictions
    y_pred = pipeline.predict(X_test)

    # Store trained model and predictions
    trained_models[name] = pipeline
    predictions[name] = y_pred

    # Initial performance check
    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    })

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))


# 5. Display model comparison
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.sort_values(
        by="Macro F1",
        ascending=False
    ).to_string(index=False)
)
