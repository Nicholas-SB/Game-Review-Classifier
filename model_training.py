import pandas as pd
from transformation import preprocess_sentence
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_val_score
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import joblib
import os
import json

# 1. Load dataset
df = pd.read_csv(
    "steam_muck_review_preprocessed.csv"
).dropna(subset=["review"])

# Apply text transformation
print("Transforming reviews...")

df["clean"] = df["review"].apply(
    lambda t: " ".join(preprocess_sentence(t))
)

# Remove empty transformed reviews
df = df[df["clean"].str.strip() != ""]

X = df["clean"]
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

# Define 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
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

# Define hyperparameters for tuning
param_grids = {
    "Multinomial Naive Bayes": {
        "classifier__alpha": [0.01, 0.1, 0.5, 1.0],
        "classifier__fit_prior": [True, False]
    },

    "Logistic Regression": {
        "classifier__C": [0.1, 1, 10],
        "classifier__class_weight": [None, "balanced"]
    },

    "Linear SVM": {
        "classifier__C": [0.1, 1, 10],
        "classifier__class_weight": [None, "balanced"]
    },

    "Random Forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 30],
        "classifier__class_weight": [None, "balanced"]
    },

    "XGBoost": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [3, 6],
        "classifier__learning_rate": [0.1, 0.3],
        "classifier__scale_pos_weight": [1, 7]
    }
}

# 4. Train and test each model
trained_models = {}
predictions = {}
results = []
best_parameters = {}
confusion_matrices = {}

os.makedirs("trained_models", exist_ok=True)
os.makedirs("evaluation_results", exist_ok=True)

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Baseline does not require TF-IDF
    if name == "Dummy Classifier":
        pipeline = model
    else:
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=2000,
                ngram_range=(1, 2)
            )),
            ("classifier", model)
        ])

    # Train model with 5-fold cross-validation
    if name == "Dummy Classifier":

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro"
        )

        cv_f1 = cv_scores.mean()
        pipeline.fit(X_train, y_train)

    else:

        grid_search = GridSearchCV(
            pipeline,
            param_grids[name],
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        pipeline = grid_search.best_estimator_
        cv_f1 = grid_search.best_score_

        print("Best parameters:", grid_search.best_params_)
        best_parameters[name] = grid_search.best_params_

    print("CV Macro F1:", round(cv_f1, 4))

    # Generate predictions
    y_pred = pipeline.predict(X_test)

    # Store trained model and predictions
    trained_models[name] = pipeline
    predictions[name] = y_pred

    # Save trained model
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        f"trained_models/{filename}.joblib"
    )

    print("Model saved:", filename)

    # Evaluate model performance
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )

    macro_f1 = f1_score(y_test, y_pred, average="macro")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    confusion_matrices[name] = cm.tolist()
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro F1": macro_f1,
        "CV Macro F1": cv_f1
    })

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Confusion Matrix:")
    print(cm)


# 5. Display model comparison
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.sort_values(
        by="Macro F1",
        ascending=False
    ).to_string(index=False)
)

# 6. Export evaluation results

# Save model comparison
results_df.sort_values(
    by="Macro F1",
    ascending=False
).to_csv(
    "evaluation_results/model_results.csv",
    index=False
)

# Save best hyperparameters
with open("evaluation_results/best_parameters.json", "w") as f:
    json.dump(best_parameters, f, indent=4)

# Save confusion matrices
with open("evaluation_results/confusion_matrices.json", "w") as f:
    json.dump(confusion_matrices, f, indent=4)

# Save individual test predictions
prediction_df = pd.DataFrame({
    "review": df.loc[X_test.index, "review"],
    "clean": X_test,
    "actual_label": y_test
})

for name, y_pred in predictions.items():
    prediction_df[name] = y_pred

prediction_df.to_csv(
    "evaluation_results/model_predictions.csv",
    index=False
)

print("\nAll evaluation results saved successfully.")