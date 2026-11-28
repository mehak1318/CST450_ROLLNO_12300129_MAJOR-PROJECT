import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from data_preprocessing import X, preprocessor

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# Import Preprocessed Data

from data_preprocessing import X_train, X_test, y_train, y_test


# 1. Logistic Regression Model

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Logistic Regression Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# 2. Decision Tree Model

decision_tree = DecisionTreeClassifier(random_state=42)

decision_tree.fit(X_train, y_train)

print("\nDecision Tree model trained successfully!")

dt_pred = decision_tree.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("Decision Tree Accuracy:", dt_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, dt_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_pred))


# 3. Random Forest Model

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")

rf_pred = random_forest.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:", rf_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))


# 4. Support Vector Machine (SVM)

svm_model = SVC(
    kernel="rbf",
    probability=True,
    random_state=42
)

svm_model.fit(X_train, y_train)

print("\nSVM model trained successfully!")

svm_pred = svm_model.predict(X_test)

svm_accuracy = accuracy_score(y_test, svm_pred)

print("SVM Accuracy:", svm_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, svm_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, svm_pred))


# 5. Model Performance Comparison

results = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "SVM"
    ],

    "Accuracy": [
        accuracy_score(y_test, y_pred),
        accuracy_score(y_test, dt_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, svm_pred)
    ],

    "Precision": [
        precision_score(y_test, y_pred),
        precision_score(y_test, dt_pred),
        precision_score(y_test, rf_pred),
        precision_score(y_test, svm_pred)
    ],

    "Recall": [
        recall_score(y_test, y_pred),
        recall_score(y_test, dt_pred),
        recall_score(y_test, rf_pred),
        recall_score(y_test, svm_pred)
    ],

    "F1-Score": [
        f1_score(y_test, y_pred),
        f1_score(y_test, dt_pred),
        f1_score(y_test, rf_pred),
        f1_score(y_test, svm_pred)
    ]
})

print("\nModel Performance Comparison:")
print(results.round(4))


# 6. Model Accuracy Comparison Graph

plt.figure(figsize=(10, 5))

sns.barplot(
    x="Model",
    y="Accuracy",
    data=results
)

plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()
# ROC-AUC Curve Comparison

models = {
    "Logistic Regression": model,
    "Decision Tree": decision_tree,
    "Random Forest": random_forest,
    "SVM": svm_model
}

plt.figure(figsize=(10, 6))

print("\nROC-AUC Score Comparison:")

for name, ml_model in models.items():

    # Predict churn probability
    y_prob = ml_model.predict_proba(X_test)[:, 1]

    # Calculate ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    # Calculate AUC Score
    auc_score = roc_auc_score(y_test, y_prob)

    print(name, "ROC-AUC Score:", round(auc_score, 4))

    # Plot ROC Curve
    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_score:.4f})"
    )

# Random prediction baseline
plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-AUC Curve Comparison")
plt.legend(loc="lower right")
plt.grid()
plt.tight_layout()
plt.show()
# 5-Fold Cross-Validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

X_train_raw = X.loc[y_train.index]

cv_results = []

print("\nCross-Validation Results:")

for name, ml_model in models.items():

    print("Running Cross-Validation for:", name, flush=True)

    classifier = clone(ml_model)

    if name == "SVM":
        classifier.set_params(probability=False)

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])

    scores = cross_val_score(
        pipeline,
        X_train_raw,
        y_train,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    cv_results.append({
        "Model": name,
        "Mean Accuracy": scores.mean(),
        "Standard Deviation": scores.std()
    })

cv_df = pd.DataFrame(cv_results)

print("\nFinal Cross-Validation Comparison:")
print(cv_df.round(4))
# Best Model Selection

best_model = model

print("\nSelected Best Model: Logistic Regression")

# Combine fitted preprocessing and trained model

final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", best_model)
])

# Save final prediction pipeline

joblib.dump(final_pipeline, "churn_model.pkl")

print("Best Model saved successfully!")
print("Machine Learning phase completed!")