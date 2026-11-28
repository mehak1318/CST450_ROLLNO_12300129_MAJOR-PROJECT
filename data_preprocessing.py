# Import Required Libraries

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# Step 1: Load Dataset

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset loaded successfully!")


# Step 2: Separate Features and Target Variable

X = df.drop(["Churn", "customerID"], axis=1)

y = df["Churn"]


# Step 3: Convert Target Variable into Numerical Form

y = y.map({"Yes": 1, "No": 0})


# Step 4: Convert TotalCharges into Numerical Format

X["TotalCharges"] = pd.to_numeric(
    X["TotalCharges"],
    errors="coerce"
)


# Step 5: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train-Test Split completed successfully!")

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# Step 6: Identify Numerical and Categorical Columns

numerical_columns = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_columns = [
    col for col in X.columns
    if col not in numerical_columns
]


# Step 7: Numerical Preprocessing

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Step 8: Categorical Preprocessing

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Step 9: Combine Preprocessing Pipelines

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])


# Step 10: Apply Preprocessing

X_train = preprocessor.fit_transform(X_train)

X_test = preprocessor.transform(X_test)


# Step 11: Display Final Data Shape

print("\nAfter Data Preprocessing:")

print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)

print("y_train Shape:", y_train.shape)
print("y_test Shape:", y_test.shape)


# Step 12: Save Preprocessor

joblib.dump(preprocessor, "preprocessor.pkl")

print("\nPreprocessor saved successfully!")

print("Data preprocessing completed successfully!")