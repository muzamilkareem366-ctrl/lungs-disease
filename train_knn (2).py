"""
Train a KNN model for the Lung Cancer Survey dataset.
Run:
    pip install -r requirements.txt
    python train_knn.py --data "survey lung cancer.csv"
"""
import argparse
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = [
    "GENDER", "AGE", "SMOKING", "YELLOW_FINGERS", "ANXIETY",
    "PEER_PRESSURE", "CHRONIC DISEASE", "FATIGUE", "ALLERGY",
    "WHEEZING", "ALCOHOL CONSUMING", "COUGHING",
    "SHORTNESS OF BREATH", "SWALLOWING DIFFICULTY", "CHEST PAIN"
]
TARGET = "LUNG_CANCER"
MODEL_FILE = "lung_cancer_knn.pkl"

def prepare_dataframe(df):
    """Normalize common column/value variations in the Kaggle survey CSV."""
    df = df.copy()
    df.columns = [str(col).strip().upper() for col in df.columns]

    missing = [col for col in FEATURES + [TARGET] if col not in df.columns]
    if missing:
        raise ValueError(
            "CSV is missing these required columns: " + ", ".join(missing) +
            ". Please use the Lung Cancer Survey CSV dataset."
        )

    df = df[FEATURES + [TARGET]].copy()
    df["GENDER"] = df["GENDER"].astype(str).str.strip().str.upper()
    df["GENDER"] = df["GENDER"].replace({
        "M": "Male", "F": "Female", "MALE": "Male", "FEMALE": "Female"
    })

    # Dataset convention: 1 = No, 2 = Yes. Also accept text Yes/No.
    for col in FEATURES:
        if col not in ("GENDER", "AGE"):
            raw = df[col].astype(str).str.strip().str.upper()
            df[col] = raw.map({
                "YES": 2, "Y": 2, "TRUE": 2,
                "NO": 1, "N": 1, "FALSE": 1
            }).fillna(pd.to_numeric(df[col], errors="coerce"))
        elif col == "AGE":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    target = df[TARGET].astype(str).str.strip().str.upper()
    df[TARGET] = target.map({"YES": 1, "NO": 0, "1": 1, "0": 0})
    df = df.drop_duplicates().dropna(subset=[TARGET])
    if df.empty:
        raise ValueError("No usable rows found. Check the LUNG_CANCER column values (YES/NO).")
    if df[TARGET].nunique() < 2:
        raise ValueError("The LUNG_CANCER column must contain both YES and NO examples.")
    return df

def build_model():
    numeric_features = [c for c in FEATURES if c != "GENDER"]
    preprocessing = ColumnTransformer(
        transformers=[
            ("gender", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), ["GENDER"]),
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]), numeric_features)
        ]
    )
    return Pipeline([
        ("preprocess", preprocessing),
        ("knn", KNeighborsClassifier(n_neighbors=2))
    ])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="survey lung cancer.csv")
    parser.add_argument("--output", default=MODEL_FILE)
    args = parser.parse_args()

    df = prepare_dataframe(pd.read_csv(args.data))
    X, y = df[FEATURES], df[TARGET].astype(int)

    # Stratification can fail for tiny classes; fall back safely.
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

    model = build_model()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print(f"Test accuracy: {accuracy_score(y_test, pred) * 100:.2f}%")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, pred))
    print("\nClassification Report:\n", classification_report(
        y_test, pred, labels=[0, 1], target_names=["NO", "YES"], zero_division=0
    ))

    # Refit using all records for the final app model.
    model.fit(X, y)
    joblib.dump({"model": model, "features": FEATURES}, args.output)
    print(f"\nModel saved successfully: {args.output}")

if __name__ == "__main__":
    main()
