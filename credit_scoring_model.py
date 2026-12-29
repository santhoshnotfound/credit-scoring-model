"""
CodeAlpha Task 1: Credit Scoring Model
Dataset: German Credit (OpenML credit-g)
Models: Logistic Regression and Random Forest

Install: py -m pip install pandas scikit-learn matplotlib
Run: py credit_scoring_model.py

An internet connection is needed to fetch the dataset on first run.
For educational use only; not a real credit approval system.
"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay

def main():
    print("Loading German Credit dataset from OpenML...")
    dataset = fetch_openml(name="credit-g", version=1, as_frame=True)
    X = dataset.data
    y = dataset.target.astype(str).str.lower().map({"bad": 0, "good": 1})
    if y.isna().any():
        raise ValueError("Unexpected target labels in dataset.")

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    preprocess = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, random_state=42, class_weight="balanced"
        )
    }

    print("Dataset shape:", X.shape)
    for name, classifier in models.items():
        model = Pipeline([("preprocessing", preprocess), ("classifier", classifier)])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        print("\n" + "=" * 55)
        print(name)
        print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
        print(f"ROC-AUC: {roc_auc_score(y_test, prob):.4f}")
        print(classification_report(
            y_test, pred, target_names=["Bad credit", "Good credit"], zero_division=0
        ))
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=["Bad credit", "Good credit"],
            cmap="Blues", values_format="d"
        )
        plt.title(name + " - Confusion Matrix")
        plt.tight_layout()
        plt.show()

    print("Note: This model is for learning and demonstration only.")

if __name__ == "__main__":
    main()
