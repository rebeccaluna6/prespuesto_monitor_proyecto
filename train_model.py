"""Train and save the Streamlit model using the compact official dataset."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from prepare_data import CATEGORICAL_FEATURES


NUMERIC_FEATURES = [
    "monto_aprobado",
    "monto_modificado",
    "monto_aprobado_mensual",
    "monto_modificado_mensual",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
LABELS = ["Rezago", "En rango", "Avance alto"]


def train(data_path: Path, model_path: Path, metrics_path: Path) -> dict:
    df = pd.read_csv(data_path, compression="gzip", low_memory=False)
    df = df.dropna(subset=FEATURES + ["nivel_avance"]).copy()
    X = df[FEATURES].copy()
    y = df["nivel_avance"].astype(str)

    # Monetary values have a long-tailed distribution and may include accounting
    # adjustments. Signed log1p preserves their sign while reducing scale effects.
    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(X[column], errors="coerce").fillna(0)
        X[column] = np.sign(values) * np.log1p(np.abs(values))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    min_samples_leaf=3,
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))
    report = classification_report(
        y_test, predictions, labels=LABELS, output_dict=True, zero_division=0
    )
    metrics = {
        "accuracy": accuracy,
        "accuracy_percent": round(accuracy * 100, 2),
        "rows_total": int(len(df)),
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "labels": LABELS,
        "class_distribution": y.value_counts(normalize=True).reindex(LABELS).fillna(0).round(4).to_dict(),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=LABELS).tolist(),
        "target_note": "Project-defined bands based on monto_pagado / monto_modificado; not official SHCP categories.",
        "features": FEATURES,
        "random_state": 42,
        "test_size": 0.20,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Accuracy de prueba: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Matriz de confusión (orden {LABELS}):")
    print(confusion_matrix(y_test, predictions, labels=LABELS))
    print(f"Modelo guardado en: {model_path}")
    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/presupuesto_limpio.csv.gz"))
    parser.add_argument("--model", type=Path, default=Path("models/modelo_presupuesto.joblib"))
    parser.add_argument("--metrics", type=Path, default=Path("models/metricas.json"))
    args = parser.parse_args()
    train(args.data, args.model, args.metrics)
