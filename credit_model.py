"""Utilidades compartidas para entrenar y servir el modelo de crédito HMDA."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET = "Ds7_2"
SOURCE_COLUMNS = [
    TARGET,
    "Hombre",
    "Mujer",
    "s17",
    "Ds23a_1",
    "Ds23a_2",
    "Ds23a_3",
    "s45",
    "Ratio_Deuda_Ingreso_Real",
]
MODEL_FEATURES = [
    "Hombre",
    "s17",
    "Ds23a_2",
    "Ds23a_3",
    "s45",
    "Ratio_Deuda_Ingreso_Real",
]
NUMERIC_FEATURES = ["s17", "s45", "Ratio_Deuda_Ingreso_Real"]
BINARY_FEATURES = ["Hombre", "Ds23a_2", "Ds23a_3"]

BATCH_COLUMNS = {
    "sexo": "Sexo del solicitante",
    "income": "Ingreso anual (miles de dólares)",
    "marital": "Estado civil",
    "housing": "Gasto de vivienda sobre ingresos (%)",
    "debt": "Obligaciones totales sobre ingresos (%)",
}

FEATURE_LABELS = {
    "Hombre": "Hombre (referencia: mujer)",
    "s17": "Ingreso anual del solicitante",
    "Ds23a_2": "No casado (referencia: casado)",
    "Ds23a_3": "Separado (referencia: casado)",
    "s45": "Gasto de vivienda sobre ingresos",
    "Ratio_Deuda_Ingreso_Real": "Obligaciones totales sobre ingresos",
}


@dataclass(frozen=True)
class CleaningReport:
    rows_original: int
    rows_model: int
    rows_removed: int
    missing_codes_replaced: int
    invalid_sex_rows: int
    invalid_marital_rows: int
    invalid_target_rows: int
    impossible_numeric_values: int

    def as_dict(self) -> dict[str, int]:
        return self.__dict__.copy()


def _normalise_text(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value).strip().casefold())
    return "".join(char for char in text if not unicodedata.combining(char))


def clean_training_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, CleaningReport]:
    """Valida categorías, convierte sentinelas y prepara X/y sin imputar medianas."""
    missing = [column for column in SOURCE_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"Faltan columnas obligatorias: {', '.join(missing)}")

    frame = raw[SOURCE_COLUMNS].copy()
    for column in SOURCE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    near_sentinel = pd.DataFrame(False, index=frame.index, columns=SOURCE_COLUMNS)
    for column in SOURCE_COLUMNS:
        near_sentinel[column] = frame[column].between(999_000, 1_001_000)
    sentinel_count = int(near_sentinel.sum().sum())
    frame = frame.mask(near_sentinel)

    binary_columns = [TARGET, "Hombre", "Mujer", "Ds23a_1", "Ds23a_2", "Ds23a_3"]
    binary_valid = frame[binary_columns].isin([0, 1]).all(axis=1)
    target_valid = frame[TARGET].isin([0, 1])
    sex_valid = frame[["Hombre", "Mujer"]].sum(axis=1, min_count=2).eq(1)
    marital_valid = frame[["Ds23a_1", "Ds23a_2", "Ds23a_3"]].sum(axis=1, min_count=3).eq(1)

    impossible = pd.DataFrame(False, index=frame.index, columns=NUMERIC_FEATURES)
    impossible["s17"] = frame["s17"].lt(0)
    impossible["s45"] = frame["s45"].lt(0) | frame["s45"].gt(300)
    impossible["Ratio_Deuda_Ingreso_Real"] = (
        frame["Ratio_Deuda_Ingreso_Real"].lt(0)
        | frame["Ratio_Deuda_Ingreso_Real"].gt(300)
    )
    impossible_count = int(impossible.sum().sum())
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].mask(impossible)

    valid_rows = binary_valid & target_valid & sex_valid & marital_valid
    cleaned = frame.loc[valid_rows].copy()
    y = cleaned[TARGET].astype(int)
    X = cleaned[MODEL_FEATURES].copy()

    if y.nunique() != 2:
        raise ValueError("La variable objetivo debe contener las clases 0 y 1.")
    if len(X) < 50:
        raise ValueError("No hay suficientes registros válidos para entrenar el modelo.")

    report = CleaningReport(
        rows_original=len(raw),
        rows_model=len(cleaned),
        rows_removed=int((~valid_rows).sum()),
        missing_codes_replaced=sentinel_count,
        invalid_sex_rows=int((~sex_valid).sum()),
        invalid_marital_rows=int((~marital_valid).sum()),
        invalid_target_rows=int((~target_valid).sum()),
        impossible_numeric_values=impossible_count,
    )
    return X, y, report


def build_pipeline(class_weight: str | None) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    classifier = LogisticRegression(
        class_weight=class_weight,
        max_iter=2000,
        random_state=42,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def select_f1_threshold(y_true: pd.Series | np.ndarray, probabilities: np.ndarray) -> dict[str, float | str]:
    candidates: list[dict[str, float]] = []
    for threshold in np.linspace(0.01, 0.99, 197):
        predictions = (probabilities >= threshold).astype(int)
        candidates.append(
            {
                "threshold": float(threshold),
                "f1": float(f1_score(y_true, predictions, zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
                "distance_to_half": abs(float(threshold) - 0.5),
            }
        )
    best = sorted(
        candidates,
        key=lambda row: (-row["f1"], -row["balanced_accuracy"], row["distance_to_half"]),
    )[0]
    return {
        "value": best["threshold"],
        "criterion": "F1 máximo en predicciones OOF de 5 particiones; desempate por exactitud balanceada",
        "validation_f1": best["f1"],
        "validation_balanced_accuracy": best["balanced_accuracy"],
    }


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | list[list[int]]]:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def calculate_curves(y_true: pd.Series | np.ndarray, probabilities: np.ndarray) -> dict[str, dict[str, list[float]]]:
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    fraction_positive, mean_predicted = calibration_curve(
        y_true, probabilities, n_bins=8, strategy="quantile"
    )
    return {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "precision_recall": {
            "recall": recall.tolist(),
            "precision": precision.tolist(),
        },
        "calibration": {
            "mean_predicted_probability": mean_predicted.tolist(),
            "fraction_positive": fraction_positive.tolist(),
        },
    }


def make_input_frame(
    sex: str,
    income: float,
    marital_status: str,
    housing_ratio: float,
    total_debt_ratio: float,
) -> pd.DataFrame:
    if income < 0:
        raise ValueError("El ingreso no puede ser negativo.")
    if not 0 <= housing_ratio <= 300:
        raise ValueError("El gasto de vivienda debe estar entre 0 % y 300 %.")
    if not 0 <= total_debt_ratio <= 300:
        raise ValueError("Las obligaciones totales deben estar entre 0 % y 300 %.")
    if sex not in {"Hombre", "Mujer"}:
        raise ValueError("Sexo no reconocido.")
    if marital_status not in {"Casado", "No casado", "Separado"}:
        raise ValueError("Estado civil no reconocido.")

    return pd.DataFrame(
        [
            {
                "Hombre": int(sex == "Hombre"),
                "s17": float(income),
                "Ds23a_2": int(marital_status == "No casado"),
                "Ds23a_3": int(marital_status == "Separado"),
                "s45": float(housing_ratio),
                "Ratio_Deuda_Ingreso_Real": float(total_debt_ratio),
            }
        ],
        columns=MODEL_FEATURES,
    )


def batch_template() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                BATCH_COLUMNS["sexo"]: "Mujer",
                BATCH_COLUMNS["income"]: 65,
                BATCH_COLUMNS["marital"]: "Casado",
                BATCH_COLUMNS["housing"]: 26,
                BATCH_COLUMNS["debt"]: 34,
            },
            {
                BATCH_COLUMNS["sexo"]: "Hombre",
                BATCH_COLUMNS["income"]: 45,
                BATCH_COLUMNS["marital"]: "No casado",
                BATCH_COLUMNS["housing"]: 31,
                BATCH_COLUMNS["debt"]: 43,
            },
        ]
    )


def encode_batch(frame: pd.DataFrame) -> pd.DataFrame:
    required = list(BATCH_COLUMNS.values())
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Faltan columnas: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("El archivo no contiene solicitantes.")

    source = frame[required].copy()
    sex = source[BATCH_COLUMNS["sexo"]].map(_normalise_text)
    marital = source[BATCH_COLUMNS["marital"]].map(_normalise_text)
    income = pd.to_numeric(source[BATCH_COLUMNS["income"]], errors="coerce")
    housing = pd.to_numeric(source[BATCH_COLUMNS["housing"]], errors="coerce")
    debt = pd.to_numeric(source[BATCH_COLUMNS["debt"]], errors="coerce")

    invalid_rows = pd.Series(False, index=source.index)
    invalid_rows |= ~sex.isin({"hombre", "mujer"})
    invalid_rows |= ~marital.isin({"casado", "no casado", "separado"})
    invalid_rows |= income.isna() | income.lt(0)
    invalid_rows |= housing.isna() | housing.lt(0) | housing.gt(300)
    invalid_rows |= debt.isna() | debt.lt(0) | debt.gt(300)
    if invalid_rows.any():
        display_rows = [str(int(position) + 2) for position in np.flatnonzero(invalid_rows.to_numpy())[:12]]
        suffix = "…" if invalid_rows.sum() > 12 else ""
        raise ValueError(
            "Hay valores inválidos en las filas del CSV: " + ", ".join(display_rows) + suffix
        )

    encoded = pd.DataFrame(
        {
            "Hombre": sex.eq("hombre").astype(int),
            "s17": income.astype(float),
            "Ds23a_2": marital.eq("no casado").astype(int),
            "Ds23a_3": marital.eq("separado").astype(int),
            "s45": housing.astype(float),
            "Ratio_Deuda_Ingreso_Real": debt.astype(float),
        },
        index=frame.index,
    )
    return encoded[MODEL_FEATURES]


def confidence_level(probability: float, threshold: float) -> tuple[str, float, float]:
    distance = abs(probability - threshold)
    available_range = threshold if probability < threshold else 1 - threshold
    relative_distance = distance / max(available_range, 1e-12)
    if relative_distance < 0.20:
        return "Baja", distance, relative_distance
    if relative_distance < 0.50:
        return "Moderada", distance, relative_distance
    return "Alta", distance, relative_distance


def prediction_contributions(model: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = np.asarray(preprocessor.transform(frame), dtype=float)[0]
    feature_names = preprocessor.get_feature_names_out().tolist()
    coefficients = classifier.coef_[0]
    contributions = transformed * coefficients
    result = pd.DataFrame(
        {
            "variable": [FEATURE_LABELS.get(name, name) for name in feature_names],
            "feature": feature_names,
            "value_transformed": transformed,
            "coefficient": coefficients,
            "contribution": contributions,
        }
    )
    result["direction"] = np.where(result["contribution"] >= 0, "Aumenta", "Reduce")
    result["absolute_contribution"] = result["contribution"].abs()
    return result.sort_values("absolute_contribution", ascending=False).reset_index(drop=True)
