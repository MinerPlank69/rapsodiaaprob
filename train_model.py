"""Entrena, valida y guarda el pipeline logístico para la aplicación."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split

from credit_model import (
    FEATURE_LABELS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    build_pipeline,
    calculate_curves,
    calculate_metrics,
    clean_training_data,
    select_f1_threshold,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "hmda_aer.csv"
MODELS_DIR = BASE_DIR / "models"
RANDOM_STATE = 42
PRIMARY_SCORE_TOLERANCE = 0.01


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def out_of_fold_probabilities(pipeline, X: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, list[dict[str, float]]]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    probabilities = np.zeros(len(y), dtype=float)
    fold_scores: list[dict[str, float]] = []
    for fold, (fit_index, validation_index) in enumerate(splitter.split(X, y), start=1):
        fold_model = clone(pipeline)
        fold_model.fit(X.iloc[fit_index], y.iloc[fit_index])
        fold_probability = fold_model.predict_proba(X.iloc[validation_index])[:, 1]
        probabilities[validation_index] = fold_probability
        fold_scores.append(
            {
                "fold": fold,
                "roc_auc": float(sklearn.metrics.roc_auc_score(y.iloc[validation_index], fold_probability)),
                "pr_auc": float(sklearn.metrics.average_precision_score(y.iloc[validation_index], fold_probability)),
            }
        )
    return probabilities, fold_scores


def coefficient_payload(model) -> dict:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out().tolist()
    coefficients = classifier.coef_[0]
    rows = []
    for feature, coefficient in zip(feature_names, coefficients, strict=True):
        if feature in NUMERIC_FEATURES:
            unit = "por un aumento de 1 desviación estándar"
        else:
            unit = "categoría indicada frente a su categoría de referencia"
        odds_ratio = float(np.exp(coefficient))
        direction = "positiva" if coefficient > 0 else "negativa" if coefficient < 0 else "neutra"
        if odds_ratio >= 1:
            interpretation = (
                f"Se asocia con mayores posibilidades estimadas de aprobación {unit}, "
                "manteniendo constantes las demás variables."
            )
        else:
            interpretation = (
                f"Se asocia con menores posibilidades estimadas de aprobación {unit}, "
                "manteniendo constantes las demás variables."
            )
        rows.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS.get(feature, feature),
                "coefficient": float(coefficient),
                "sign": direction,
                "odds_ratio": odds_ratio,
                "unit": unit,
                "interpretation": interpretation,
            }
        )
    return {
        "intercept": float(classifier.intercept_[0]),
        "features": rows,
        "note": (
            "Los coeficientes son asociaciones estadísticas, no efectos causales. "
            "Los odds ratios numéricos corresponden a una desviación estándar por la estandarización."
        ),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"No se encontró la base de entrenamiento: {DATA_PATH}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(DATA_PATH, sep=",")
    X, y, cleaning_report = clean_training_data(raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    candidate_specs = {
        "balanced": "balanced",
        "unweighted": None,
    }
    comparisons: list[dict] = []
    candidate_details: dict[str, dict] = {}
    for name, class_weight in candidate_specs.items():
        pipeline = build_pipeline(class_weight=class_weight)
        oof_probability, fold_scores = out_of_fold_probabilities(pipeline, X_train, y_train)
        threshold = select_f1_threshold(y_train, oof_probability)
        metrics = calculate_metrics(y_train, oof_probability, float(threshold["value"]))
        selection_score = (
            0.35 * metrics["f1"]
            + 0.25 * metrics["recall"]
            + 0.25 * metrics["balanced_accuracy"]
            + 0.15 * metrics["pr_auc"]
        )
        comparison = {
            "model": name,
            "class_weight": class_weight or "none",
            "threshold": threshold["value"],
            "f1": metrics["f1"],
            "recall": metrics["recall"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "pr_auc": metrics["pr_auc"],
            "roc_auc": metrics["roc_auc"],
            "brier_score": metrics["brier_score"],
            "mean_oof_probability": float(oof_probability.mean()),
            "selection_score": float(selection_score),
        }
        comparisons.append(comparison)
        candidate_details[name] = {
            "pipeline": pipeline,
            "threshold": threshold,
            "oof_metrics": metrics,
            "fold_scores": fold_scores,
            "selection_score": selection_score,
        }

    best_primary_score = max(detail["selection_score"] for detail in candidate_details.values())
    near_tied_candidates = [
        name
        for name, detail in candidate_details.items()
        if best_primary_score - detail["selection_score"] <= PRIMARY_SCORE_TOLERANCE
    ]
    selected_name = min(
        near_tied_candidates,
        key=lambda key: candidate_details[key]["oof_metrics"]["brier_score"],
    )
    selection_reason = (
        "Los candidatos quedaron prácticamente empatados en la puntuación principal "
        f"(diferencia ≤ {PRIMARY_SCORE_TOLERANCE:.3f}); se eligió el de menor Brier OOF "
        "para que la probabilidad mostrada conserve una escala interpretable."
    )
    selected = candidate_details[selected_name]
    final_model = selected["pipeline"]
    final_model.fit(X_train, y_train)
    threshold_value = float(selected["threshold"]["value"])
    test_probability = final_model.predict_proba(X_test)[:, 1]
    test_metrics = calculate_metrics(y_test, test_probability, threshold_value)
    curves = calculate_curves(y_test, test_probability)

    feature_medians = X_train[NUMERIC_FEATURES].median().to_dict()
    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "library_versions": {
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "dataset": {
            "source": "data/hmda_aer.csv",
            "historical_context": "Solicitudes hipotecarias del área metropolitana de Boston, 1990",
            "cleaning": cleaning_report.as_dict(),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "positive_rate_full": float(y.mean()),
            "positive_train": int(y_train.sum()),
            "positive_test": int(y_test.sum()),
            "feature_medians": {key: float(value) for key, value in feature_medians.items()},
        },
        "model_selection": {
            "selected_model": selected_name,
            "score_formula": "0.35×F1 + 0.25×recall + 0.25×exactitud balanceada + 0.15×PR-AUC",
            "tie_tolerance": PRIMARY_SCORE_TOLERANCE,
            "selection_reason": selection_reason,
            "validation_method": "Predicciones fuera de muestra (OOF) con StratifiedKFold de 5 particiones",
            "candidates": comparisons,
        },
        "threshold": selected["threshold"],
        "cross_validation": {
            "folds": 5,
            "oof_metrics_at_selected_threshold": selected["oof_metrics"],
            "fold_auc_scores": selected["fold_scores"],
        },
        "test_metrics": test_metrics,
        "curves": curves,
        "feature_order": MODEL_FEATURES,
    }

    threshold_payload = {
        "threshold": threshold_value,
        "criterion": selected["threshold"]["criterion"],
        "selected_model": selected_name,
        "validation_f1": selected["threshold"]["validation_f1"],
        "validation_balanced_accuracy": selected["threshold"]["validation_balanced_accuracy"],
        "selection_reason": selection_reason,
    }

    joblib.dump(final_model, MODELS_DIR / "modelo_logistico.joblib")
    _write_json(MODELS_DIR / "umbral.json", threshold_payload)
    _write_json(MODELS_DIR / "metricas.json", metrics_payload)
    _write_json(MODELS_DIR / "coeficientes.json", coefficient_payload(final_model))

    print("Entrenamiento completado")
    print(f"Modelo seleccionado: {selected_name}")
    print(f"Umbral OOF: {threshold_value:.3f}")
    print(f"F1 de prueba: {test_metrics['f1']:.3f}")
    print(f"PR-AUC de prueba: {test_metrics['pr_auc']:.3f}")
    print(f"Artefactos guardados en: {MODELS_DIR}")


if __name__ == "__main__":
    main()
