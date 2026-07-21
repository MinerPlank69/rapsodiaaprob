import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from credit_model import (
    BATCH_COLUMNS,
    MODEL_FEATURES,
    calculate_metrics,
    clean_training_data,
    encode_batch,
    make_input_frame,
    prediction_contributions,
)


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"


@pytest.fixture(scope="module")
def artifacts():
    model = joblib.load(MODELS_DIR / "modelo_logistico.joblib")
    threshold = json.loads((MODELS_DIR / "umbral.json").read_text(encoding="utf-8"))
    metrics = json.loads((MODELS_DIR / "metricas.json").read_text(encoding="utf-8"))
    coefficients = json.loads((MODELS_DIR / "coeficientes.json").read_text(encoding="utf-8"))
    return model, threshold, metrics, coefficients


def test_saved_artifacts_are_internally_consistent(artifacts):
    model, threshold, metrics, coefficients = artifacts
    value = float(threshold["threshold"])

    assert 0 < value < 1
    assert value == pytest.approx(float(metrics["threshold"]["value"]))
    assert threshold["selected_model"] == metrics["model_selection"]["selected_model"]
    assert metrics["feature_order"] == MODEL_FEATURES
    assert len(coefficients["features"]) == len(MODEL_FEATURES)
    assert list(model.feature_names_in_) == MODEL_FEATURES

    feature_names = model.named_steps["preprocessor"].get_feature_names_out().tolist()
    stored_features = [row["feature"] for row in coefficients["features"]]
    stored_coefficients = np.array([row["coefficient"] for row in coefficients["features"]])
    stored_odds_ratios = np.array([row["odds_ratio"] for row in coefficients["features"]])
    classifier = model.named_steps["classifier"]

    assert stored_features == feature_names
    np.testing.assert_allclose(stored_coefficients, classifier.coef_[0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(stored_odds_ratios, np.exp(classifier.coef_[0]), rtol=0, atol=1e-14)
    assert float(coefficients["intercept"]) == pytest.approx(float(classifier.intercept_[0]), abs=1e-14)


def test_published_dataset_statistics_match_the_source_csv(artifacts):
    _, _, metrics, _ = artifacts
    raw = pd.read_csv(BASE_DIR / metrics["dataset"]["source"])
    features, target, cleaning = clean_training_data(raw)

    assert cleaning.as_dict() == metrics["dataset"]["cleaning"]
    assert len(features) == metrics["dataset"]["train_rows"] + metrics["dataset"]["test_rows"]
    assert float(target.mean()) == pytest.approx(metrics["dataset"]["positive_rate_full"], abs=1e-14)
    assert int(target.sum()) == metrics["dataset"]["positive_train"] + metrics["dataset"]["positive_test"]


def test_published_holdout_metrics_recompute_from_the_saved_model(artifacts):
    model, threshold, metrics, _ = artifacts
    raw = pd.read_csv(BASE_DIR / metrics["dataset"]["source"])
    features, target, _ = clean_training_data(raw)
    _, test_features, _, test_target = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=int(metrics["random_state"]),
    )
    probabilities = model.predict_proba(test_features)[:, 1]
    recomputed = calculate_metrics(test_target, probabilities, float(threshold["threshold"]))

    for metric, published_value in metrics["test_metrics"].items():
        if metric == "confusion_matrix":
            assert recomputed[metric] == published_value
        else:
            assert float(recomputed[metric]) == pytest.approx(float(published_value), abs=1e-14)


def test_model_returns_finite_probabilities_and_both_classes(artifacts):
    model, threshold, _, _ = artifacts
    frames = [
        make_input_frame(sex, income, marital, housing, debt)
        for sex, income, marital, housing, debt in product(
            ["Mujer", "Hombre"],
            [0, 25, 59, 100, 300, 1000],
            ["Casado", "No casado", "Separado"],
            [0, 26, 60, 120, 300],
            [0, 33, 60, 120, 300],
        )
    ]
    grid = pd.concat(frames, ignore_index=True)
    probabilities = model.predict_proba(grid)[:, 1]
    cutoff = float(threshold["threshold"])

    assert np.isfinite(probabilities).all()
    assert ((0 <= probabilities) & (probabilities <= 1)).all()
    assert probabilities.min() < cutoff
    assert probabilities.max() >= cutoff
    assert set((probabilities >= cutoff).astype(int)) == {0, 1}


def test_batch_and_individual_paths_produce_identical_predictions(artifacts):
    model, _, _, _ = artifacts
    source = pd.DataFrame(
        [
            {
                BATCH_COLUMNS["sexo"]: "Mujer",
                BATCH_COLUMNS["income"]: 59,
                BATCH_COLUMNS["marital"]: "Casado",
                BATCH_COLUMNS["housing"]: 26,
                BATCH_COLUMNS["debt"]: 33,
            },
            {
                BATCH_COLUMNS["sexo"]: "HOMBRE",
                BATCH_COLUMNS["income"]: 300,
                BATCH_COLUMNS["marital"]: "No casado",
                BATCH_COLUMNS["housing"]: 120,
                BATCH_COLUMNS["debt"]: 150,
            },
        ]
    )
    batch_frame = encode_batch(source).reset_index(drop=True)
    individual_frame = pd.concat(
        [
            make_input_frame("Mujer", 59, "Casado", 26, 33),
            make_input_frame("Hombre", 300, "No casado", 120, 150),
        ],
        ignore_index=True,
    )

    pd.testing.assert_frame_equal(batch_frame, individual_frame)
    np.testing.assert_allclose(
        model.predict_proba(batch_frame)[:, 1],
        model.predict_proba(individual_frame)[:, 1],
        rtol=0,
        atol=1e-12,
    )


def test_contributions_reconstruct_the_model_logit(artifacts):
    model, _, _, _ = artifacts
    frame = make_input_frame("Mujer", 59, "Casado", 26, 33)
    contributions = prediction_contributions(model, frame)
    intercept = float(model.named_steps["classifier"].intercept_[0])
    reconstructed_logit = intercept + float(contributions["contribution"].sum())
    model_logit = float(model.decision_function(frame)[0])

    assert reconstructed_logit == pytest.approx(model_logit, abs=1e-12)


def test_batch_rejects_missing_columns_and_reports_invalid_rows():
    missing = pd.DataFrame({BATCH_COLUMNS["sexo"]: ["Mujer"]})
    with pytest.raises(ValueError, match="Faltan columnas"):
        encode_batch(missing)

    invalid = pd.DataFrame(
        [
            {
                BATCH_COLUMNS["sexo"]: "Mujer",
                BATCH_COLUMNS["income"]: 59,
                BATCH_COLUMNS["marital"]: "Casado",
                BATCH_COLUMNS["housing"]: 26,
                BATCH_COLUMNS["debt"]: 33,
            },
            {
                BATCH_COLUMNS["sexo"]: "Categoría inexistente",
                BATCH_COLUMNS["income"]: -1,
                BATCH_COLUMNS["marital"]: "Casado",
                BATCH_COLUMNS["housing"]: 301,
                BATCH_COLUMNS["debt"]: 33,
            },
        ]
    )
    with pytest.raises(ValueError, match=r"filas del CSV: 3"):
        encode_batch(invalid)
