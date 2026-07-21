import numpy as np
import pandas as pd

from credit_model import (
    BATCH_COLUMNS,
    batch_template,
    clean_training_data,
    confidence_level,
    encode_batch,
    make_input_frame,
    select_f1_threshold,
)


def test_individual_encoding_uses_reference_categories():
    frame = make_input_frame("Mujer", 50, "Casado", 25, 40)
    assert frame.iloc[0].to_dict() == {
        "Hombre": 0.0,
        "s17": 50.0,
        "Ds23a_2": 0.0,
        "Ds23a_3": 0.0,
        "s45": 25.0,
        "Ratio_Deuda_Ingreso_Real": 40.0,
    }


def test_batch_template_round_trip():
    source = batch_template()
    encoded = encode_batch(source)
    assert len(encoded) == 2
    assert encoded.loc[0, "Hombre"] == 0
    assert encoded.loc[1, "Ds23a_2"] == 1


def test_cleaning_replaces_sentinel_and_drops_invalid_category():
    raw = pd.DataFrame(
        {
            "Ds7_2": [0, 1, 0, 1],
            "Hombre": [1, 0, 0, 1],
            "Mujer": [0, 1, 0, 0],
            "s17": [50, 999999.375, 45, 60],
            "Ds23a_1": [1, 0, 1, 0],
            "Ds23a_2": [0, 1, 0, 1],
            "Ds23a_3": [0, 0, 0, 0],
            "s45": [25, 30, 35, 22],
            "Ratio_Deuda_Ingreso_Real": [35, 40, 45, 30],
        }
    )
    # Duplicate rows so the minimum sample guard is satisfied.
    raw = pd.concat([raw] * 20, ignore_index=True)
    X, y, report = clean_training_data(raw)
    assert report.missing_codes_replaced == 20
    assert report.invalid_sex_rows == 20
    assert len(X) == 60
    assert X["s17"].isna().sum() == 20
    assert set(y.unique()) == {0, 1}


def test_threshold_and_confidence_are_valid():
    y = np.array([0, 0, 0, 1, 1])
    probabilities = np.array([0.05, 0.12, 0.40, 0.55, 0.90])
    result = select_f1_threshold(y, probabilities)
    assert 0 < result["value"] < 1
    level, distance, relative_distance = confidence_level(0.9, float(result["value"]))
    assert level in {"Baja", "Moderada", "Alta"}
    assert 0 <= distance <= 1
    assert 0 <= relative_distance <= 1
