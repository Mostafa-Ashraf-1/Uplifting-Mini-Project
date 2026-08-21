from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from uplifting_api.model import TLearner


@pytest.fixture
def params():
    return {
        "recency": 5,
        "history": 32.50,
        "mens": 1,
        "womens": 1,
        "newbie": 2,
        "zip_code": "Urban",
        "channel": "Web",
    }


def test_predict_returns_float():
    treatment_model = MagicMock()
    control_model = MagicMock()

    treatment_model.predict_proba.return_value = np.array([[0.2, 0.8]])
    control_model.predict_proba.return_value = np.array([[0.5, 0.5]])

    model = TLearner(treatment_model, control_model)

    result = model.predict(params)

    assert isinstance(result, float)
    assert round(result, 1) == 0.3


@pytest.mark.parametrize("X", [params, pd.DataFrame([params])])
def test_predict_accept_dict_dataframe(X):

    treatment = MagicMock()
    control = MagicMock()

    treatment.predict_proba.return_value = np.array([[0.2, 0.8]])
    control.predict_proba.return_value = np.array([[0.5, 0.5]])

    model = TLearner(treatment, control)
    result = model.predict(X)

    assert round(result, 1) == 0.3
