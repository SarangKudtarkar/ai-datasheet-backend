"""CI has no real models (they are not in Git), so build tiny stand-ins when models/ is empty."""
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler

REAL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
HAS_REAL = (REAL_DIR / "two_stage_opamp_design_space_scaler_model.pkl").exists()


def _make_stand_ins() -> str:
    from app.units import UNITS
    out = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.uniform([1.62, -40, 1, 2], [1.98, 125, 5, 14], (60, 4)),
                     columns=["Vdd", "temperature", "corner", "wd"])
    scaler = StandardScaler().fit(x)
    joblib.dump(scaler, out / "two_stage_opamp_design_space_scaler_model.pkl")
    model = CatBoostRegressor(iterations=5, depth=2, verbose=False, allow_writing_files=False)
    model.fit(scaler.transform(x), rng.uniform(1, 2, 60))
    for name in UNITS:
        model.save_model(str(out / f"catboost_two_stage_design_space_{name}.txt"))
    return str(out)


if not HAS_REAL:
    os.environ["MODEL_DIR"] = _make_stand_ins()


def pytest_configure(config):
    config.addinivalue_line("markers", "real_models: checks values from the real models")


def pytest_collection_modifyitems(items):
    for item in items:
        if not HAS_REAL and item.get_closest_marker("real_models"):
            item.add_marker(pytest.mark.skip(reason="real models not available"))
