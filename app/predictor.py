"""Loads the scaler and CatBoost models once and serves batch predictions."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
CORNERS = {"ss": 1, "tt": 2, "ff": 3, "sf": 4, "fs": 5}
# Same order as the old API. Units are the ones the Angular UI shows.
UNITS = {
    "DC_Gain": "dB", "Power": "W", "CM_Gain": "dB", "CMRR": "dB", "PSRR": "dB",
    "ShortCircuitCurrent": "A", "Rout": "ohm", "UGB": "Hz", "Phase_Margin": "deg",
    "Gain_Margin": "dB", "FallTime": "s", "RiseTime": "s", "SlewRate": "V/s",
    "SettlingTime": "s", "Input_Referred_Noise": "V2/Hz",
    "Output_Referred_Noise": "V2/Hz", "NF": "dB",
}


class Predictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.scaler = joblib.load(model_dir / "two_stage_opamp_design_space_scaler_model.pkl")
        self.models = {
            name: CatBoostRegressor().load_model(
                str(model_dir / f"catboost_two_stage_design_space_{name}.txt"))
            for name in UNITS
        }

    def predict(self, rows: list[dict]) -> list[dict]:
        """rows: [{'Vdd':..., 'temperature':..., 'corner': 'tt', 'wd':...}]"""
        frame = pd.DataFrame(rows)[["Vdd", "temperature", "corner", "wd"]]
        frame["corner"] = frame["corner"].map(CORNERS)
        x = self.scaler.transform(frame.astype(float))
        # Models were trained on the cube root of each target.
        out = {name: np.power(m.predict(x), 3) for name, m in self.models.items()}
        return pd.DataFrame(out).to_dict(orient="records")
