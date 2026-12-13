from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Corner = Literal["ss", "tt", "ff", "sf", "fs"]
# Ranges shown in the UI; the scaler statistics are consistent with them.
RANGES = {"Vdd": (1.62, 1.98), "temperature": (-40.0, 125.0), "wd": (2.0, 14.0)}
MAX_POINTS = 500


def _field(name: str, **kw):
    lo, hi = RANGES[name]
    return Field(ge=lo, le=hi, **kw)


class PredictRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    corner: Corner
    Vdd: float = _field("Vdd")
    temperature: float = _field("temperature", alias="Temperature")
    wd: float = _field("wd")


class SweepRequest(BaseModel):
    """Vary one input from start to stop (inclusive); hold the others fixed."""
    variable: Literal["Vdd", "temperature", "wd"]
    start: float
    stop: float
    step: float = Field(gt=0)
    corner: Corner = "tt"
    Vdd: float = _field("Vdd", default=1.8)
    temperature: float = _field("temperature", default=25)
    wd: float = _field("wd", default=4)

    @model_validator(mode="after")
    def check_sweep(self):
        lo, hi = RANGES[self.variable]
        if not lo <= self.start <= self.stop <= hi:
            raise ValueError(f"{self.variable} sweep needs {lo} <= start <= stop <= {hi}")
        if (self.stop - self.start) / self.step >= MAX_POINTS:
            raise ValueError(f"sweep is limited to {MAX_POINTS} points")
        return self

    def rows(self) -> list[dict]:
        n = int((self.stop - self.start) / self.step + 1e-9) + 1
        base = {"Vdd": self.Vdd, "temperature": self.temperature,
                "corner": self.corner, "wd": self.wd}
        return [{**base, self.variable: round(self.start + i * self.step, 6)} for i in range(n)]
