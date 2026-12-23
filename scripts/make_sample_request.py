"""Build the control request: engine 1 is about to fail, engine 2 has just started."""

import json
from pathlib import Path

import pandas as pd

from turbine_rul.data import load_cycles
from turbine_rul.features import WINDOW

cycles = load_cycles("data/raw/train_FD001.txt")
engine = cycles[cycles["unit"] == 1]
sample = pd.concat([engine.tail(WINDOW), engine.head(WINDOW).assign(unit=2)], ignore_index=True)
body = {"input_data": sample.to_dict(orient="split")}
Path("azureml/sample-request.json").write_text(json.dumps(body))
