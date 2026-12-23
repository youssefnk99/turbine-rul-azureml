"""Load the NASA C-MAPSS files and build the training target.

Each row is one flight cycle of one engine: 3 operating settings and 21 sensors.
Training engines run until failure. Test engines stop earlier, and a separate
file gives the number of cycles they had left.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

SETTINGS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]

# An engine far from failure looks healthy whether it has 150 or 250 cycles left.
# Capping the target at 125 is the usual convention on this data set.
RUL_CAP = 125

# Copy of the public NASA files, pinned to one commit and checked by hash.
MIRROR = (
    "https://raw.githubusercontent.com/schwxd/LSTM-Keras-CMAPSS/"
    "c6c35773b82ab10795c2d71425d95673c56b486b/C-MAPSS-Data"
)
SHA256 = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
}


def load_cycles(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    if df.isna().any().any():
        raise ValueError(f"{path}: missing values or wrong number of columns")
    # Some sensors only hold whole numbers. The deployed model refuses integers
    # where it expects decimals, so every reading is stored as a decimal.
    df = df.astype({c: float for c in [*SETTINGS, *SENSORS]})
    return df.sort_values(["unit", "cycle"], ignore_index=True)


def load_train(data_dir: str | Path, subset: str) -> pd.DataFrame:
    """Training engines with the capped remaining useful life in `rul`."""
    df = load_cycles(Path(data_dir) / f"train_{subset}.txt")
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = (last - df["cycle"]).clip(upper=RUL_CAP)
    return df


def load_test(data_dir: str | Path, subset: str) -> tuple[pd.DataFrame, pd.Series]:
    """Test engines, and the capped remaining useful life after their last cycle."""
    df = load_cycles(Path(data_dir) / f"test_{subset}.txt")
    rul = pd.read_csv(Path(data_dir) / f"RUL_{subset}.txt", sep=r"\s+", header=None)[0]
    units = sorted(df["unit"].unique())
    if len(rul) != len(units):
        raise ValueError(f"{subset}: {len(units)} engines but {len(rul)} answers")
    truth = pd.Series(rul.to_numpy(), index=pd.Index(units, name="unit"), name="rul")
    return df, truth.clip(upper=RUL_CAP)


def stack_fleets(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Join several fleets and renumber engines so that two fleets never share an id."""
    out, offset = [], 0
    for frame in frames:
        frame = frame.copy()
        frame["unit"] += offset
        offset = int(frame["unit"].max())
        out.append(frame)
    return pd.concat(out, ignore_index=True)


def download(data_dir: str | Path) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        target = data_dir / name
        if not target.exists():
            urllib.request.urlretrieve(f"{MIRROR}/{name}", target)
        found = hashlib.sha256(target.read_bytes()).hexdigest()
        if found != expected:
            target.unlink()
            raise ValueError(f"{name}: unexpected content, file removed")
        print(f"ok {name}")


def export_batch(data_dir: str | Path, out_dir: str | Path) -> None:
    """Write each test fleet as CSV with a header, the format batch endpoints read."""
    for fleet in ("FD001", "FD002"):
        folder = Path(out_dir) / fleet.lower()
        folder.mkdir(parents=True, exist_ok=True)
        load_cycles(Path(data_dir) / f"test_{fleet}.txt").to_csv(folder / "fleet.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the NASA C-MAPSS files")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--batch-dir", help="also write the test fleets as CSV here")
    args = parser.parse_args()
    download(args.data_dir)
    if args.batch_dir:
        export_batch(args.data_dir, args.batch_dir)
