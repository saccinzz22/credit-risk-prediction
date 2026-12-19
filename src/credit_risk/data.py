"""Verify the original UCI workbook, validate the observed schema and assign customer IDs."""

import hashlib
import os
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import read_json, save_json

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
BOOK = "default of credit card clients.xls"
DIGEST = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
STATUS = ["PAY_0", *[f"PAY_{i}" for i in range(2, 7)]]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYS = [f"PAY_AMT{i}" for i in range(1, 7)]
FINANCE = ["LIMIT_BAL", *STATUS, *BILLS, *PAYS]
DEMOS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
TARGET = "DEFAULT"
EXPECTED = ["ID", "LIMIT_BAL", *DEMOS, *STATUS, *BILLS, *PAYS, TARGET]


def download(raw: Path, archive: Path | None = None) -> Path:
    path = raw / BOOK
    if path.exists():
        blob = path.read_bytes()
    else:
        if archive:
            source = archive.read_bytes()
        else:
            response = httpx.get(URL, timeout=90, follow_redirects=True)
            response.raise_for_status()
            source = response.content
        with ZipFile(BytesIO(source)) as zipped:
            blob = zipped.read(BOOK)
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError(
            "Workbook checksum mismatch. Inspect the cached file or upstream revision."
        )
    if not path.exists():
        with NamedTemporaryFile(dir=raw, delete=False) as temp:
            temp.write(blob)
        try:
            # A simultaneous downloader may publish the same verified bytes first.
            try:
                os.link(temp.name, path)
            except FileExistsError:
                if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
                    raise ValueError(
                        "Concurrent cache write produced an unexpected workbook"
                    ) from None
        finally:
            Path(temp.name).unlink()
    return path


def validate(df: pd.DataFrame) -> None:
    if set(df) != set(EXPECTED) or not df.columns.is_unique:
        raise ValueError(f"Unexpected schema: {df.columns.tolist()}")
    if any(not pd.api.types.is_numeric_dtype(df[c]) for c in EXPECTED):
        raise ValueError("All source columns must be numeric")
    if df.ID.isna().any() or not df.ID.is_unique:
        raise ValueError("Missing or duplicated customer ID")
    if df[TARGET].isna().any() or set(df[TARGET]) != {0, 1}:
        raise ValueError("Expected both binary target classes")
    if np.isinf(df.to_numpy(dtype=float)).any():
        raise ValueError("Infinite data")
    if (df.LIMIT_BAL <= 0).any() or (df[PAYS] < 0).any().any():
        raise ValueError("Invalid limit or payment")
    if not df[STATUS].apply(lambda s: s.dropna().isin(range(-2, 10)).all()).all():
        raise ValueError("Invalid repayment code")
    if (
        not df.SEX.dropna().isin([1, 2]).all()
        or not df.EDUCATION.dropna().isin(range(7)).all()
        or not df.MARRIAGE.dropna().isin(range(4)).all()
        or (df.AGE.dropna() <= 0).any()
    ):
        raise ValueError("Invalid demographic code or age")


def splits(frame: pd.DataFrame, cfg: dict) -> dict:
    ids = frame.index
    v, t = cfg["validation_fraction"], cfg["test_fraction"]
    seed = cfg["seed"]

    def split(indices, size):
        return train_test_split(
            indices, test_size=size, stratify=frame.loc[indices, TARGET], random_state=seed
        )

    train, held = split(ids, v + t)
    val, test = split(held, t / (v + t))
    pool, policy = split(val, 1 / 3)
    selection, calibration = split(pool, 0.5)
    return {
        "train": train,
        "selection": selection,
        "calibration": calibration,
        "policy": policy,
        "test": test,
    }


def ingest(cfg: dict, archive: Path | None = None) -> dict:
    path = download(cfg["raw"], archive)
    preview = pd.read_excel(path, header=None, nrows=6)
    header = next(
        i
        for i, row in preview.iterrows()
        if {"ID", "LIMIT_BAL", "PAY_0"}.issubset(row.astype(str).str.strip())
    )
    df = pd.read_excel(path, header=header)
    original = list(df.columns)
    df.columns = [c.strip().upper() for c in df.columns]
    df = df.rename(columns={"DEFAULT PAYMENT NEXT MONTH": TARGET})
    validate(df)
    quality = {
        "original_header": original,
        "shape": df.shape,
        "sha256": DIGEST,
        "target": df[TARGET].value_counts().sort_index().to_dict(),
        "missing": df.isna().sum().to_dict(),
        "duplicate_ids": int(df.ID.duplicated().sum()),
        "duplicate_non_id_rows": int(df.drop(columns="ID").duplicated().sum()),
        "duplicate_financial_profiles": int(df[FINANCE].duplicated().sum()),
        "categories": {
            c: df[c].value_counts().sort_index().to_dict() for c in [*DEMOS[:3], *STATUS]
        },
        "ranges": df.agg(["min", "max"]).to_dict(),
        "negative_bill_entries": int((df[BILLS] < 0).sum().sum()),
    }
    frame = df.set_index("ID")
    parts = splits(frame, cfg)
    quality["split_sizes"] = {k: len(v) for k, v in parts.items()}
    for name, ids in parts.items():
        part = frame.loc[ids]
        part[FINANCE + [TARGET]].to_parquet(cfg["processed"] / f"{name}.parquet")
        part[DEMOS].to_parquet(cfg["processed"] / f"{name}_audit.parquet")
    save_json(cfg["processed"] / "split_recipe.json", split_recipe(cfg))
    save_json(cfg["reports"] / "data_quality.json", quality)
    return quality


def split_recipe(cfg: dict) -> dict:
    return {
        "workbook_sha256": DIGEST,
        **{k: cfg[k] for k in ("seed", "validation_fraction", "test_fraction")},
    }


def partition(cfg: dict, name: str) -> pd.DataFrame:
    if read_json(cfg["processed"] / "split_recipe.json") != split_recipe(cfg):
        raise ValueError(
            "Configured split changed. Run the data stage before using these partitions."
        )
    return pd.read_parquet(cfg["processed"] / f"{name}.parquet")
