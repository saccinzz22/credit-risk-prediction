import numpy as np
import pytest

from credit_risk.config import config
from credit_risk.data import FINANCE, TARGET, download, splits, validate


def test_schema_and_stratified_splits(source):
    validate(source)
    assert len(FINANCE) == 19
    frame = source.set_index("ID")
    a, b = splits(frame, config()), splits(frame, config())
    all_ids = [i for part in a.values() for i in part]
    assert len(all_ids) == len(set(all_ids)) == len(source)
    for k, part in a.items():
        assert list(part) == list(b[k])
        assert abs(frame.loc[part, TARGET].mean() - frame[TARGET].mean()) < 0.09


@pytest.mark.parametrize(
    "column,value",
    [
        ("DEFAULT", 2),
        ("DEFAULT", np.nan),
        ("ID", 1),
        ("PAY_0", 10),
        ("LIMIT_BAL", 0),
        ("PAY_AMT1", -10),
        ("SEX", 7),
        ("BILL_AMT3", np.inf),
    ],
)
def test_invalid_source(source, column, value):
    if not np.isfinite(value):
        source[column] = source[column].astype(float)
    source.loc[0, column] = value
    with pytest.raises(ValueError):
        validate(source)


def test_missing_column(source):
    with pytest.raises(ValueError):
        validate(source.drop(columns="PAY_0"))


def test_checksum_preserves_cached_bytes(tmp_path):
    from credit_risk.data import BOOK

    path = tmp_path / BOOK
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        download(tmp_path)
    assert path.read_bytes() == b"damaged"
