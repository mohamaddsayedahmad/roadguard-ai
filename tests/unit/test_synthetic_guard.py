import pandas as pd
import pytest

from roadguard.synthetic.generator import (
    SyntheticDataError,
    assert_no_synthetic,
    synthetic_events,
)


def test_synthetic_rows_are_labelled():
    df = synthetic_events(20)
    assert df["is_synthetic"].all()
    assert df["accident_id"].str.startswith("SYN-").all()


def test_guard_rejects_synthetic_rows_in_research_data():
    real_like = pd.DataFrame({"accident_id": ["A1"], "is_synthetic": [False], "source": ["locr"]})
    assert_no_synthetic(real_like)
    with pytest.raises(SyntheticDataError):
        assert_no_synthetic(pd.concat([real_like, synthetic_events(1)]))
