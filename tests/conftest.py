import pytest

from taxi_demand.data import drop_dst_artifacts, make_synthetic


@pytest.fixture(scope="session")
def year():
    """A full synthetic year, daylight-saving artifacts removed."""
    return drop_dst_artifacts(make_synthetic(2018, seed=0))


@pytest.fixture(scope="session")
def quarter(year):
    """Thirteen weeks: enough for five folds, small enough to fit in a second."""
    return year[year["timestamp"] < "2018-04-02"].reset_index(drop=True)
