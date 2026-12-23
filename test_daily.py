from unittest.mock import patch
import zipfile, tempfile
from pathlib import Path
from datetime import datetime
import pandas as pd
from src import daily as d
from threadpoolctl import threadpool_limits

def test_dates():
    for market, instant, expected in [
        ("India","2026-12-21T09:59+00:00","2026-12-18"),
        ("India","2026-12-21T10:00+00:00","2026-12-21"),
        ("USA","2026-12-21T20:59+00:00","2026-12-18"),
        ("USA","2026-06-01T20:00+00:00","2026-06-01"),
        ("USA","2026-12-20T22:00+00:00","2026-12-18")]:
        assert d.target(market, datetime.fromisoformat(instant)) == pd.Timestamp(expected)

def test_snapshot():
    with zipfile.ZipFile(d.BASE_DIR/'data/india.zip') as z:
        prices = pd.read_csv(z.open('prices.csv'), index_col=0, parse_dates=True)
        meta = pd.read_csv(z.open('metadata.csv'), index_col=0)[['Security','GICS Sector']]
    day = prices.index[-1]
    with tempfile.TemporaryDirectory() as folder, patch.object(d,'BASE_DIR',Path(folder)), patch.object(d,'target',return_value=day), patch.object(d,'universe',return_value=meta), patch.object(d,'download',side_effect=lambda names,date: prices.reindex(columns=names)) as fetch, threadpool_limits(1):
        first = d.snapshot("India",day)
        fetch.reset_mock()
        second = d.snapshot("India",day)
        fetch.assert_not_called()
        for a,b in zip(first,second):
            pd.testing.assert_frame_equal(a,b,check_names=False,check_dtype=False)
        try:
            d.snapshot("India",day + pd.Timedelta(days=3))
        except ValueError:
            pass
        else:
            raise AssertionError("stale data accepted")
        d.snapshot("India",day)
        print(second[0].tail(1))

if __name__ == "__main__":
    test_dates()
    test_snapshot()
