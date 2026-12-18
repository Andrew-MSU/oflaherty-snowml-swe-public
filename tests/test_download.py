"""AWDB response parsing and the midnight filter. No network."""

import pandas as pd

from snowml.data.download_snotel import filter_midnight, parse_awdb_values


def test_parse_and_utc_midnight_filter():
    payload = [
        {
            "stationTriplet": "862:MT:SNTL",
            "data": [
                {
                    "values": [
                        {"date": "2024-01-01 00:00", "value": 5.8},
                        {"date": "2024-01-01 01:00", "value": 5.9},
                        {"date": "2024-01-02 00:00", "value": 6.1},
                    ]
                }
            ],
        }
    ]
    parsed = parse_awdb_values(payload)
    midnight = filter_midnight(parsed, "utc")
    assert midnight["date"].tolist() == ["2024-01-01", "2024-01-02"]
    assert midnight["value"].tolist() == [5.8, 6.1]


def test_denver_midnight_is_07utc_in_january():
    frame = pd.DataFrame(
        {
            "date": ["2024-01-01 00:00", "2024-01-01 07:00"],
            "value": [1.0, 2.0],
        }
    )
    kept = filter_midnight(frame, "america-denver")
    assert kept["date"].tolist() == ["2024-01-01"]
    assert kept["value"].tolist() == [2.0]
