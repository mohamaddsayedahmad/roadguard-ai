import pandas as pd

from roadguard.ingestion.tariak import clean_velocities, parse_coordinates, qc_summary


def _raw():
    # Hand-written rows that exercise the parser. Not real Tari'ak observations.
    return pd.DataFrame({
        "Date": ["2017-05-01", "2017-05-01", "bad"],
        "Time": ["08:15:00", "08:16:00", "08:17:00"],
        "Coordinate (Lon, Lat)": ["(35.5018, 33.8938)", "(2.35, 48.85)", "(35.50, 33.89)"],
        "Course": [90, -1, 180],
        "Velocity": [10.0, 5.0, 400.0],
        "StreetID": ["123", "456", "789"],
    })


def test_parse_coordinates_lon_first():
    out = parse_coordinates(pd.Series(["(35.5, 33.9)"]))
    assert out.loc[0, "lon"] == 35.5 and out.loc[0, "lat"] == 33.9


def test_clean_velocities_units_and_flags():
    df = clean_velocities(_raw())
    assert df.loc[0, "speed_kmh"] == 10.0            # published values are km/h
    assert pd.isna(df.loc[1, "course_deg"])           # negative course is invalid
    assert str(df["observed_at"].dt.tz) == "Asia/Beirut"
    assert df["qc_ok"].tolist() == [True, False, False]  # outside Lebanon; bad date + speed


def test_qc_summary():
    s = qc_summary(clean_velocities(_raw()))
    assert s["rows"] == 3 and s["unique_ways"] == 3
