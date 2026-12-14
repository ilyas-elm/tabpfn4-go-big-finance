"""The findings file must match the CSV files it is written from."""

from pathlib import Path

from gobig import config, findings

RESULTS = Path(__file__).parents[1] / "results"


def test_findings_file_is_up_to_date(monkeypatch):
    monkeypatch.setattr(config, "RESULTS", RESULTS)
    text = findings.build()
    assert "3M → full" in text and "not measurable" in text
    assert "HMDA 2023" in text and "hmda_lightgbm_gain.csv" in text and "nan" not in text
    assert (RESULTS / "findings.md").read_text() == text, "rerun: make findings"
