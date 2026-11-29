import pandas as pd
import pytest

import app
from absa.schema import ASPECT_DISPLAY, ASPECTS, LABEL_DISPLAY, NO_MENTION


@pytest.fixture
def mock_model(monkeypatch):
    def fake_predict(text):
        return {
            aspect: {
                "label": "olumlu" if aspect == "kalite" else NO_MENTION,
                "confidence": 0.85,
            }
            for aspect in ASPECTS
        }

    monkeypatch.setattr(app, "predict", fake_predict)
    monkeypatch.setattr(app, "is_truncated", lambda text: False)


def test_analyze_valid_review(mock_model):
    table, hidden, notice = app.analyze("Ürün çok kaliteli.")

    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == app.HEADERS
    assert len(table) == 1

    assert table.iloc[0]["Özellik"] == ASPECT_DISPLAY["kalite"]
    assert table.iloc[0]["Duygu"] == LABEL_DISPLAY["olumlu"]
    assert table.iloc[0]["Güven"] == "85%"
    assert notice == ""


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_analyze_empty_input(text, monkeypatch):
    warnings = []

    def unexpected_call(text):
        pytest.fail("Model must not be called for empty input")

    monkeypatch.setattr(app.gr, "Warning", warnings.append)
    monkeypatch.setattr(app, "predict", unexpected_call)
    monkeypatch.setattr(app, "is_truncated", unexpected_call)

    table, hidden, notice = app.analyze(text)

    assert table.empty
    assert hidden == ""
    assert notice == ""
    assert len(warnings) == 1


def test_analyze_no_mention(mock_model):
    table, hidden, notice = app.analyze("Ürün kaliteli.")

    expected = [ASPECT_DISPLAY[aspect] for aspect in ASPECTS if aspect != "kalite"]

    assert len(table) == 1

    for name in expected:
        assert name in hidden

    assert ASPECT_DISPLAY["kalite"] not in hidden
    assert hidden.count("%85") == 6
    assert notice == ""


def test_analyze_truncated_review(mock_model, monkeypatch):
    monkeypatch.delenv("ABSA_BACKEND", raising=False)
    monkeypatch.setattr(app, "is_truncated", lambda text: True)

    table, hidden, notice = app.analyze("Ürün güzel. " * 200)

    assert not table.empty
    assert notice == app.TRUNCATION_NOTICE


def test_analyze_mock_truncation(mock_model, monkeypatch):
    monkeypatch.setenv("ABSA_BACKEND", "mock")
    monkeypatch.setattr(app, "is_truncated", lambda text: True)

    table, hidden, notice = app.analyze("Ürün güzel. " * 200)

    assert not table.empty
    assert notice == app.MOCK_TRUNCATION_NOTICE


def test_analyze_not_truncated_review(mock_model):
    table, hidden, notice = app.analyze("Ürün güzel.")

    assert not table.empty
    assert notice == ""
