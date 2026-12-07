import pandas as pd
import pytest

from absa.sus import ITEMS, QUESTIONS_TR, main, render_markdown, score_table, sus_score


def test_en_iyi_ve_en_kotu_puan():
    assert sus_score([5, 1] * 5) == 100.0  # olumlu maddelere 5, olumsuzlara 1
    assert sus_score([1, 5] * 5) == 0.0


def test_hep_orta_cevap_50():
    assert sus_score([3] * 10) == 50.0


def test_bilinen_ornek():
    # tek: (4-1)+(5-1)+(4-1)+(3-1)+(4-1)=15, çift: (5-2)+(5-1)+(5-2)+(5-2)+(5-1)=17 → 32*2.5
    assert sus_score([4, 2, 5, 1, 4, 2, 3, 2, 4, 1]) == 80.0


@pytest.mark.parametrize(
    "answers", [[3] * 9, [3] * 11, [3] * 9 + [6], [3] * 9 + [0], [3] * 9 + [2.5], [3] * 9 + [True]]
)
def test_gecersiz_cevaplar(answers):
    with pytest.raises(ValueError):
        sus_score(answers)


def test_on_soru_var():
    assert len(QUESTIONS_TR) == len(ITEMS) == 10


def _df():
    return pd.DataFrame(
        [{"participant": "P1", **dict(zip(ITEMS, [5, 1] * 5, strict=True))},
         {"participant": "P2", **dict(zip(ITEMS, [3] * 10, strict=True))}]
    )  # fmt: skip


def test_tablo_ve_ortalama():
    table = score_table(_df())
    assert table["sus"].tolist() == [100.0, 50.0]
    text = render_markdown(table)
    assert "| P1 |" in text and "| 100.0 |" in text
    assert "Mean SUS:** 75.0" in text


def test_eksik_sutun():
    with pytest.raises(ValueError, match="Eksik"):
        score_table(_df().drop(columns=["q7"]))


def test_cli(tmp_path):
    path = tmp_path / "sus.csv"
    _df().to_csv(path, index=False)
    assert "Participants:** 2" in main([str(path)])
