"""System Usability Scale (SUS) puanı (issue #81).

10 madde, 1 (kesinlikle katılmıyorum) – 5 (kesinlikle katılıyorum). Tek numaralı maddeler
olumlu (puan - 1), çift numaralı maddeler olumsuz (5 - puan) ifade edilmiştir. Toplam 2,5 ile
çarpılır: 0–100 arası bir puan (Brooke, 1996).

Kullanım (cevaplar Drive'da tutulur, git'e girmez):
    uv run python -m absa.sus data/interim/user_test/sus.csv

CSV: `participant` sütunu (P1, P2, ...) ve `q1` ... `q10` sütunları. Kişisel veri yazılmaz.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import pandas as pd

ITEMS = [f"q{i}" for i in range(1, 11)]

QUESTIONS_TR = [
    "Bu sistemi sık sık kullanmak isteyeceğimi düşünüyorum.",
    "Sistemi gereksiz yere karmaşık buldum.",
    "Sistemin kullanımının kolay olduğunu düşündüm.",
    "Bu sistemi kullanabilmek için teknik bilgisi olan birinin desteğine ihtiyaç duyacağımı "
    "düşünüyorum.",
    "Sistemdeki işlevlerin iyi bir araya getirildiğini düşündüm.",
    "Sistemde çok fazla tutarsızlık olduğunu düşündüm.",
    "Çoğu insanın bu sistemi kullanmayı çok çabuk öğreneceğini düşünüyorum.",
    "Sistemi kullanmayı çok zahmetli buldum.",
    "Sistemi kullanırken kendimden emin hissettim.",
    "Bu sistemi kullanmaya başlamadan önce çok şey öğrenmem gerekti.",
]


def sus_score(answers: list[int]) -> float:
    """10 cevaptan SUS puanı (0–100).

    Raises:
        ValueError: 10 cevap yoksa ya da bir cevap 1–5 arasında bir tam sayı değilse.
    """
    if len(answers) != 10:
        raise ValueError(f"10 cevap gerekli, {len(answers)} verildi")
    for i, a in enumerate(answers, 1):
        if isinstance(a, bool) or not isinstance(a, int) or not 1 <= a <= 5:
            raise ValueError(f"q{i}: cevap 1–5 arasında bir tam sayı olmalı, {a!r} verildi")
    total = sum(a - 1 if i % 2 == 1 else 5 - a for i, a in enumerate(answers, 1))
    return total * 2.5


def score_table(df: pd.DataFrame) -> pd.DataFrame:
    """Katılımcı başına SUS puanı. Girdi: `participant`, `q1`...`q10`."""
    missing = [c for c in ["participant", *ITEMS] if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik sütun: {missing}")
    rows = []
    for _, row in df.iterrows():
        answers = [int(row[c]) for c in ITEMS]
        rows.append({"participant": str(row["participant"]), **row[ITEMS].to_dict(),
                     "sus": sus_score(answers)})  # fmt: skip
    return pd.DataFrame(rows)


def render_markdown(table: pd.DataFrame) -> str:
    """docs/user_test.md'ye kopyalanacak tablo ve özet."""
    header = "| Participant | " + " | ".join(f"Q{i}" for i in range(1, 11)) + " | SUS |"
    lines = [header, "|---|" + "---:|" * 11]
    for r in table.itertuples(index=False):
        vals = " | ".join(str(int(getattr(r, c))) for c in ITEMS)
        lines.append(f"| {r.participant} | {vals} | {r.sus:.1f} |")
    scores = table["sus"].tolist()
    sd = statistics.stdev(scores) if len(scores) > 1 else 0.0
    lines += [
        "",
        f"- **Participants:** {len(scores)}",
        f"- **Mean SUS:** {statistics.mean(scores):.1f} (SD {sd:.1f}, "
        f"min {min(scores):.1f}, max {max(scores):.1f})",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="participant, q1..q10")
    args = parser.parse_args(argv)
    text = render_markdown(score_table(pd.read_csv(args.csv)))
    print(text)
    return text


if __name__ == "__main__":
    main()
