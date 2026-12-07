# User Test (SUS)

A short usability test of the web interface with people outside the team (#81). The result is used in the final report (section 8).

> **Status:** run with 5 participants (P1–P5) on the real model; results in sections 4–6.

## 1. Setup

| Item | Value |
|---|---|
| App | `uv run python app.py` with the real model (`models/berturk_v1/`), not the mock |
| Participants | 3–5 people outside the team, recorded only as P1, P2, ... |
| Moderator | one team member; reads the tasks, does not help unless the participant is stuck for about 1 minute |
| Duration | about 10–15 minutes per participant |
| Recorded | task success, time (approximate), where the participant got stuck, comments, 10 SUS answers |
| Not recorded | name, age, contact details, screen or audio recordings, the participant's own review text |

Before the session the moderator says: *"We are testing the website, not you. There are no wrong answers. Please think aloud while you work."*

## 2. Tasks

| ID | Task (read to the participant) | Success criterion |
|---|---|---|
| T1 | "Write a short review of a product you bought recently, as you would on a shopping site, and analyze it." | A result table is shown for the participant's own review |
| T2 | "Try one of the ready-made example reviews on the page." | The participant clicks an example and a result appears |
| T3 | "Look at the result of the example. Which aspects does the review talk about, and is the opinion positive or negative? What does the percentage mean?" | The participant names at least one aspect with its sentiment and explains the confidence as the model's certainty (not as a guarantee) |

Optional follow-up questions after T3: *"Where would you look for the aspects that are not mentioned?"* (the `yok` section) and *"What happens if you click Analyze with an empty box?"* (warning message).

## 3. SUS questionnaire

Each participant answers right after the tasks, on a scale from 1 (strongly disagree) to 5 (strongly agree). Turkish wording used in the session:

| # | Statement |
|---|---|
| 1 | Bu sistemi sık sık kullanmak isteyeceğimi düşünüyorum. |
| 2 | Sistemi gereksiz yere karmaşık buldum. |
| 3 | Sistemin kullanımının kolay olduğunu düşündüm. |
| 4 | Bu sistemi kullanabilmek için teknik bilgisi olan birinin desteğine ihtiyaç duyacağımı düşünüyorum. |
| 5 | Sistemdeki işlevlerin iyi bir araya getirildiğini düşündüm. |
| 6 | Sistemde çok fazla tutarsızlık olduğunu düşündüm. |
| 7 | Çoğu insanın bu sistemi kullanmayı çok çabuk öğreneceğini düşünüyorum. |
| 8 | Sistemi kullanmayı çok zahmetli buldum. |
| 9 | Sistemi kullanırken kendimden emin hissettim. |
| 10 | Bu sistemi kullanmaya başlamadan önce çok şey öğrenmem gerekti. |

**Scoring** (`src/absa/sus.py`, tests in `tests/test_sus.py`): odd items contribute (answer − 1), even items (5 − answer); the sum is multiplied by 2.5, giving 0–100 per participant. The mean over participants is reported. As a common reference, a score around 68 is considered average usability.

The answers are entered in a CSV (`participant, q1 ... q10`) that stays on Drive (`absa-data/user_test/`), then:

```bash
uv run python -m absa.sus data/interim/user_test/sus.csv
```

prints the table and the mean for section 5.

## 4. Observations

Five participants (P1–P5), one session each, with the real BERTurk model.

| Participant | T1 | T2 | T3 | Where they got stuck / comments |
|---|---|---|---|---|
| P1 | ✔ | ✔ | ✔ | Asked whether the percentage next to an aspect shows how correctly the aspect in the review was analyzed |
| P2 | ✔ | ✔ | ✔ | – |
| P3 | ✔ | ✔ | ✔ | – |
| P4 | ✔ | ✔ | ✔ | – |
| P5 | ✔ | ✔ | ✔ | – |

✔ = done without help, ~ = done with a hint, ✘ = not done.

- All participants completed all three tasks without help (15 of 15).
- The only question was about the **confidence score** (P1). The participant read the percentage as how correct the analysis is, although the page explains it as the model's relative certainty, not a guarantee. The explanation is in the text block at the top of the page, not next to the result table.

## 5. SUS results

Computed with `uv run python -m absa.sus` from the participants' answers (Drive `absa-data/user_test/sus.csv`).

| Participant | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 | SUS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 | 5 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 100.0 |
| P2 | 4 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 97.5 |
| P3 | 1 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 90.0 |
| P4 | 3 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 95.0 |
| P5 | 4 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 5 | 1 | 97.5 |

- **Participants:** 5
- **Mean SUS:** 96.0 (SD 3.8, min 90.0, max 100.0)

The mean is well above the common reference of 68. Items 2–10 received the most positive answer from every participant; the only variation is item 1 ("I would like to use this system frequently", 1–5). This fits a single-purpose demo that the participants do not need in daily life.

**Limitations:** 5 participants is a small sample and was not randomly selected; participants who know the team tend to answer more positively. The near-maximal answers on items 2–10 (ceiling effect) mean the score shows that no usability problem was found in these tasks, not that the interface would score 96 for a wider user group.

## 6. Changes made or planned

| Finding | Change | Status |
|---|---|---|
| The confidence score can be read as "how correct the analysis is" (P1) | Show a short note directly under the result table, e.g. "Güven: modelin bu etiketten ne kadar emin olduğu; doğruluk garantisi değildir." | Planned (future work); the meaning is already explained at the top of the page |
| Low variation in item 1 | None; the app is a demo, not a tool for daily use | No change |
| Small, non-representative sample | Repeat the test with more participants who were selected independently of the team | Future work |
