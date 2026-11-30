# Final QA (#82)

Clean install of the delivered version, following only the README. Commit tested: `d4a5966` (main after #80). Date: 30 November 2026.

## Environments

| | Windows | Linux |
|---|---|---|
| System | Windows 11, CPU | Google Colab (Linux), CPU runtime |
| Python | 3.12.15 (installed by uv) | 3.12.3 |
| Model | `models/berturk_v1/` from Drive | `models/berturk_v1/` from Drive |

Both clones were made into a new, empty folder; no files were copied from an existing working copy except the model folder.

## Install and automated checks

| Step | Windows | Linux |
|---|---|---|
| `git clone` + `uv sync` | ok, about 30–60 s (86 packages, incl. `torch 2.15.0+cpu`) | ok, about 20 s (84 packages) |
| `uv run pre-commit install` | ok | – |
| `uv run pytest` (real model) | 267 passed (2 min 14 s) | 267 passed (1 min 6 s) |
| `ABSA_BACKEND=mock uv run pytest` | 267 passed (27 s) | 267 passed (29 s) |
| `uv run ruff check .` | All checks passed | – |
| `uv run ruff format --check .` | 92 files already formatted | – |
| `scripts/check_no_data.py` | 121 files checked, no problems | – |

## Manual UI checklist (`test_plan.md`, section 6)

Tester: Ozan, 30 November 2026, Windows, real model.

| ID | Result | Note |
|---|---|---|
| M-1 | pass | button and Enter |
| M-2 | pass | |
| M-3 | pass | |
| M-4 | pass | 4 examples |
| M-5 | pass | empty and spaces only |
| M-6 | pass | |
| M-7 | pass | |
| M-8 | pass | |
| M-9 | pass | also on Linux |
| M-10 | pass | |

M-9 output (`ABSA_MODEL_DIR` set to a missing folder), the same on Windows and Linux:

```
Model bulunamadı: C:\yok
Drive'daki absa-data/models/berturk_v1 klasörünü indirip bu yola koyun (README: 'Run the app'). Model olmadan denemek için: ABSA_BACKEND=mock
```

On Linux the interface function `analyze()` was called directly, because Colab cannot open the local browser page. Result for "Ürün çok kaliteli ama kargo çok geç geldi.":

| Özellik | Duygu | Güven |
|---|---|---|
| Kalite / Dayanıklılık | Olumlu | 98% |
| Kargo / Paketleme | Olumsuz | 84% |

The other 5 aspects were listed as `yok` (98–100%), there was no notice for this short review, and a long review got the truncation notice.

## Timing

Load and prediction times on CPU were measured in #68 on the same Windows machine that will be used for the demo, and on Linux: see [`nfr_results.md`](nfr_results.md) (Windows: load 8.0 s, 95th percentile 98 ms; limits 60 s and 2 s). In this run the app started without delay on Windows.

## Problems found

No problems found.

## Result

The project installs and runs on Windows and Linux by following the README. All 267 automated tests pass with the real model and with the mock on both systems. Code freeze: after this PR only bug fixes until the release (#85).
