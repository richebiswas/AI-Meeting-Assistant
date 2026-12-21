# AI Meeting Assistant — Evaluation Report

- **Mode:** `live` | **Questions:** `40` (`26` answerable, `14` missing/unrelated)
- **Chunking:** `chunk_size=350`, `overlap=50`, `K=5`

## Core Metrics
| Metric | Score |
| :--- | :--- |
| Average Word Error Rate (WER) | `9.66%` |
| Retrieval Recall@5 (Answerable) | `100.00%` |
| Answer Faithfulness (Overall) | `87.07%` |
| Unanswerable / Unrelated Refusal Accuracy | `92.86%` |
| Citation Accuracy (Overall) | `97.50%` |
| Query Latency (Mean / P95) | `3528.08 ms / 7587.74 ms` |

## Breakdown by Test Scenario
| Scenario | Count | Recall@K | Faithfulness | Citation Accuracy | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| standard | 7 | 100.00% | 82.51% | 100.00% | 1301.54 |
| hinglish | 6 | 100.00% | 79.92% | 100.00% | 1330.88 |
| noisy | 6 | 100.00% | 81.61% | 100.00% | 5441.71 |
| long_recording | 7 | 100.00% | 90.84% | 100.00% | 6958.81 |
| missing_ambiguous | 7 | 100.00% | 85.71% | 85.71% | 6070.1 |
| unrelated | 7 | 100.00% | 100.00% | 100.00% | 24.92 |
