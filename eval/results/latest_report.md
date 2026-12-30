# AI Meeting Assistant — Evaluation Report

- **Engine:** `agentic` | **Mode:** `offline` | **Questions:** `40` (`26` answerable, `14` missing/unrelated)
- **Chunking:** `chunk_size=350`, `overlap=50`, `K=5`

## Core Metrics
| Metric | Score |
| :--- | :--- |
| Average Word Error Rate (WER) | `9.66%` |
| Retrieval Recall@5 (Answerable) | `100.00%` |
| Answer Faithfulness (Overall) | `97.50%` |
| Unanswerable / Unrelated Refusal Accuracy | `92.86%` |
| Citation Accuracy (Overall) | `97.50%` |
| Query Latency (Mean / P95) | `57.75 ms / 101.43 ms` |

## Breakdown by Test Scenario
| Scenario | Count | Recall@K | Faithfulness | Citation Accuracy | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| standard | 7 | 100.00% | 100.00% | 100.00% | 60.52 |
| hinglish | 6 | 100.00% | 100.00% | 100.00% | 58.51 |
| noisy | 6 | 100.00% | 100.00% | 100.00% | 60.59 |
| long_recording | 7 | 100.00% | 100.00% | 100.00% | 81.31 |
| missing_ambiguous | 7 | 100.00% | 85.71% | 85.71% | 84.06 |
| unrelated | 7 | 100.00% | 100.00% | 100.00% | 2.04 |
