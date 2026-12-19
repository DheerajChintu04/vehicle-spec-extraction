| Metric (44 questions) | openai/gpt-oss-20b | openai/gpt-oss-120b |
|---|---|---|
| Accuracy, single-answer questions | 91.9% | 97.3% |
|   torque / spec / capacity | 100.0% / 70.0% / 100.0% | 100.0% / 90.0% / 100.0% |
| Completeness, multi-section | 83.3% | 100.0% |
| Correctly answered nothing (no answer exists) | 100.0% | 100.0% |
| Retrieval hit@5 (answer chunk sent to LLM) | 97.3% | 97.3% |
| Extraction accuracy when chunk was sent | 94.4% | 100.0% |
| Errors: retrieval / extraction | 1 / 2 | 1 / 0 |
| Made-up answers | 0 | 0 |
| Invalid JSON after retry / repair retries | 0 / 0 | 0 / 0 |
| Grounding rejections | 0 | 0 |
| Avg tokens per question | 1434 | 1455 |
| Median seconds (uncached) | 0.77 | 1.01 |

**Right-sizing rule** (smallest model with at most 1 more error than the best): **openai/gpt-oss-120b**
