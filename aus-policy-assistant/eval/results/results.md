| Mode | Recall@5 | MRR@5 | Correct | Partial | Wrong | False refusals | Citation acc. | Correct refusals | Latency median / p90 |
|---|---|---|---|---|---|---|---|---|---|
| A vector | 77% | 0.60 | 69% | 11% | 14% | 6% | 89% | 93% | 14.7 / 20.7 s |
| B hybrid | 80% | 0.61 | 77% | 0% | 17% | 6% | 90% | 100% | 17.1 / 23.6 s |
| C hybrid + rerank | 86% | 0.65 | 74% | 9% | 11% | 6% | 88% | 100% | 16.4 / 26.1 s |

Recall@5/MRR: a passage counts if it contains the evidence quote. Correct/Partial/Wrong, citation accuracy and acceptable non-refusals: graded blind (mode hidden, order shuffled) against the gold answers by Claude answer-grader subagents (94 distinct answers). MRR@5: a relevant passage below rank 5 counts as 0. Latency excludes refusals made before the model is called (guardrail, low score).
