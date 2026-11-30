| Mode | Recall@5 | MRR@5 | Correct | Partial | Wrong | False refusals | Citation acc. | Correct refusals | Latency median / p90 |
|---|---|---|---|---|---|---|---|---|---|
| C hybrid + rerank | 86% | 0.66 | 74% | 9% | 11% | 6% | 88% | 100% | 17.1 / 26.9 s |

Recall@5/MRR: a passage counts if it contains the evidence quote. Correct/Partial/Wrong, citation accuracy and acceptable non-refusals: graded blind (mode hidden, order shuffled) against the gold answers by Claude answer-grader subagents (34 distinct answers). MRR@5: a relevant passage below rank 5 counts as 0. Latency excludes refusals made before the model is called (guardrail, low score).
