# Evaluation report

> Generated automatically by `cnrag evaluate` on 2026-12-28.
> Measured **only on synthetic notes**. Not for clinical use.

## Quality gates
| Gate | Result | Minimum | Status |
| --- | --- | --- | --- |
| De-identification recall | 99.8% | 98.0% | pass |
| De-identification precision | 100.0% | 95.0% | pass |
| Clinical terms kept | 99.9% | 98.0% | pass |
| Retrieval recall | 77.5% | 70.0% | pass |
| Answer accuracy | 51.2% | 45.0% | pass |
| Precision when answering | 89.1% | 80.0% | pass |
| Abstention recall | 97.6% | 90.0% | pass |

## De-identification
Scored on hospital `summit`, whose templates, date formats and
surnames differ from the 661 training notes. Recall is the share of PHI
tokens removed.

### What onboarding a new hospital takes
| Labeled notes from the new hospital | Recall | Precision | Notes with no PHI left |
| --- | --- | --- | --- |
| 0 | 91.2% | 100.0% | 0.0% |
| 10 | 99.6% | 100.0% | 93.2% |
| 25 | 99.7% | 100.0% | 96.1% |
| 50 | 99.8% | 100.0% | 96.1% |

On held-out patients from the hospitals it was trained on, recall is
100.0%. That number alone would have hidden the drop above.

### Rules, tagger and both (50 labeled notes)
| Method | Recall | Precision | Notes with no PHI left | Clinical terms kept |
| --- | --- | --- | --- | --- |
| rules | 61.7% | 100.0% | 0.0% | 100.0% |
| tagger | 99.5% | 100.0% | 88.1% | 99.9% |
| combined | 99.8% | 100.0% | 96.1% | 99.9% |

### By PHI type
| PHI type | Tokens | Recall with no local notes | Recall with 50 |
| --- | --- | --- | --- |
| NAME | 2451 | 71.8% | 99.1% |
| DATE | 2821 | 97.2% | 100.0% |
| PHONE | 1674 | 100.0% | 100.0% |
| ID | 1011 | 100.0% | 100.0% |
| ADDRESS | 760 | 100.0% | 100.0% |
| AGE | 21 | 100.0% | 100.0% |

## Retrieval
1643 answerable test questions. A hit is a chunk from the right note that
contains the answer.

| Retrieval | Recall@5 | MRR | Recall@5, paraphrased only |
| --- | --- | --- | --- |
| BM25 | 60.0% | 0.442 | 38.9% |
| Dense (LSA) | 56.2% | 0.413 | 33.0% |
| Hybrid | 58.7% | 0.439 | 36.9% |
| BM25 + expansion | 79.2% | 0.699 | 65.4% |
| Dense + expansion | 75.3% | 0.649 | 58.2% |
| Hybrid + expansion | 77.5% | 0.692 | 62.0% |

## Answers
Answerer: **extractive**. Test questions use wording and patients that were
not used for tuning. An answer counts only if the value is right and the cited note supports it.

| Metric | Dev wording | Test wording (95% interval) |
| --- | --- | --- |
| Right when it answers | 100.0% | 89.1% (86.9% to 90.9%) |
| Abstains when the chart has no answer | 100.0% | 97.6% (96.2% to 98.4%) |
| Answers correctly when the chart has one | 99.9% | 51.2% (48.8% to 53.6%) |
| Abstains although the chart has one | 0.1% | 43.8% (41.4% to 46.2%) |

| Topic | Questions | Answered correctly |
| --- | --- | --- |
| dose | 198 | 47.5% |
| stopped | 154 | 86.4% |
| allergy | 170 | 50.0% |
| ejection fraction | 172 | 45.3% |
| follow up | 246 | 45.9% |
| lives with | 246 | 0.0% |
| tobacco | 246 | 100.0% |
| ed reason | 136 | 50.0% |
| a1c | 75 | 32.0% |

Accuracy by wording: direct 58.3% (54.9% to 61.7%),
paraphrased 44.1% (40.8% to 47.5%).

## Limitations
* The notes are generated from templates. Real notes are longer, messier and more varied, so
  expect lower numbers and measure again before relying on this.
* 3.9% of test notes still contain at least one missed PHI token.
  A real release needs human review of a sample, not just an automated pass.
* The gap between dev and test wording comes from the hand-written vocabulary in
  `rag/terms.py`, which was tuned on the dev wording.
* The same author wrote the notes, the questions and the vocabulary.
