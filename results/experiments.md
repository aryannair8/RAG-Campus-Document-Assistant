# Task 5: retrieval experiments (same 10 questions)

| Setting | Accuracy (of 10) | Answerable Qs where retrieved text contained the answer (of 7) | Answerable Qs correct (of 7) | Unanswerable Qs correct (of 3) |
|---|---|---|---|---|
| base (chunk 800, k=4, similarity) | 8 | 6 | 5 | 3 |
| chunk 400 | 8 | 5 | 5 | 3 |
| chunk 1500 | 9 | 6 | 6 | 3 |
| k=2 | 8 | 5 | 5 | 3 |
| k=8 | 9 | 6 | 6 | 3 |
| MMR (chunk 800, k=4) | 8 | 6 | 5 | 3 |

## Per-question correctness (Y/N)

| Setting | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 |
|---|---|---|---|---|---|---|---|---|---|---|
| base (chunk 800, k=4, similarity) | Y | Y | N | Y | Y | Y | N | Y | Y | Y |
| chunk 400 | Y | Y | Y | N | Y | Y | N | Y | Y | Y |
| chunk 1500 | Y | Y | Y | Y | Y | Y | N | Y | Y | Y |
| k=2 | Y | Y | N | Y | Y | Y | N | Y | Y | Y |
| k=8 | Y | Y | Y | Y | Y | Y | N | Y | Y | Y |
| MMR (chunk 800, k=4) | Y | Y | Y | Y | Y | N | N | Y | Y | Y |
