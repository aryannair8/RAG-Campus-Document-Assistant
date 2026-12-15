# RAG System for Campus Documents (LangChain, Chroma, Gemini)

**Student name:** Aryan Nair  **Registration number:** 24215204
**Course:** BDA403-6N Agentic AI, class 6BDA

CampusBot answers student questions **only from official documents**, cites the source file and page for every answer, and replies *"I could not find this in the documents"* when the answer is not there. Embeddings run locally (free), vectors live in Chroma, and the LLM is Gemini.

## Setup and run
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # paste your free key from aistudio.google.com into .env
python download_docs.py       # fetches the 3 public PDFs into docs/
python lab9_rag.py            # Tasks 1-3 demo (chunking, Chroma + reload, RAG answer)
python lab9_rag.py "What attendance is needed to appear for the exam?"
python run_eval.py            # Tasks 4-5: 10 questions x 6 settings, results in results/
```
The key stays in `.env` (git-ignored); `chroma_db/` is also git-ignored.

**Model note:** `GEMINI_MODEL` in `.env` was set to `gemini-3.1-flash-lite`, a free Flash-family model. The suggested `gemini-3.6-flash` had run out of free quota while testing the previous lab.

## Documents used (3 public PDFs, 417 pages, no personal data)
| File | Pages | Source |
|---|---|---|
| dbatu_cse_syllabus_2023.pdf | 73 | [DBATU, Computer Science syllabus 2023-24](https://dbatu.ac.in/wp-content/uploads/2023/08/Syllabus-for-Computer-Science-Design-2023-24.pdf) |
| gbu_btech_cse_syllabus_2023.pdf | 132 | [Gautam Buddha University, B.Tech CSE syllabus](https://www.gbu.ac.in/Content/gbudata/schools/USICT/BTech_CSE_SF_Syll_June2023.pdf) |
| pondicherry_btech_cse_syllabus_2023.pdf | 212 | [Pondicherry University, B.Tech CSE regulations and syllabus 2023-24](https://www.pondiuni.edu.in/wp-content/uploads/2023/11/Syllabus_Affiliated_Eng_B.Tech_Computer-Science-Engineering-2023-24Revisedon01102024.pdf) |

These are other universities' syllabi (they contain attendance, grading, examination and internship rules). They are not my own college's handbook. The PDFs are not committed; `download_docs.py` fetches them from the links above.

## Pipeline
```mermaid
flowchart LR
  D[PDF documents] --> L[PyPDFLoader]
  L --> S[RecursiveCharacterTextSplitter<br/>800 chars, overlap 100]
  S --> E[HuggingFaceEmbeddings<br/>all-MiniLM-L6-v2, local]
  E --> V[(Chroma<br/>file + page metadata)]
  Q[Question] --> R[Retriever k=4]
  V --> R
  R --> P[Prompt: answer only from context,<br/>cite file and page]
  P --> M[Gemini]
  M --> O[StrOutputParser]
  O --> A[Answer with source]
```

## Task 1: Load and split
`PyPDFLoader` loads each PDF (417 pages). `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)` gives **1,191 chunks**. A sample chunk is printed in `results/pipeline_demo.txt` (screenshot: `screenshots/pipeline_demo.png`).

## Task 2: Embeddings and vector store
All chunks are embedded with `sentence-transformers/all-MiniLM-L6-v2` and stored in Chroma with metadata (file name and 1-based page number), persisted to `./chroma_db`. Building took about 70 s; **reloading from disk took 0.0 s with no re-embedding** (1,191 vectors). A similarity search for *"What attendance is needed to appear for the examination?"* returned these top 3 (score is the distance, lower is closer):

| Score | Source |
|---|---|
| 0.647 | pondicherry_btech_cse_syllabus_2023.pdf, page 10 (requirement for appearing for the examination) |
| 0.648 | dbatu_cse_syllabus_2023.pdf, page 6 |
| 0.826 | dbatu_cse_syllabus_2023.pdf, page 6 (65% rule) |

## Task 3: RAG chain
`retriever (k=4) -> prompt -> Gemini -> StrOutputParser`. The prompt says to answer only from the context, cite the source file and page, and otherwise reply exactly "I could not find this in the documents". Each retrieved chunk is shown to the model with its `[file | page N]` label so it can cite it.

## Task 4: Evaluation (10 questions, chunk 800, k=4, similarity)
7 questions have answers in the documents (answers read by me from the PDFs), 3 do not. "Correct" is decided automatically: a keyword/number check for answerable questions, and the exact refusal phrase for unanswerable ones. Full answers and sources are in `results/evaluation_base.md`.

| # | Question | Expected | RAG answer (short) | Source cited | Correct? |
|---|---|---|---|---|---|
| 1 | Normal duration of the B.Tech degree at DBATU? | Eight semesters | Eight semesters | DBATU p2 | Y |
| 2 | DBATU attendance below which the exam is not allowed even with the 10% concession? | Below 65% | Less than 65% | DBATU p6 | Y |
| 3 | CGPA needed for Distinction at DBATU? | 7.50 or above | Could not find | none (retrieval missed) | N |
| 4 | Minimum CGPA to pass the DBATU B.Tech? | 5.0 | 5.0 | DBATU p3 | Y |
| 5 | Total internal assessment mark for a Pondicherry theory course? | 40 marks | 40 marks | Pondicherry p8 | Y |
| 6 | Pondicherry internal marks for 91% to 95% attendance? | 4 marks | 4 marks | Pondicherry p8 | Y |
| 7 | Minimum duration of industrial training at GBU? | 4 weeks | Could not find | none (retrieval missed) | N |
| 8 | Hostel fee for first-year students? | Not in documents | Could not find | n/a | Y |
| 9 | Current Vice-Chancellor of DBATU? | Not in documents | Could not find | n/a | Y |
| 10 | Canteen opening hours? | Not in documents | Could not find | n/a | Y |

**Accuracy: 8/10.** Both errors are retrieval misses (the right page was not in the top 4), not misreadings.

### With and without RAG (2 questions to the plain LLM)
| Question | Without RAG | With RAG |
|---|---|---|
| DBATU attendance floor | Answered correctly (65%) from its own knowledge, with no source | 65%, citing DBATU page 6 |
| Current Vice-Chancellor of DBATU | Confidently named a person "as of May 2024" (not checkable against the documents and possibly out of date) | "I could not find this in the documents" |

Without RAG the model answers anything, sometimes correctly but with no citation and no way to check; with RAG every answer is tied to a page, and unknown questions are refused.

## Task 5: Retrieval experiments (same 10 questions)
Results in `results/experiments.md` (screenshot: `screenshots/experiments_table.png`).

| Setting | Accuracy (of 10) | Answerable correct (of 7) | Unanswerable correct (of 3) |
|---|---|---|---|
| base: chunk 800, k=4, similarity | 8 | 5 | 3 |
| chunk 400 | 8 | 5 | 3 |
| **chunk 1500** | **9** | 6 | 3 |
| k=2 | 8 | 5 | 3 |
| **k=8** | **9** | 6 | 3 |
| MMR (chunk 800, k=4) | 8 | 5 | 3 |

Per question: Q7 failed in every setting. Q3 failed with the base and k=2; Q4 failed only with chunk 400; Q6 failed only with MMR.

### Which setting worked best and why (about 190 words)
Bigger context helped most: accuracy was 9/10 with chunk size 1500 and with k=8, and 8/10 for the base, chunk 400, k=2 and MMR. The three unanswerable questions were refused correctly in every setting, so the grounding prompt works. Every error was on an answerable question where retrieval missed the right page, not where the model misread the text. Q7 (GBU industrial training) failed in all settings: the question's words match many syllabus pages, so the one GBU page with the rule never ranked high enough (MMR did return a GBU page, but not that one). Chunk 1500 and k=8 won probably because larger chunks keep a whole rules section together and more chunks give the right page more chances to appear, while chunk 400 splits rules apart and k=2 drops them. MMR added variety but lost the 91% to 95% attendance row. With only 10 questions, one answer is 10%, so these differences are small and not conclusive; a bigger test set would be needed to be sure.

**Limits:** one run per setting at temperature 0; the answer check is automatic (keywords), and I checked the base table by hand (the other settings were scored automatically only); documents are other universities' syllabi, not a student handbook.

## Files
```
lab9_rag.py          loading, chunking, Chroma, RAG chain, Tasks 1-3 demo
run_eval.py          Tasks 4-5: evaluation, no-RAG comparison, experiments
download_docs.py     downloads the 3 PDFs into docs/
make_screenshots.py  renders results/ to screenshots/
results/             pipeline_demo.txt, evaluation_base.md, no_rag_comparison.md, experiments.md
results.json         raw answers for every setting and question
screenshots/         demo, evaluation and experiments images
```
