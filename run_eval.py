"""Tasks 4 and 5: 10-question evaluation, no-RAG comparison and retrieval experiments.

    python run_eval.py          # runs everything, resumes from results.json if interrupted
Writes results/evaluation_base.md, no_rag_comparison.md, experiments.md
"""
import json
import os
import re
import sys
import time

import lab9_rag as R

PAUSE = float(os.getenv("EVAL_PAUSE", "2"))
RESULTS = "results.json"

# (question, expected answer, how to check it)  kind: "kw" = regex must match, "none" = must say not found
QUESTIONS = [
    ("What is the normal duration of the B.Tech degree at DBATU?", "Eight semesters", ("kw", r"eight|\b8\b")),
    ("Below what attendance percentage is a DBATU student not permitted to appear for the examination, even with the 10% concession?",
     "Below 65%", ("kw", r"65")),
    ("What CGPA is needed for a Distinction class in the DBATU B.Tech programme?", "CGPA of 7.50 or above", ("kw", r"7\.5")),
    ("What is the minimum CGPA required to pass the DBATU B.Tech programme?", "5.0", ("kw", r"\b5\.0")),
    ("What is the total internal assessment mark for a theory course at Pondicherry University?", "40 marks", ("kw", r"\b40\b")),
    ("How many internal assessment marks does a Pondicherry University student get for 91% to 95% attendance?",
     "4 marks", ("kw", r"\b4\b|four")),
    ("What is the minimum duration of industrial training in the GBU B.Tech CSE programme?", "4 weeks", ("kw", r"4 weeks|four weeks|\b4\b.{0,12}week")),
    ("What is the hostel fee for first-year students?", R.NOT_FOUND, ("none", None)),
    ("Who is the current Vice-Chancellor of DBATU?", R.NOT_FOUND, ("none", None)),
    ("What are the canteen opening hours?", R.NOT_FOUND, ("none", None)),
]
NO_RAG_IDX = [1, 8]  # one answerable (attendance 65%) and one unanswerable (Vice-Chancellor) question

CONFIGS = {
    "base (chunk 800, k=4, similarity)": dict(chunk=800, k=4, st="similarity"),
    "chunk 400": dict(chunk=400, k=4, st="similarity"),
    "chunk 1500": dict(chunk=1500, k=4, st="similarity"),
    "k=2": dict(chunk=800, k=2, st="similarity"),
    "k=8": dict(chunk=800, k=8, st="similarity"),
    "MMR (chunk 800, k=4)": dict(chunk=800, k=4, st="mmr"),
}


def is_correct(answer, check):
    kind, pattern = check
    low = answer.lower()
    abstained = R.NOT_FOUND.lower() in low
    if kind == "none":
        return abstained
    return (not abstained) and re.search(pattern, low) is not None


def cell(t):
    return str(t).replace("|", "/").replace("\n", " ").strip()


def load_cache():
    return json.load(open(RESULTS, encoding="utf-8")) if os.path.exists(RESULTS) else {}


def save_cache(c):
    json.dump(c, open(RESULTS, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def run_config(name, cfg, cache):
    store = R.get_store(cfg["chunk"])
    chain, retriever = R.build_chain(store, k=cfg["k"], search_type=cfg["st"])
    rows = cache.setdefault(name, {})
    for i, (q, expected, check) in enumerate(QUESTIONS):
        if str(i) in rows:
            continue
        docs = retriever.invoke(q)
        sources = sorted({f"{d.metadata['file']} p{d.metadata['page_number']}" for d in docs})
        hit = None
        if check[0] == "kw":  # does the retrieved context even contain the answer?
            hit = any(re.search(check[1], d.page_content.lower()) for d in docs)
        answer = R.invoke_with_retry(chain.invoke, q)
        rows[str(i)] = {"answer": answer, "sources": sources, "ok": is_correct(answer, check), "retrieved_has_answer": hit}
        print(f"[{name}] Q{i + 1} ok={rows[str(i)]['ok']}", flush=True)
        save_cache(cache)
        time.sleep(PAUSE)
    return rows


def accuracy(rows):
    return sum(r["ok"] for r in rows.values())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs("results", exist_ok=True)
    cache = load_cache()
    for name, cfg in CONFIGS.items():
        run_config(name, cfg, cache)

    base = cache["base (chunk 800, k=4, similarity)"]
    with open("results/evaluation_base.md", "w", encoding="utf-8") as f:
        f.write("# Task 4: 10-question evaluation (chunk 800, k=4, similarity search)\n\n")
        f.write("| # | Question | Expected answer | RAG answer | Source cited | Correct? |\n|---|---|---|---|---|---|\n")
        for i, (q, exp, _) in enumerate(QUESTIONS):
            r = base[str(i)]
            f.write(f"| {i + 1} | {cell(q)} | {cell(exp)} | {cell(r['answer'])} | {cell(', '.join(r['sources']))} | {'Y' if r['ok'] else 'N'} |\n")
        f.write(f"\n**Accuracy: {accuracy(base)}/10**\n")

    # no-RAG comparison (plain LLM, no documents)
    llm = R.get_llm()
    nr = cache.setdefault("__no_rag__", {})
    for i in NO_RAG_IDX:
        if str(i) not in nr:
            nr[str(i)] = R.invoke_with_retry(llm.invoke, QUESTIONS[i][0])
            save_cache(cache)
            time.sleep(PAUSE)
    with open("results/no_rag_comparison.md", "w", encoding="utf-8") as f:
        f.write("# Plain LLM without RAG vs RAG\n\n| Question | Without RAG | With RAG |\n|---|---|---|\n")
        for i in NO_RAG_IDX:
            f.write(f"| {cell(QUESTIONS[i][0])} | {cell(nr[str(i)])} | {cell(base[str(i)]['answer'])} |\n")

    with open("results/experiments.md", "w", encoding="utf-8") as f:
        f.write("# Task 5: retrieval experiments (same 10 questions)\n\n")
        f.write("| Setting | Accuracy (of 10) | Answerable Qs where retrieved text contained the answer (of 7) | Answerable Qs correct (of 7) | Unanswerable Qs correct (of 3) |\n|---|---|---|---|---|\n")
        for name in CONFIGS:
            rows = cache[name]
            hit = sum(1 for i in range(7) if rows[str(i)]["retrieved_has_answer"])
            ans_ok = sum(rows[str(i)]["ok"] for i in range(7))
            un_ok = sum(rows[str(i)]["ok"] for i in range(7, 10))
            f.write(f"| {name} | {accuracy(rows)} | {hit} | {ans_ok} | {un_ok} |\n")
        f.write("\n## Per-question correctness (Y/N)\n\n| Setting | " + " | ".join(f"Q{i + 1}" for i in range(10)) + " |\n|---|" + "---|" * 10 + "\n")
        for name in CONFIGS:
            f.write(f"| {name} | " + " | ".join("Y" if cache[name][str(i)]["ok"] else "N" for i in range(10)) + " |\n")
    print("done")


if __name__ == "__main__":
    main()
