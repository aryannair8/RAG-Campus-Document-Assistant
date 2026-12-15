"""RAG system for campus documents: LangChain + local MiniLM embeddings + Chroma + Gemini.

    python lab9_rag.py            # Tasks 1-3 demo: chunking, vector store + reload, one RAG answer
    python lab9_rag.py "question" # ask one question (chunk_size=800, k=4)
"""
import glob
import os
import sys
import time

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
DOCS_DIR = "docs"
NOT_FOUND = "I could not find this in the documents"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PROMPT = ChatPromptTemplate.from_template(
    """You are CampusBot, a document assistant for students.
Answer the question ONLY from the context below. Do not use outside knowledge.
For every answer, cite the source file name and page number, like (Source: file.pdf, page 5).
If the context does not contain the answer, reply exactly: "{not_found}".

Context:
{context}

Question: {question}
Answer:"""
)

_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return _embeddings


def get_llm():
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"), temperature=0, max_retries=2)


# ---------------------------------------------------------------- Task 1
def load_documents(docs_dir=DOCS_DIR):
    """Load every PDF / txt in docs/. Adds `file` and 1-based `page_number` metadata."""
    docs = []
    for path in sorted(glob.glob(os.path.join(docs_dir, "*"))):
        if path.lower().endswith(".pdf"):
            pages = PyPDFLoader(path).load()
        elif path.lower().endswith(".txt"):
            pages = TextLoader(path, encoding="utf-8").load()
        else:
            continue
        for p in pages:
            p.metadata["file"] = os.path.basename(path)
            p.metadata["page_number"] = int(p.metadata.get("page", 0)) + 1
        docs.extend(pages)
    return docs


def split_documents(docs, chunk_size=800, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


# ---------------------------------------------------------------- Task 2
def build_store(chunks, persist_dir):
    """Embed chunks and persist them to Chroma (with file name + page number metadata)."""
    return Chroma.from_documents(chunks, get_embeddings(), persist_directory=persist_dir, collection_name="campus_docs")


def load_store(persist_dir):
    """Reload a persisted store WITHOUT re-embedding the chunks."""
    return Chroma(persist_directory=persist_dir, embedding_function=get_embeddings(), collection_name="campus_docs")


def get_store(chunk_size, chunk_overlap=100):
    """Build once per chunk size, then reuse the persisted database."""
    persist_dir = f"chroma_db/v2_cs{chunk_size}"
    if os.path.isdir(persist_dir) and os.listdir(persist_dir):
        return load_store(persist_dir)
    chunks = split_documents(load_documents(), chunk_size, chunk_overlap)
    return build_store(chunks, persist_dir)


# ---------------------------------------------------------------- Task 3
def format_context(docs):
    return "\n\n".join(f"[{d.metadata['file']} | page {d.metadata['page_number']}]\n{d.page_content}" for d in docs)


def build_chain(store, k=4, search_type="similarity"):
    """retriever -> prompt -> LLM -> output parser."""
    kwargs = {"k": k}
    if search_type == "mmr":
        kwargs["fetch_k"] = max(20, 4 * k)
    retriever = store.as_retriever(search_type=search_type, search_kwargs=kwargs)
    return (
        {"context": retriever | RunnableLambda(format_context), "question": RunnablePassthrough(),
         "not_found": RunnableLambda(lambda _: NOT_FOUND)}
        | PROMPT | get_llm() | StrOutputParser()
    ), retriever


def invoke_with_retry(fn, arg, tries=6):
    """Free tier: wait and retry on rate limits / overload."""
    for attempt in range(tries):
        try:
            out = fn(arg)
            if isinstance(out, str):
                return out
            content = getattr(out, "content", out)
            if isinstance(content, list):  # Gemini returns a list of content blocks
                content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
            return str(content)
        except Exception as exc:
            text = str(exc)
            if attempt < tries - 1 and any(c in text for c in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "500")):
                wait = 20 * (attempt + 1)
                print(f"  [rate limited, waiting {wait}s]", flush=True)
                time.sleep(wait)
                continue
            raise


def demo():
    docs = load_documents()
    pages = {}
    for d in docs:
        pages[d.metadata["file"]] = pages.get(d.metadata["file"], 0) + 1
    print("TASK 1: documents loaded")
    for f, n in pages.items():
        print(f"  {f}: {n} pages")
    print(f"  total pages: {sum(pages.values())}")
    chunks = split_documents(docs, 800, 100)
    print(f"\n  chunks (chunk_size=800, overlap=100): {len(chunks)}")
    sample = chunks[len(chunks) // 2]
    print(f"  sample chunk ({sample.metadata['file']}, page {sample.metadata['page_number']}):\n  ---\n{sample.page_content}\n  ---")

    print("\nTASK 2: embeddings + Chroma")
    t = time.time()
    store = get_store(800)
    print(f"  store ready in {time.time() - t:.1f}s with {store._collection.count()} vectors")
    t = time.time()
    reloaded = load_store("chroma_db/v2_cs800")
    print(f"  reloaded from disk in {time.time() - t:.1f}s (no re-embedding): {reloaded._collection.count()} vectors")
    query = "What attendance is needed to appear for the examination?"
    print(f"\n  similarity search: {query!r} (score = distance, lower is closer)")
    for doc, score in reloaded.similarity_search_with_score(query, k=3):
        print(f"   score={score:.3f}  {doc.metadata['file']} page {doc.metadata['page_number']}: {doc.page_content[:110]!r}")

    print("\nTASK 3: RAG chain")
    chain, _ = build_chain(reloaded, k=4)
    print(f"  Q: {query}\n  A: {invoke_with_retry(chain.invoke, query)}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        chain, _ = build_chain(get_store(800), k=4)
        print(invoke_with_retry(chain.invoke, " ".join(sys.argv[1:])))
    else:
        demo()
