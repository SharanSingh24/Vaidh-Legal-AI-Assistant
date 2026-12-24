"""Task 2: Sparse, Dense and Hybrid search over the full legal library.

python search.py build            # index all 244 records
python search.py eval             # score Q01-Q10
python search.py ask "question"   # ranked passages + short answer
"""
import json, pickle, re, sys, time, unicodedata
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "task2"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_model = _index = None


def read_jsonl(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def tokens(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).lower())


def chunk(text, size=220, overlap=40):
    """Word windows that prefer to end at a sentence end. Returns (start, end) offsets."""
    words = [m.span() for m in re.finditer(r"\S+", text)]
    spans, i = [], 0
    while i < len(words):
        j = min(i + size, len(words))
        if j < len(words):
            for k in range(j, i + size - 60, -1):
                if text[words[k - 1][1] - 1] in ".?!":
                    j = k
                    break
        spans.append((words[i][0], words[j - 1][1]))
        if j == len(words):
            break
        i = j - overlap
    return spans


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    docs = read_jsonl("data/clean_corpus/documents.jsonl")
    chunks = []
    for d in docs:
        for a, b in chunk(d["text"]):
            chunks.append({"document_id": d["document_id"], "title": d["title"],
                           "court": d["court"], "decision_date": d["decision_date"],
                           "document_type": d["document_type"],
                           "start": a, "end": b, "text": d["text"][a:b]})
    print(f"{len(docs)} records -> {len(chunks)} passages. Embedding...")
    vectors = model().encode([c["text"] for c in chunks], batch_size=32,
                             normalize_embeddings=True, show_progress_bar=True)
    np.save(OUT / "vectors.npy", vectors)
    with open(OUT / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    coverage = {"records": len(docs), "words": sum(len(d["text"].split()) for d in docs),
                "passages": len(chunks), "build_seconds": round(time.time() - start, 1),
                "used_by": ["sparse", "dense", "hybrid"]}
    (OUT / "coverage.json").write_text(json.dumps(coverage, indent=2))
    print(coverage)


def index():
    global _index
    if _index is None:
        with open(OUT / "chunks.pkl", "rb") as f:
            chunks = pickle.load(f)
        bm25 = BM25Okapi([tokens(c["text"]) for c in chunks])
        _index = chunks, bm25, np.load(OUT / "vectors.npy")
    return _index


def allowed(c, court=None, decision_date_to=None, document_type=None):
    """A passage with missing metadata fails only a filter that needs that field."""
    if court and c["court"] != court:
        return False
    if decision_date_to and (not c["decision_date"] or c["decision_date"] > decision_date_to):
        return False
    return not document_type or c["document_type"] == document_type


def search(question, method="hybrid", top=5, **filters):
    chunks, bm25, vectors = index()
    ids = np.array([i for i, c in enumerate(chunks) if allowed(c, **filters)])
    if len(ids) == 0:
        return []

    def rank(scores):
        order = np.argsort(-scores[ids])[:100]
        return [(int(ids[i]), float(scores[ids[i]])) for i in order]

    lists = {}
    if method in ("sparse", "hybrid"):
        lists["sparse"] = rank(bm25.get_scores(tokens(question)))
    if method in ("dense", "hybrid"):
        q = model().encode(QUERY_PREFIX + question, normalize_embeddings=True)
        lists["dense"] = rank(vectors @ q)
    if method == "hybrid":  # reciprocal rank fusion
        fused = {}
        for results in lists.values():
            for position, (i, _) in enumerate(results, 1):
                fused[i] = fused.get(i, 0) + 1 / (60 + position)
        ranked = sorted(fused.items(), key=lambda x: -x[1])
    else:
        ranked = lists[method]
    return [{**chunks[i], "chunk_id": i, "score": s} for i, s in ranked[:top]]


def petition_question():
    """Derive the research question from Client A's petition text."""
    import fitz
    with fitz.open(ROOT / "data/matters/matter-a/petition.pdf") as pdf:
        text = " ".join(unicodedata.normalize("NFKC", pdf[0].get_text()).split())
    m = re.search(r"\bwhether\s+(.+?)[.?]", text)
    if m:
        return f"What does the law say on whether {m.group(1)}?"
    disputed = [s for s in re.split(r"(?<=\.)\s+", text) if "disput" in s.lower()]
    return disputed[0] if disputed else text[:300]


def answer(question, results):
    """Extractive answer: the best sentence from each of the top passages."""
    if not results:
        return "The supplied sources cannot answer this: no passage passed the filters."
    q = model().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    picked = []
    for n, r in enumerate(results[:5], 1):
        sentences = [s for s in re.split(r"(?<=[.?!])\s+(?=[A-Z(])", " ".join(r["text"].split()))
                     if 8 <= len(s.split()) <= 70]
        if not sentences:
            continue
        scores = model().encode(sentences, normalize_embeddings=True) @ q
        best = int(np.argmax(scores))
        picked.append((float(scores[best]), sentences[best], n))
    if not picked or max(p[0] for p in picked) < 0.6:  # heuristic threshold
        return "The supplied sources are insufficient to answer this question."
    picked.sort(reverse=True)
    return " ".join(f"{s} [{n}]" for _, s, n in picked[:4])


def overlaps(result, ref):
    """Match rule: same document and at least 50% of the reference span covered."""
    if result["document_id"] != ref["document_id"]:
        return False
    shared = min(result["end"], ref["offset_end"]) - max(result["start"], ref["offset_start"])
    return shared >= 0.5 * (ref["offset_end"] - ref["offset_start"])


def metrics(results, refs):
    top = results[:5]
    recall = sum(any(overlaps(r, ref) for r in top) for ref in refs) / len(refs)
    mrr = next((1 / i for i, r in enumerate(top, 1) if any(overlaps(r, ref) for ref in refs)), 0.0)
    return recall, mrr


def queries():
    out = read_jsonl("data/evaluation/retrieval_queries.jsonl")
    for q in out:
        if q["input_type"] == "petition":
            q["question"] = petition_question()
        q["filters"] = {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}
    return out


def evaluate():
    refs = {r["query_id"]: r["relevant_passages"]
            for r in read_jsonl("data/evaluation/retrieval_reference_passages.jsonl")}
    rows = []
    for q in queries():
        for method in ("sparse", "dense", "hybrid"):
            res = search(q["question"], method, 5, **q["filters"])
            recall, mrr = metrics(res, refs[q["query_id"]])
            rows.append({"query_id": q["query_id"], "method": method, "question": q["question"],
                         "recall@5": recall, "mrr@5": mrr,
                         "top_documents": [r["document_id"] for r in res]})
    summary = {m: {k: round(float(np.mean([r[k] for r in rows if r["method"] == m])), 3)
                   for k in ("recall@5", "mrr@5")} for m in ("sparse", "dense", "hybrid")}
    (OUT / "eval.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    for r in rows:
        print(f"{r['query_id']} {r['method']:7} recall={r['recall@5']:.2f} mrr={r['mrr@5']:.2f}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "build":
        build()
    elif command == "eval":
        evaluate()
    elif command == "ask":
        question = sys.argv[2] if len(sys.argv) > 2 else petition_question()
        found = search(question)
        print("QUESTION:", question)
        for n, r in enumerate(found, 1):
            print(f"\n[{n}] {r['title'][:80]} ({r['document_id']} {r['start']}-{r['end']})")
            print(" ".join(r["text"].split())[:300])
        print("\nANSWER:", answer(question, found))
    else:
        print(__doc__)
