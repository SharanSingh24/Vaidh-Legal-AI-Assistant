"""Task 2: small knowledge graph (10-15 public records) and graph search for Q04, Q09, Q10.
Run: python graph.py"""
import json, re
from pathlib import Path

import networkx as nx

import search

OUT = Path(__file__).resolve().parent / "artifacts" / "task2"
CHOSEN = ["Q04", "Q09", "Q10"]
ACTS = r"(?:Contract|Arbitration|Specific Relief|Limitation) (?:and Conciliation )?Act"
LINK = re.compile(rf"[Ss]ection (\d+[A-Z]?)\b(?:\(\w+\))* of the (?:Indian )?({ACTS})")


def section_node(number, act):
    return f"{act.replace(' and Conciliation', '')} s.{number}"


def support(text, start, end):
    return " ".join(text[max(0, start - 150):end + 150].split())


def pick_records(docs, queries):
    """Records found by normal search for the chosen queries, plus statute extracts."""
    ids = [d for d, v in docs.items() if v["document_type"] == "statute"]
    found = [search.search(q["question"], "hybrid", 100, **q["filters"]) for q in queries]
    for position in range(100):
        for results in found:
            if position < len(results) and results[position]["document_id"] not in ids and len(ids) < 12:
                ids.append(results[position]["document_id"])
    return ids


def build(docs, ids):
    g = nx.MultiDiGraph()
    for i in ids:
        g.add_node(i, kind=docs[i]["document_type"], title=docs[i]["title"])
    for i in ids:
        text, seen = docs[i]["text"], set()
        for m in LINK.finditer(text):
            node = section_node(*m.groups())
            if node not in seen:
                seen.add(node)
                g.add_node(node, kind="provision", title=node)
                g.add_edge(i, node, relation="cites_section", support_document=i,
                           support=support(text, *m.span()))
        for other in ids:
            if other == i or docs[other]["document_type"] == "statute":
                continue
            party = re.split(r"\s+(?:vs?\.?|versus)\s+", docs[other]["title"], flags=re.I)[0]
            m = re.search(re.escape(party), text, re.I) if len(party) > 12 else None
            if m:
                g.add_edge(i, other, relation="mentions_case_party", support_document=i,
                           support=support(text, *m.span()))
    return g


def graph_search(g, docs, question, base):
    """Follow sections from the question and top results to other records, then fuse ranks."""
    chunks = search.index()[0]
    wanted = {section_node(n, a) for n, a in LINK.findall(question)}
    for r in base[:5]:
        if r["document_id"] in g:
            wanted |= {t for _, t in g.out_edges(r["document_id"]) if g.nodes[t]["kind"] == "provision"}
    linked = {s for node in wanted if node in g for s, _ in g.in_edges(node)}
    words = set(search.tokens(question))
    candidates = []
    for i, c in enumerate(chunks):
        if c["document_id"] in linked:
            here = {section_node(*m) for m in LINK.findall(c["text"])} & wanted
            if here:
                overlap = len(words & set(search.tokens(c["text"]))) / max(len(words), 1)
                candidates.append((overlap + 0.1 * len(here), i))
    candidates.sort(reverse=True)
    fused = {}
    for ranking in ([r["chunk_id"] for r in base], [i for _, i in candidates[:20]]):
        for position, i in enumerate(ranking, 1):
            fused[i] = fused.get(i, 0) + 1 / (60 + position)
    return [{**chunks[i], "chunk_id": i} for i in sorted(fused, key=lambda i: -fused[i])[:5]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs = {d["document_id"]: d for d in search.read_jsonl("data/clean_corpus/documents.jsonl")}
    queries = [q for q in search.queries() if q["query_id"] in CHOSEN]
    refs = {r["query_id"]: r["relevant_passages"]
            for r in search.read_jsonl("data/evaluation/retrieval_reference_passages.jsonl")}
    ids = pick_records(docs, queries)
    g = build(docs, ids)
    rows = []
    for q in queries:
        base = search.search(q["question"], "hybrid", 20, **q["filters"])
        with_graph = [r for r in graph_search(g, docs, q["question"], base)
                      if search.allowed(r, **q["filters"])]
        for name, results in (("hybrid", base[:5]), ("hybrid+graph", with_graph)):
            recall, mrr = search.metrics(results, refs[q["query_id"]])
            rows.append({"query_id": q["query_id"], "method": name, "recall@5": recall, "mrr@5": mrr})
            print(q["query_id"], f"{name:13} recall={recall:.2f} mrr={mrr:.2f}")
    links = [{"from": s, "to": t, **data} for s, t, data in g.edges(data=True)]
    (OUT / "graph.json").write_text(json.dumps(
        {"records": [{"id": i, "title": docs[i]["title"]} for i in ids], "links": links,
         "results": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"records={len(ids)} links={len(links)}")


if __name__ == "__main__":
    main()
