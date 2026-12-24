"""Build README.md, REPORT.pdf, handwritten_notes.txt and submission.zip from real artifacts."""
import json, pickle, platform, zipfile
from pathlib import Path

import fitz
import psutil

ROOT = Path(__file__).resolve().parent
A = ROOT / "artifacts"
load = lambda p: json.loads((A / p).read_text(encoding="utf-8"))
lines = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

cov, ev = load("task2/coverage.json"), load("task2/eval.json")
graph, rr, rrlog = load("task2/graph.json"), load("task3/eval.json"), load("task3/training_log.json")
ocr = load("task1/ocr_metrics.json")
roles0, roles1 = load("task4/initial_metrics.json"), load("task4/finetuned_metrics.json")
rlog, claims = load("task4/training_log.json"), load("task4/claim_checks.json")
minutes, lat = load("task4/minutes_matter-a.json"), load("task5/latency.json")
pairs = lines(A / "task3/pairs_checked.jsonl")
by_me = sum(p.get("label_source") == "student" for p in pairs)
hardware = (f"macOS {platform.mac_ver()[0]} {platform.machine()}, "
            f"{psutil.virtual_memory().total / 2**30:.0f} GB RAM, CPU only")


def agrees(c):
    return c["predicted"].startswith("supported") == c["reference"].startswith("supported")


correct = sum(map(agrees, claims))
bad = [c for c in claims if not c["reference"].startswith("supported")]
false_accept = sum(c["predicted"].startswith("supported") for c in bad)
graph_avg = {m: {k: round(sum(r[k] for r in graph["results"] if r["method"] == m) / 3, 3)
                 for k in ("recall@5", "mrr@5")} for m in ("hybrid", "hybrid+graph")}


def table(head, rows):
    cell = lambda tag, r: "".join(f"<{tag}>{x}</{tag}>" for x in r)
    return ("<table><tr>" + cell("th", head) + "</tr>"
            + "".join("<tr>" + cell("td", r) + "</tr>" for r in rows) + "</table>")


def scores(summary):
    return table(["Method", "Recall@5", "MRR@5"],
                 [[m, v["recall@5"], v["mrr@5"]] for m, v in summary.items()])


weak = sorted(roles1["per_class"].items(), key=lambda x: x[1]["f1"])[:3]
report = f"""
<h1>Technical report: local legal assistant prototype</h1>
<p>Hardware: {hardware}. Metric rule: a result is relevant if it is from the same document and covers
at least half of a reference passage. Supplied references are not exhaustive.</p>
<h2>1. Documents</h2>
<p>PyMuPDF native text, or Tesseract OCR for scans and for the Hindi Act page, whose native text is
garbled. Regex entities with offsets; SHA-256 finds duplicates; corrected files are kept as versions.
Character error rate on the two synthetic scans: English {ocr['controlled-ocr-en']['cer']},
Hindi {ocr['controlled-ocr-hi']['cer']}. Limitation: the Hindi statute page has visible OCR errors,
and two clean scans say little about real scans.</p>
<h2>2. Search</h2>
<p>{cov['records']} records, {cov['words']:,} words, {cov['passages']:,} passages (about 220 words,
40 overlap). Sparse BM25, Dense bge-small-en-v1.5, Hybrid by reciprocal rank fusion (k=60).
Ten supplied queries:</p>{scores(ev['summary'])}
<p>Knowledge graph: {len(graph['records'])} records, {len(graph['links'])} links with support text
(rule-extracted section citations and party-name mentions). Q04, Q09, Q10 average:</p>
{scores(graph_avg)}
<p>Links are followed from the top results, then fused with the Hybrid ranking. Added candidates can
push a useful passage out of the top five. Name matching can create false links.
Answers are quoted sentences, sorted into helping or limiting by word cues; no text is generated.</p>
<h2>3. Reranker</h2>
<p>ms-marco-MiniLM-L-6-v2, {len(pairs)} pairs, 16 questions; three case families held out.
Labels: {by_me} checked by me, {len(pairs) - by_me} drafted and labelled by AI (Claude) and not manually
checked. Ablation: train the classification head only, or the whole model. Epoch chosen by validation
loss. Best validation loss: head {rrlog['head_only']['best_val_loss']:.3f},
full {rrlog['full_model']['best_val_loss']:.3f}. The app uses head_only (lower validation loss). Same top-20 Hybrid candidates for every row:</p>
{scores(rr['summary'])}
<p>Limitations: very small training set; validation MRR was already 1.0, so it could not separate
models; ten queries make small differences unreliable.</p>
<h2>4. Comparison, claims and meetings</h2>
<p>Petition and reply values are read from the files at run time. Claim checker: rules using only the
claim and cited passage. Supported/unsupported decisions correct: {correct}/{len(claims)}; false
acceptance {false_accept}/{len(bad)}. The rules were written after seeing these nine examples, so this
does not measure generalisation.</p>
<p>DistilBERT with two earlier spans and one later span as context. public_eval macro-F1:
<b>initial {roles0['macro_f1']}, fine-tuned {roles1['macro_f1']}</b> (tuned on dev only,
{len(rlog['epochs'])} epochs). Weakest classes: {', '.join(f"{k} {v['f1']}" for k, v in weak)}.
Per-class precision, recall, F1 and counts are in artifacts/task4. Minutes group spans by predicted
role; wrong roles carry into the minutes (some decision or conditional sentences appear as action
items). Owner and due date come from simple rules.</p>
<h2>5. Reliability</h2>
<p>Each client's loader opens only that client's files; the meeting belongs to client A; the screen is
cleared on switching. Optimisation: result cache keyed by client, file versions, question and filters.
{lat['queries']} queries, median {lat['no_cache']['median_s']} s without cache and
{lat['cache']['median_s']} s with it (max {lat['no_cache']['max_s']} s and {lat['cache']['max_s']} s).
It returns the stored result unchanged; it helps repeated questions only and uses memory.
A simulated model failure falls back to word search, says so, and is logged.</p>
<h2>Unfinished and help used</h2>
<p>No screen for importing new documents; no generated (non-extractive) answers; English-only library
search; access control is a folder selector, not user login. Code and much of the labelling were
produced with AI help (Claude). Libraries: PyMuPDF, Tesseract, rank-bm25, sentence-transformers,
transformers, PyTorch, scikit-learn, NetworkX, Streamlit.</p>
"""
css = ("body{font-family:sans-serif;font-size:8.6px;line-height:1.25} h1{font-size:14px}"
       "h2{font-size:10.5px;margin:6px 0 2px 0} p{margin:2px 0} td,th{padding:0 10px 0 0;text-align:left}")
story = fitz.Story(html=report, user_css=css)
writer = fitz.DocumentWriter(str(ROOT / "REPORT.pdf"))
page, more, count = fitz.paper_rect("a4"), 1, 0
while more:
    device = writer.begin_page(page)
    more, _ = story.place(page + (36, 36, -36, -36))
    story.draw(device)
    writer.end_page()
    count += 1
writer.close()

pack = ROOT / "README.md"
if pack.exists() and "Lawyer assistant" not in pack.read_text(encoding="utf-8"):
    pack.rename(ROOT / "PACK_README.md")
(ROOT / "README.md").write_text(f"""# Lawyer assistant (assessment prototype)

Runs locally on CPU with no paid APIs. Tested on: {hardware}.

## Data
Unzip the supplied Applied_AI_Student_Pack and copy these code files into that folder, next to `data/`.

## Install (macOS, Miniforge)
    conda create -n vaidh python=3.11 tesseract -y
    conda activate vaidh
    pip install -r requirements.txt
    mkdir -p tessdata
    curl -L -o tessdata/eng.traineddata https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata
    curl -L -o tessdata/hin.traineddata https://github.com/tesseract-ocr/tessdata_fast/raw/main/hin.traineddata

Models download from Hugging Face on first use (bge-small, MiniLM reranker, DistilBERT).

## Prepare, train and evaluate (run in this order)
    python task1.py            # extraction, OCR score
    python search.py build     # index ({cov['build_seconds']} s on the test machine)
    python search.py eval      # Sparse, Dense, Hybrid
    python train_roles.py      # about 1.5 hours on the test machine
    python train_reranker.py   # both ablation runs; uses artifacts/task3/pairs_checked.jsonl
    python matters.py          # comparison, claims, minutes, latency, failure demo
    python graph.py            # knowledge graph

## Run the app
    streamlit run app.py

Reset the demo: stop the app, delete `artifacts/task5/trace.jsonl`, and start it again.

Model weights are not in the ZIP; the two training scripts above reproduce them (both reranker
configurations are saved under `models/`). Seeds are fixed; small numeric differences are possible.

## AI help and labels
Code was written with AI help (Claude). Reranker pairs: drafted with AI; {by_me} of {len(pairs)} checked
by me, {len(pairs) - by_me} labelled by AI. `review_pairs.py` is the manual review tool and
`apply_labels.py` recreates the label file. See REPORT.pdf for results and unfinished work.
""", encoding="utf-8")

chunks = pickle.load(open(A / "task2/chunks.pkl", "rb"))
docs = lines(ROOT / "data/clean_corpus/documents.jsonl")
q = "Q01"
first = {r["method"]: r["top_documents"][0] for r in ev["rows"] if r["query_id"] == q}
n, neg = next((i, p) for i, p in enumerate(pairs, 1) if p["split"] == "train" and p["label"] == 0
              and p["passage_family"] == p["question_family"])
link = next(x for x in graph["links"] if x["relation"] == "cites_section")
records = load("task1/documents.json")
hindi = next(r for r in records if r["document_id"] == "statute-contract-hi")
notes = [f"""Use these facts. Write each answer BY HAND, in your own words, 2-4 lines.
Check each fact against the named file before you write it.

1. File: {hindi['path']} page 2. Text starts: {' '.join(hindi['text'].split())[:160]}
   Fix: native text was garbled, so task1.py main() sets method 'ocr' for it. Output: artifacts/task1/documents.json
   Compare with the PDF page and quote ONE phrase from each.
2. Duplicate: sha256 {hindi['sha256'][:16]}... is identical for both Hindi files -> alias, function task1.register.
   Old payment sentence still opens in matter-a-response v1 (claim C03, offsets 307-360).
3. {q} first document: {first}. Records {cov['records']}, words {cov['words']}. File artifacts/task2/eval.json
4. Path: {link['from']} --{link['relation']}--> {link['to']}. Support: {link['support'][:200]}
   Averages off/on: {graph_avg}. File artifacts/task2/graph.json
5. Row {n} of artifacts/task3/pairs_checked.jsonl, document {neg['document_id']} {neg['start']}-{neg['end']},
   question: {neg['question']}  Say why it does not answer it (read the row).
   Public cases are excluded by the split assert in train_reranker.main().
6. head_only vs full_model (one change: encoder frozen or not). {rr['summary']}"""]
refs = {r["query_id"]: r["relevant_passages"]
        for r in lines(ROOT / "data/evaluation/retrieval_reference_passages.jsonl")}
found = []
for query, targets in refs.items():
    for target in {t["document_id"] for t in targets}:
        rank = {}
        for name in ("head_only", "full_model"):
            top = next(r["top_chunks"] for r in rr["rows"] if r["query_id"] == query and r["model"] == name)
            ids = [chunks[i]["document_id"] for i in top]
            rank[name] = ids.index(target) + 1 if target in ids else "not in top 5"
        if any(isinstance(v, int) for v in rank.values()):
            found.append((rank["head_only"] == rank["full_model"], query, target, rank))
_, query, target, rank = sorted(found, key=lambda x: x[0])[0]
reply = load("task4/comparison_v2.json")
date = next(r for r in reply if r["topic"] == "Payment date")
status = {c["claim_id"]: c["predicted"] for c in claims}
acts = [f"{a['span_id']} owner={a['owner']} due={a['due']}" for a in minutes.get("ACTION_ITEM", [])]
notes.append(f"""   Rank example: {query}, document {target}: {rank}. File artifacts/task3/eval.json
7. 28 March claim: with v1 (C03) {status['C03']}; with v2 (C04) {status['C04']}. matters.check_claim
   Missing petition date: {date['petition_says']['text']} -> status '{date['status']}' (comparison_v2.json)
8. Macro-F1 {roles0['macro_f1']} -> {roles1['macro_f1']}. Actions: {'; '.join(acts)}
   Context example: 'Agreed.' or 'by 10 April 2026.' only makes sense with the spans around it
   (check its predicted role in artifacts/task4/finetuned_predictions.jsonl).
9. Current reply date {date['reply_says']['values']}; old citation v1 offsets 307-360 says 28 March 2026.
   Switch to matter-b in the app and write the amounts and dates it shows. Code: matters.documents(matter).
10. Cache: median {lat['no_cache']['median_s']} s -> {lat['cache']['median_s']} s over {lat['queries']} queries,
    same stored results. Kept it; it only helps repeated questions. artifacts/task5/latency.json
""")
(ROOT / "handwritten_notes.txt").write_text("\n".join(notes), encoding="utf-8")

skip = {"vectors.npy", "chunks.pkl"}
with zipfile.ZipFile(ROOT / "submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in [*ROOT.glob("*.py"), ROOT / "README.md", ROOT / "REPORT.pdf",
              ROOT / "requirements.txt", ROOT / "pairs_proposed.jsonl", *A.rglob("*")]:
        if f.is_file() and f.name not in skip and f.name != "check_setup.py":
            z.write(f, f.relative_to(ROOT))
print(f"REPORT.pdf pages: {count} | zip: {(ROOT / 'submission.zip').stat().st_size / 1e6:.1f} MB")
