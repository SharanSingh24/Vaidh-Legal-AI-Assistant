"""Task 3: fine-tune a cross-encoder reranker. Ablation: head only vs whole model.
The epoch is chosen on validation families; Q01-Q10 are only used for the final report."""
import json, random, time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import search

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "task3"
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
VARIANTS = {"head_only": {"lr": 1e-3, "freeze": True}, "full_model": {"lr": 2e-5, "freeze": False}}
EPOCHS, BATCH, SEED, CANDIDATES = 4, 8, 42, 20
tok = AutoTokenizer.from_pretrained(BASE)


def load():
    return AutoModelForSequenceClassification.from_pretrained(BASE)


def scores(model, question, texts):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            part = texts[i:i + BATCH]
            enc = tok([question] * len(part), part, truncation=True, max_length=512,
                      padding=True, return_tensors="pt")
            out += model(**enc).logits.squeeze(-1).tolist()
    return out


def validate(model, rows):
    """Mean loss and MRR over each validation question's own labelled passages."""
    losses, mrr = [], []
    for qid in sorted({r["question_id"] for r in rows}):
        group = [r for r in rows if r["question_id"] == qid]
        s = scores(model, group[0]["question"], [r["text"] for r in group])
        losses.append(float(torch.nn.functional.binary_cross_entropy_with_logits(
            torch.tensor(s), torch.tensor([float(r["label"]) for r in group]))))
        order = np.argsort(s)[::-1]
        mrr.append(next((1 / k for k, i in enumerate(order, 1) if group[i]["label"]), 0.0))
    return {"loss": round(float(np.mean(losses)), 4), "mrr": round(float(np.mean(mrr)), 4)}


def train(name, config, train_rows, val_rows):
    torch.manual_seed(SEED)
    random.seed(SEED)
    model = load()
    if config["freeze"]:
        for p in model.base_model.encoder.parameters():
            p.requires_grad = False
        for p in model.base_model.embeddings.parameters():
            p.requires_grad = False
    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["lr"])
    rows = list(train_rows)
    best, log, state, start = 1e9, [], None, time.time()
    for epoch in range(1, EPOCHS + 1):
        random.shuffle(rows)
        model.train()
        losses = []
        for i in range(0, len(rows), BATCH):
            batch = rows[i:i + BATCH]
            enc = tok([r["question"] for r in batch], [r["text"] for r in batch],
                      truncation=True, max_length=512, padding=True, return_tensors="pt")
            logits = model(**enc).logits.squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, torch.tensor([float(r["label"]) for r in batch]))
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            losses.append(loss.item())
        val = validate(model, val_rows)
        log.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
                    "val_loss": val["loss"], "val_mrr": val["mrr"]})
        print(name, log[-1], flush=True)
        if val["loss"] < best:
            best = val["loss"]
            state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.save_pretrained(ROOT / "models" / f"reranker_{name}")
    tok.save_pretrained(ROOT / "models" / f"reranker_{name}")
    return model, {**config, "best_val_loss": best, "seconds": round(time.time() - start), "log": log}


def main():
    rows = [json.loads(x) for x in
            (OUT / "pairs_checked.jsonl").read_text(encoding="utf-8").splitlines()]
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validation"]
    families = lambda rs: {r[k] for r in rs for k in ("passage_family", "question_family")}
    assert not families(train_rows) & families(val_rows), "case families leak across splits"
    splits = {s["document_id"]: s["split"] for s in search.read_jsonl("data/clean_corpus/splits.jsonl")}
    assert all(splits[r["document_id"]] == "train" for r in rows), "only train cases may be used"
    print(f"pairs={len(rows)} train={len(train_rows)} validation={len(val_rows)}")

    initial = load()
    models = {"initial": initial}
    log = {"base": BASE, "epochs": EPOCHS, "batch": BATCH, "seed": SEED,
           "pairs": len(rows), "initial_validation": validate(initial, val_rows)}
    for name, config in VARIANTS.items():
        models[name], log[name] = train(name, config, train_rows, val_rows)
    (OUT / "training_log.json").write_text(json.dumps(log, indent=2))

    refs = {r["query_id"]: r["relevant_passages"]
            for r in search.read_jsonl("data/evaluation/retrieval_reference_passages.jsonl")}
    results = []
    for q in search.queries():
        candidates = search.search(q["question"], "hybrid", CANDIDATES, **q["filters"])
        ranked = {"no_reranker": candidates}
        for name, model in models.items():
            s = scores(model, q["question"], [c["text"] for c in candidates])
            ranked[name] = [candidates[i] for i in np.argsort(s)[::-1]]
        for name, order in ranked.items():
            recall, mrr = search.metrics(order, refs[q["query_id"]])
            results.append({"query_id": q["query_id"], "model": name, "recall@5": recall,
                            "mrr@5": mrr, "top_chunks": [c["chunk_id"] for c in order[:5]]})
    summary = {m: {k: round(float(np.mean([r[k] for r in results if r["model"] == m])), 3)
                   for k in ("recall@5", "mrr@5")}
               for m in ["no_reranker", *models]}
    (OUT / "eval.json").write_text(json.dumps({"summary": summary, "rows": results}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
