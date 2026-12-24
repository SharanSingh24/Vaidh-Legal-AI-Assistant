"""Task 4: fine-tune DistilBERT to give each meeting span one of 12 roles.
Train on train.jsonl, pick the epoch on dev.jsonl, report on public_eval.jsonl."""
import json, random, time
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "task4"
MODEL_DIR = ROOT / "models" / "roles"
BASE = "distilbert-base-uncased"
LABELS = ["FACT", "LEGAL_REFERENCE", "LEGAL_INTERPRETATION", "DOCUMENT_STATUS",
          "ACTION_ITEM", "DECISION", "RECOMMENDATION", "OPEN_QUESTION", "RISK",
          "SCHEDULED_EVENT", "DEADLINE", "OTHER"]
MAX_LEN, BATCH, EPOCHS, LR, SEED = 192, 16, 4, 5e-5, 42


def examples(split):
    """Input = the span, plus context: two spans before and one after. No gold labels."""
    out = []
    path = ROOT / "data/meetings" / f"{split}.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        meeting = json.loads(line)
        spans = meeting["spans"]
        say = lambda s: f"{s['speaker']}: {s['text']}"
        for i, s in enumerate(spans):
            before = " | ".join(say(x) for x in spans[max(0, i - 2):i])
            after = " | ".join(say(x) for x in spans[i + 1:i + 2])
            out.append({"meeting_id": meeting["meeting_id"], "span_id": s["span_id"],
                        "target": say(s), "context": f"before: {before} after: {after}",
                        "label": LABELS.index(s["label"])})
    return out


def report(gold, pred):
    p, r, f, n = precision_recall_fscore_support(
        gold, pred, labels=range(len(LABELS)), zero_division=0)
    per_class = {name: {"precision": round(float(p[i]), 3), "recall": round(float(r[i]), 3),
                        "f1": round(float(f[i]), 3), "count": int(n[i])}
                 for i, name in enumerate(LABELS)}
    return {"macro_f1": round(float(np.mean(f)), 4), "per_class": per_class}


def main():
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    random.seed(SEED)
    torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    train, dev, test = examples("train"), examples("dev"), examples("public_eval")
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)})

    def encode(rows):
        return tok([r["target"] for r in rows], [r["context"] for r in rows],
                   truncation="only_second", max_length=MAX_LEN,
                   padding=True, return_tensors="pt")

    def predict(rows):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(rows), BATCH):
                preds += model(**encode(rows[i:i + BATCH])).logits.argmax(-1).tolist()
        return preds

    def save(name, preds):
        scores = report([r["label"] for r in test], preds)
        (OUT / f"{name}_metrics.json").write_text(json.dumps(scores, indent=2))
        with open(OUT / f"{name}_predictions.jsonl", "w", encoding="utf-8") as f:
            for r, p in zip(test, preds):
                f.write(json.dumps({"meeting_id": r["meeting_id"], "span_id": r["span_id"],
                                    "gold": LABELS[r["label"]], "predicted": LABELS[p]}) + "\n")
        print(f"{name} public_eval macro-F1: {scores['macro_f1']}")

    print(f"train={len(train)} dev={len(dev)} public_eval={len(test)}")
    save("initial", predict(test))  # pretrained encoder + untrained 12-label head

    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimiser, steps // 10, steps)
    best, log, start = -1.0, [], time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(train)
        losses = []
        for step, i in enumerate(range(0, len(train), BATCH), 1):
            batch = train[i:i + BATCH]
            loss = model(**encode(batch), labels=torch.tensor([r["label"] for r in batch])).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad()
            losses.append(loss.item())
            if step % 25 == 0:
                print(f"epoch {epoch} step {step} loss {np.mean(losses[-25:]):.3f}", flush=True)
        score = report([r["label"] for r in dev], predict(dev))["macro_f1"]
        log.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
                    "dev_macro_f1": score, "seconds": round(time.time() - start)})
        print(log[-1])
        (OUT / "training_log.json").write_text(json.dumps(
            {"base": BASE, "max_len": MAX_LEN, "batch": BATCH, "lr": LR,
             "seed": SEED, "epochs": log}, indent=2))
        if score > best:
            best = score
            model.save_pretrained(MODEL_DIR)
            tok.save_pretrained(MODEL_DIR)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    save("finetuned", predict(test))


if __name__ == "__main__":
    main()
