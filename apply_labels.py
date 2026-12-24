"""Write pairs_checked.jsonl. The first 9 keep the student's own labels; the rest are
AI-labelled (Claude, full-text read). Each row records who labelled it."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DST = ROOT / "artifacts" / "task3" / "pairs_checked.jsonl"
CHANGED = {"P31": 1, "P39": 1, "P54": 1}  # AI corrections to its own first draft


def read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


mine = {r["pair_id"]: r["label"] for r in read(DST)[:9]} if DST.exists() else {}
rows = read(ROOT / "pairs_proposed.jsonl")
for r in rows:
    pid = r["pair_id"]
    if pid in mine:
        r["label"], r["label_source"] = mine[pid], "student"
    else:
        r["label"] = CHANGED.get(pid, r["proposed_label"])
        r["label_source"] = "AI (Claude)"

DST.parent.mkdir(parents=True, exist_ok=True)
DST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
ones = sum(r["label"] for r in rows)
print(f"{len(rows)} pairs: {ones} relevant, {len(rows) - ones} not; "
      f"{len(mine)} labelled by student, {len(rows) - len(mine)} by AI")
