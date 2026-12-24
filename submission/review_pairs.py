"""Label every question-passage pair yourself. 1 = helps answer, 0 = does not, q = quit.
The proposed (AI-drafted) label is hidden until after you answer. Progress is saved."""
import json, textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "pairs_proposed.jsonl"
DST = ROOT / "artifacts" / "task3" / "pairs_checked.jsonl"
DST.parent.mkdir(parents=True, exist_ok=True)

pairs = [json.loads(x) for x in SRC.read_text(encoding="utf-8").splitlines()]
done = set()
if DST.exists():
    done = {json.loads(x)["pair_id"] for x in DST.read_text(encoding="utf-8").splitlines()}

for n, p in enumerate(pairs, 1):
    if p["pair_id"] in done:
        continue
    print("\n" * 3 + f"--- {n}/{len(pairs)} ---\nQUESTION: {p['question']}\n")
    print(textwrap.fill(p["text"], 100))
    answer = ""
    while answer not in ("0", "1", "q"):
        answer = input("\nDoes this passage help answer the question? (1/0/q): ").strip()
    if answer == "q":
        break
    p["label"] = int(answer)
    if p["label"] != p["proposed_label"]:
        print(f"Note: the draft said {p['proposed_label']}. Yours is saved.")
        if input("Press Enter to keep yours, or type the other label to change: ").strip() in ("0", "1"):
            p["label"] = p["proposed_label"]
    with DST.open("a", encoding="utf-8") as f:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")

checked = [json.loads(x) for x in DST.read_text(encoding="utf-8").splitlines()] if DST.exists() else []
changed = sum(c["label"] != c["proposed_label"] for c in checked)
print(f"\nchecked {len(checked)}/{len(pairs)}, you differed from the draft on {changed}")
