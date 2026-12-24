"""Tasks 4 and 5: client separation, petition vs reply, claim checks, minutes,
cached research with a safe fallback. Run: python matters.py"""
import hashlib, json, os, re, time, unicodedata
from pathlib import Path

import fitz

import search

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE = rf"\d{{1,2}} (?:{MONTHS}) \d{{4}}"
AMOUNT = r"INR \d(?:[\d,]*\d)?"
MEETINGS = {"matter-a": "matter-a-meeting"}  # ownership: only client A has a meeting
_cache = {}


class AccessError(Exception):
    pass


def manifest():
    return json.loads((ROOT / "data/document_manifest.json").read_text(encoding="utf-8"))


def documents(matter):
    """Only this client's files are ever opened."""
    out = []
    for d in manifest()["private_matter_documents"]:
        if d["matter_id"] == matter:
            with fitz.open(ROOT / d["path"]) as pdf:
                out.append({**d, "text": pdf[0].get_text()})
    return out


def latest(matter, document_id):
    versions = [d for d in documents(matter) if d["document_id"] == document_id]
    return max(versions, key=lambda d: int(d["version_id"].lstrip("v")))


def flat(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def sentences(text):
    return [s for s in re.split(r"(?<=\.)\s+(?=[A-Z])", flat(text)) if len(s.split()) > 3]


def statement(doc, words, value=None):
    """First sentence containing any of the words (and the value pattern)."""
    for s in sentences(doc["text"]):
        s = re.sub(r"^(?:[PRB]\d\.\s*)", "", s)
        if re.search(words, s, re.I) and (value is None or re.search(value, s)):
            found = re.findall(value, s) if value else []
            return {"text": s, "values": found, "source": f"{doc['document_id']} {doc['version_id']} p1"}
    return None


def compare(matter="matter-a", response_version=None):
    docs = documents(matter)
    petition = next(d for d in docs if d["document_id"].endswith("petition"))
    replies = [d for d in docs if d["document_id"].endswith("response")]
    reply = (next(d for d in replies if d["version_id"] == response_version) if response_version
             else latest(matter, replies[0]["document_id"]))
    topics = [("Invoice amount", r"invoice .* for INR", AMOUNT),
              ("Amount paid", r"received|was paid", AMOUNT),
              ("Payment date", r"paid on|date of the .* receipt", DATE),
              ("No-dues certificate", r"no-dues certificate", None),
              ("Court finding", r"court (?:finding|ﬁnding)", None)]
    rows = []
    for topic, words, value in topics:
        if topic == "Payment date":
            left = statement(petition, r"does not state the date") or statement(petition, r"paid on|received on", value)
        else:
            left = statement(petition, words, value)
        right = statement(reply, words, value)
        if topic == "Court finding":
            status = "no finding recorded"
        elif not left or not right or "does not state" in left["text"]:
            status = "missing on one side"
        elif value:
            status = "agree" if left["values"][-1] == right["values"][-1] else "conflict"
        else:
            status = "conflict" if re.search("disput|denies", left["text"] + right["text"], re.I) else "both mention"
        rows.append({"topic": topic, "petition_says": left, "reply_says": right, "status": status})
    return rows


def check_claim(matter, claim, evidence):
    """Rule-based. Uses only the claim and the cited passage, never reference labels."""
    doc_id = evidence["document_id"]
    owner = next((d["matter_id"] for d in manifest()["private_matter_documents"]
                  if d["document_id"] == doc_id), None)
    if owner and owner != matter:
        return "rejected_wrong_client", "cited file belongs to another client; not opened"
    if owner:
        version = evidence.get("version_id") or latest(matter, doc_id)["version_id"]
        doc = next(d for d in documents(matter)
                   if d["document_id"] == doc_id and d["version_id"] == version)
        passage = doc["text"][evidence["offset_start"]:evidence["offset_end"]]
    else:
        record = next((d for d in search.read_jsonl("data/clean_corpus/documents.jsonl")
                       if d["document_id"] == doc_id), None)
        if record is None:
            return "citation_not_found", doc_id
        passage = record["text"][evidence["offset_start"]:evidence["offset_end"]]
        if re.search(rf"{AMOUNT}|\bpaid\b", claim):
            return "unsupported_law_is_not_proof_of_private_fact", "a court authority cannot show this payment"
    p, c = flat(passage), flat(claim)
    if re.search(r"court (found|held)", c, re.I) and owner:
        return "unsupported_attribution", "source is a party's document, not a court finding"
    if re.search(r"does not state", p) and re.search(DATE, c):
        return "unsupported_missing_information", "the source says it does not state this"
    if re.search(r"parties agree", c, re.I) and re.search(r"disput|denies", p, re.I):
        return "unsupported_conflicting_accounts", "the source records a dispute"
    missing = [v for v in re.findall(rf"{AMOUNT}|{DATE}", c) if v not in p]
    if missing:
        return "unsupported_by_cited_text", f"not in the passage: {', '.join(missing)}"
    return "supported_as_party_assertion" if owner else "supported_by_cited_text", p


def predict_roles(matter):
    """Run the fine-tuned model on this client's meeting only."""
    if matter not in MEETINGS:
        raise AccessError(f"no meeting belongs to {matter}")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import train_roles
    path = ROOT / "models" / "roles"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    rows = [r for r in train_roles.examples("public_eval") if r["meeting_id"] == MEETINGS[matter]]
    out = []
    with torch.no_grad():
        for r in rows:
            enc = tok(r["target"], r["context"], truncation="only_second",
                      max_length=train_roles.MAX_LEN, return_tensors="pt")
            label = train_roles.LABELS[int(model(**enc).logits.argmax())]
            speaker, text = r["target"].split(": ", 1)
            out.append({"span_id": r["span_id"], "speaker": speaker, "text": text, "role": label})
    return out


def minutes(matter="matter-a", spans=None):
    spans = spans or predict_roles(matter)
    groups = {}
    for i, s in enumerate(spans):
        item = {k: s[k] for k in ("span_id", "speaker", "text")}
        if s["role"] == "ACTION_ITEM":
            text = s["text"]
            named = re.match(r"(\w+), please", text)
            item["owner"] = (named.group(1) if named else
                             s["speaker"] if re.match(r"I (will|accept)", text) else "unassigned")
            after = spans[i + 1] if i + 1 < len(spans) else None
            joined = text
            if after and after["speaker"] == s["speaker"] and after["text"].startswith("by "):
                joined += " " + after["text"]
            due = re.search(rf"by ({DATE})", joined)
            item["due"] = due.group(1) if due else "not set"
        groups.setdefault(s["role"], []).append(item)
    return groups


def log_event(event):
    path = ART / "task5" / "trace.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%H:%M:%S"), **event}) + "\n")


def rerank(question, results):
    path = ROOT / "models" / "reranker_full_model"
    if "reranker" not in _cache:
        from sentence_transformers import CrossEncoder
        _cache["reranker"] = CrossEncoder(str(path), max_length=512)
    scores = _cache["reranker"].predict([(question, r["text"]) for r in results])
    order = sorted(range(len(results)), key=lambda i: -scores[i])
    return [results[i] for i in order]


def research(matter, question, filters=None, fail=False, use_cache=True):
    """Hybrid + trained reranker over the shared law library. Cache is per client."""
    filters = filters or {}
    versions = [d["sha256"] for d in manifest()["private_matter_documents"] if d["matter_id"] == matter]
    key = hashlib.sha256(json.dumps([matter, versions, question, filters]).encode()).hexdigest()
    if use_cache and not fail and key in _cache:
        return {**_cache[key], "cached": True}
    try:
        if fail:
            raise RuntimeError("simulated: preferred model unavailable")
        found = rerank(question, search.search(question, "hybrid", 20, **filters))[:5]
        out = {"status": "ok", "method": "hybrid+reranker", "results": found}
    except Exception as error:
        found = search.search(question, "sparse", 5, **filters)
        out = {"status": "degraded", "method": "sparse word search only", "results": found,
               "error": f"{type(error).__name__}: {error}"}
    log_event({"matter": matter, "status": out["status"], "error": out.get("error")})
    if out["status"] == "ok":
        _cache[key] = out
    return {**out, "cached": False}


LIMIT_CUES = (r"cannot (?:be referred|raise|later claim)|not be referred|not arbitrable|"
              r"\bis barred\b|stands? discharged|nor any dispute survives|lacking in credibility")


def answer(results):
    """Quoted sentences with the sentence before them, split by whether they may limit a claim."""
    helps, limits = [], []
    for n, r in enumerate(results, 1):
        parts = re.split(r"(?<=[.?!])\s+(?=[A-Z(])", flat(r["text"]))
        for i, s in enumerate(parts):
            if re.search(r"no.?dues?|no.?claim|discharge|arbitra|settlement", s, re.I) and 8 <= len(s.split()) <= 60:
                quote = f"{parts[i - 1] if i else ''} {s}".strip() + f" [{n}]"
                (limits if re.search(LIMIT_CUES, s, re.I) else helps).append(quote)
                break
    return {"may_help_or_context": helps[:3], "may_limit": limits[:3],
            "note": "Sorted by simple word cues. Read each source before relying on it."}


def main():
    out4, out5 = ART / "task4", ART / "task5"
    out4.mkdir(parents=True, exist_ok=True)
    out5.mkdir(parents=True, exist_ok=True)
    save = lambda p, d: p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")

    for version in ("v1", "v2"):
        rows = compare("matter-a", version)
        save(out4 / f"comparison_{version}.json", rows)
        date = next(r for r in rows if r["topic"] == "Payment date")["reply_says"]["values"]
        print(f"reply {version} payment date: {date}")

    refs = search.read_jsonl("data/references/claim_checks.jsonl")
    checks = []
    for c in refs:
        status, reason = check_claim(c["matter_id"], c["claim"], c["cited_evidence"])
        checks.append({"claim_id": c["claim_id"], "claim": c["claim"],
                       "predicted": status, "reason": reason, "reference": c["reference_status"]})
        print(c["claim_id"], status, "| reference:", c["reference_status"])
    save(out4 / "claim_checks.json", checks)

    meeting = minutes("matter-a")
    save(out4 / "minutes_matter-a.json", meeting)
    for a in meeting.get("ACTION_ITEM", []):
        print("ACTION", a["span_id"], "owner:", a["owner"], "| due:", a["due"])
    metrics = json.loads((out4 / "finetuned_metrics.json").read_text())
    print("fine-tuned public_eval macro-F1:", metrics["macro_f1"])
    try:
        minutes("matter-b")
    except AccessError as e:
        print("scope check OK:", e)

    questions = [q["question"] for q in search.queries()]
    research("matter-a", questions[0], use_cache=False)  # load models before timing
    timings = {}
    for name, use_cache in (("no_cache", False), ("cache", True)):
        if use_cache:
            for q in questions:
                research("matter-a", q)
        times = []
        for q in questions:
            start = time.perf_counter()
            research("matter-a", q, use_cache=use_cache)
            times.append(time.perf_counter() - start)
        times.sort()
        timings[name] = {"median_s": round(times[len(times) // 2], 4), "max_s": round(times[-1], 4)}
    save(out5 / "latency.json", {"queries": len(questions), **timings,
                                 "trade_off": "cache uses memory; keyed by client and file versions"})
    print("latency:", timings)
    failed = research("matter-a", questions[0], fail=True)
    save(out5 / "failure_demo.json", {k: failed[k] for k in ("status", "method", "error")})
    print("failure demo:", failed["status"], "->", failed["method"])

    b = research("matter-b", "What amount and payment date are stated for INV-2026-017?")
    leak = "A-CEDAR-741" in json.dumps([b, compare_text("matter-b")])
    print("client B output contains A's private string:", leak)


def compare_text(matter):
    return [{"source": d["document_id"], "amounts": re.findall(AMOUNT, flat(d["text"])),
             "dates": re.findall(DATE, flat(d["text"]))} for d in documents(matter)]


if __name__ == "__main__":
    main()
