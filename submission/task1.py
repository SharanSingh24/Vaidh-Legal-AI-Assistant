"""Task 1: PDF pages -> checked text + entities, with duplicate/version tracking."""
import hashlib, io, json, os, re, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if (ROOT / "tessdata").exists():
    os.environ["TESSDATA_PREFIX"] = str(ROOT / "tessdata")

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

OUT = ROOT / "artifacts" / "task1"

MONTHS = ("January|February|March|April|May|June|July|August|"
          "September|October|November|December")
PATTERNS = {
    "AMOUNT": r"(?:INR|Rs\.?|₹)\s?\d(?:[\d,]*\d)?(?:\.\d+)?|\d(?:[\d,]*\d)?\s*रुपये",
    "DATE": rf"\b\d{{1,2}}\s+(?:{MONTHS}),?\s+\d{{4}}\b|\b\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}}\b",
    "LAW_REF": r"\b[Ss]ections?\s+\d+[A-Z]?(?:\(\w+\))*|\b(?:[A-Z][a-z]+ )+Act,?\s+\d{4}|धारा\s*\d+",
    "REFERENCE_NO": r"\b(?:INV|PO|OCR)-\d{4}-\d+\b",
    "ORGANISATION": r"\b[A-Z][a-z]+ (?:Components|Assemblies|Trading|Devices|Industries|Limited|Ltd)\b",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract(path, page_no, lang, method):
    """page_no is the PDF viewer page, starting at 1."""
    with fitz.open(path) as pdf:
        page = pdf[page_no - 1]
        if method == "native":
            return page.get_text()
        png = page.get_pixmap(dpi=300).tobytes("png")
    tess_lang = "hin+eng" if lang == "hi" else "eng"
    return pytesseract.image_to_string(Image.open(io.BytesIO(png)), lang=tess_lang)


def entities(text):
    found = []
    for label, pattern in PATTERNS.items():
        for m in re.finditer(pattern, text):
            found.append({"label": label, "text": m.group(), "start": m.start(), "end": m.end()})
    return sorted(found, key=lambda e: e["start"])


def cer(prediction, reference):
    """Character error rate after NFC and whitespace normalisation."""
    norm = lambda s: " ".join(unicodedata.normalize("NFC", s).split())
    p, r = norm(prediction), norm(reference)
    prev = list(range(len(p) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i]
        for j, pc in enumerate(p, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != pc)))
        prev = cur
    return prev[-1] / len(r), len(r)


def register(records, path, page, lang, method, document_id, version_id, matter_id):
    """Identical bytes become an alias; a corrected copy gets a new version."""
    digest = sha256(ROOT / path)
    for rec in records:
        if rec["sha256"] == digest and rec["matter_id"] == matter_id:
            if path != rec["path"] and path not in rec["aliases"]:
                rec["aliases"].append(path)
            return rec, "duplicate"
    status = "new"
    if any(r["document_id"] == document_id and r["matter_id"] == matter_id for r in records):
        status = "revision"
    text = extract(ROOT / path, page, lang, method)
    rec = {"document_id": document_id, "version_id": version_id, "matter_id": matter_id,
           "path": path, "aliases": [], "sha256": digest, "page": page, "language": lang,
           "method": method, "text": text, "entities": entities(text)}
    records.append(rec)
    return rec, status


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data/document_manifest.json").read_text(encoding="utf-8"))
    records = []

    # The four public sample pages: (path, page, language, method, id)
    public = [
        ("data/raw_pdfs/statute-contract_source_en.pdf", 31, "en", "native", "statute-contract-en"),
        # native text of the Hindi PDF is garbled (font mapping), so OCR it
        ("data/raw_pdfs/statute_contract_source_hi.pdf", 2, "hi", "ocr", "statute-contract-hi"),
        ("data/raw_pdfs/controlled_ocr_en_scan.pdf", 1, "en", "ocr", "controlled-ocr-en"),
        ("data/raw_pdfs/controlled_ocr_hi_scan.pdf", 1, "hi", "ocr", "controlled-ocr-hi"),
    ]
    for path, page, lang, method, doc_id in public:
        register(records, path, page, lang, method, doc_id, "v1", "shared")
        print("done:", path)

    for d in manifest["private_matter_documents"]:
        register(records, d["path"], 1, d["language"], "native",
                 d["document_id"], d["version_id"], d["matter_id"])
        print("done:", d["path"])

    dup, status = register(records, "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf",
                           2, "hi", "ocr", "statute-contract-hi-copy", "v1", "shared")
    print(f"duplicate check: {status} -> same as {dup['document_id']}")

    scores = {}
    ref_file = ROOT / "data/references/ocr_ground_truth.jsonl"
    for line in ref_file.read_text(encoding="utf-8").splitlines():
        ref = json.loads(line)
        rec = next(r for r in records if r["path"] == ref["path"])
        score, n = cer(rec["text"], ref["reference_text"])
        scores[ref["document_id"]] = {"cer": round(score, 4), "reference_chars": n,
                                      "normalisation": "NFC + collapsed whitespace"}

    for name, data in (("documents.json", records), ("ocr_metrics.json", scores)):
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))
    print(f"saved {len(records)} records to {OUT}")


if __name__ == "__main__":
    main()
