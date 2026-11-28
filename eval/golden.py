import json
import sys
from collections import Counter
from pathlib import Path

GOLDEN_PATH = Path("eval/golden_qa.json")
DOCS_DIR = Path("data/docs")
CATEGORIES = {"direct", "paraphrase", "keyword", "multi_doc", "out_of_domain"}
SPLITS = {"dev", "test"}

def normalize(text: str) -> str:
    """Lowercase and collapse whitespace, so a phrase matches across line breaks."""
    return " ".join(text.lower().split())

def load_golden(path: Path = GOLDEN_PATH, split: str | None = None) -> list[dict]:
    items = json.loads(path.read_text(encoding="UTF-8"))
    return [q for q in items if split is None or q["split"] == split]

def validate(items: list):
    errors = 0
    seen = set()
    for q in items:
        qid = q["id"]
        if qid in seen:
            print(f"FAIL {qid}: duplicate id")
            errors +=1
        seen.add(qid)
        if q.get("split") not in SPLITS:
            print(f"FAIL {qid}: split must be one of {sorted(SPLITS)}")
            errors += 1
        if q["category"] not in CATEGORIES:
            print(f"FAIL {qid}: unknown category {q['category']!r}")
            errors += 1
            continue
        if q["category"] == "out_of_domain":
            if q["relevant_docs"] or q["evidence"]:
                print(f"FAIL {qid}: out_of_domain must have no docs or evidence")
                errors += 1
            continue
        if not q["evidence"]:
            print(f"FAIL {qid}: no evidence phrases")
            errors += 1
        texts = {}
        for doc_id in q["relevant_docs"]:
            path = DOCS_DIR / f"{doc_id}.md"
            if path.exists():
                texts[doc_id] = normalize(path.read_text(encoding="UTF-8"))
            else:
                print(f"FAIL {qid}: document {doc_id!r} not found")
                errors += 1
        for phrase in q["evidence"]:
            if not any(normalize(phrase) in t for t in texts.values()):
                print(f"FAIL {qid}: evidence {phrase!r} not found in {list(texts)}")
                errors += 1
    return errors


if __name__ == "__main__":
    items = load_golden()
    errors = validate(items)
    counts = Counter(q["category"] for q in items)
    splits = Counter(q.get("split") for q in items)
    print(f"{len(items)} questions: ", dict(sorted(counts.items())))
    print("splits: ", dict(splits))
    print("OK" if errors == 0 else f"{errors} problem(s) found")
    sys.exit(1 if errors else 0)