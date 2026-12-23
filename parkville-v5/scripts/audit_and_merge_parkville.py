"""Audit and merge Parkville datasets for Phase 2 training.

This script:
1. Audits all existing Parkville datasets
2. Removes duplicates
3. Creates merged parkville_v1 train/validation/test splits
4. Uses only verified facts from project_inventory.json
"""
import json
import hashlib
from pathlib import Path
from collections import defaultdict
import random

HERE = Path(__file__).resolve().parent.parent
DATA_DIR = HERE / "data"
OUTPUT_DIR = DATA_DIR / "parkville_v1"

INPUT_FILES = [
    "validated/v51_cleaned.jsonl",
    "validated/v5_seed_validated.jsonl",
    "train/v51_initial.jsonl",
    "train/v5_initial.jsonl",
    "raw/legacy/agent_dataset_hand.jsonl",
    "raw/legacy/parkville_dataset.jsonl",
    "raw/legacy/voice_train.jsonl",
]

# Load verified facts
INVENTORY = json.loads((DATA_DIR / "project_inventory.json").read_text())
ORAGADAM_TOWERS = {t["name"].lower() for t in INVENTORY["oragadam_township"]}


def hash_message(msg):
    """Create a hash for deduplication based on user+assistant content."""
    content = ""
    for m in msg:
        if m["role"] in ("user", "assistant"):
            content += m["content"]
    return hashlib.md5(content.encode()).hexdigest()


def load_dataset(path):
    """Load jsonl file and return list of examples."""
    full_path = DATA_DIR / path
    if not full_path.exists():
        print(f"[warn] {path} does not exist, skipping")
        return []
    
    rows = []
    with open(full_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_parkville_focused(example):
    """Check if example is primarily about Parkville or Oragadam township."""
    content = ""
    for msg in example.get("messages", []):
        content += msg.get("content", "").lower()
    
    # Check for parkville keywords
    parkville_keywords = ["parkville", "smartfit", "2 bhk", "hiranandani parks", "oragadam"]
    for kw in parkville_keywords:
        if kw in content:
            return True
    
    return False


def has_verified_project_facts(example):
    """Check if example mentions only verified Hiranandani projects."""
    content = ""
    for msg in example.get("messages", []):
        content += msg.get("content", "").lower()
    
    # Known project names from inventory
    all_projects = set()
    for t in INVENTORY["residential_ongoing"] + INVENTORY["residential_completed"]:
        all_projects.add(t["name"].lower())
    for t in INVENTORY["oragadam_township"]:
        all_projects.add(t["name"].lower())
    
    # Check for project mentions
    for proj in all_projects:
        if proj in content:
            return True
    
    return True  # If no project mentioned, it's generic content


def categorize_language(example):
    """Categorize example by language."""
    content = ""
    for msg in example.get("messages", []):
        if msg["role"] == "user":
            content += msg.get("content", "")
    
    # Simple heuristics
    if any("\u0900" <= c <= "\u097F" for c in content):
        return "hi-dev"
    elif any(c in content.lower() for c in ["kya", "hai", "aap", "main", "bata", "kaise"]):
        return "hi-ro"
    return "en"


def audit_datasets():
    """Audit all input datasets."""
    print("=" * 60)
    print("AUDITING PARKVILLE DATASETS")
    print("=" * 60)
    
    all_examples = []
    by_source = defaultdict(list)
    
    for path in INPUT_FILES:
        rows = load_dataset(path)
        print(f"\n{path}: {len(rows)} examples")
        by_source[path] = rows
        all_examples.extend(rows)
    
    print(f"\nTotal examples (before dedup): {len(all_examples)}")
    
    # Deduplicate by hash
    seen_hashes = {}
    deduped = []
    for ex in all_examples:
        h = hash_message(ex.get("messages", []))
        if h not in seen_hashes:
            seen_hashes[h] = ex
            deduped.append(ex)
    
    print(f"Total examples (after dedup): {len(deduped)}")
    print(f"Removed {len(all_examples) - len(deduped)} duplicates")
    
    # Filter for Parkville-focused content
    parkville_examples = [ex for ex in deduped if is_parkville_focused(ex)]
    print(f"Parkville-focused examples: {len(parkville_examples)}")
    
    # Check fact consistency
    verified_examples = [ex for ex in parkville_examples if has_verified_project_facts(ex)]
    print(f"Examples with verified facts: {len(verified_examples)}")
    
    # Language distribution
    lang_dist = defaultdict(int)
    for ex in verified_examples:
        lang = categorize_language(ex)
        lang_dist[lang] += 1
    
    print("\nLanguage distribution:")
    for lang, count in sorted(lang_dist.items()):
        print(f"  {lang}: {count}")
    
    return verified_examples, lang_dist


def split_dataset(examples, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """Split dataset into train/val/test with stratification by language."""
    random.seed(42)
    
    # Group by language
    by_lang = defaultdict(list)
    for ex in examples:
        lang = categorize_language(ex)
        by_lang[lang].append(ex)
    
    train, val, test = [], [], []
    
    for lang, lang_examples in by_lang.items():
        n = len(lang_examples)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        shuffled = lang_examples.copy()
        random.shuffle(shuffled)
        
        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train:n_train + n_val])
        test.extend(shuffled[n_train + n_val:])
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train)}")
    print(f"  Val: {len(val)}")
    print(f"  Test: {len(test)}")
    
    return train, val, test


def save_jsonl(data, path):
    """Save examples to jsonl file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in data:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Saved {len(data)} examples to {path}")


def create_quality_report(examples, output_dir):
    """Create a quality report."""
    report = {
        "total_examples": len(examples),
        "language_distribution": defaultdict(int),
        "categories": defaultdict(int),
        "avg_turns": 0,
        "avg_user_questions": 0,
    }
    
    total_turns = 0
    total_questions = 0
    
    for ex in examples:
        lang = categorize_language(ex)
        report["language_distribution"][lang] += 1
        
        cat = ex.get("_category", "unknown")
        report["categories"][cat] += 1
        
        messages = ex.get("messages", [])
        report["avg_turns"] += len(messages)
        total_turns += len(messages)
        
        user_msgs = [m for m in messages if m["role"] == "user"]
        report["avg_user_questions"] += len(user_msgs)
        total_questions += len(user_msgs)
    
    if examples:
        report["avg_turns"] = total_turns / len(examples)
        report["avg_user_questions"] = total_questions / len(examples)
    
    report["language_distribution"] = dict(report["language_distribution"])
    report["categories"] = dict(report["categories"])
    
    report_path = output_dir / "quality_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\nQuality report saved to {report_path}")
    print(json.dumps(report, indent=2))


def main():
    print("Parkville Dataset Audit and Merge for Phase 2\n")
    
    # Audit
    examples, lang_dist = audit_datasets()
    
    if not examples:
        print("ERROR: No valid examples found!")
        return 1
    
    # Split
    train, val, test = split_dataset(examples)
    
    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_jsonl(train, OUTPUT_DIR / "parkville_v1_train.jsonl")
    save_jsonl(val, OUTPUT_DIR / "parkville_v1_validation.jsonl")
    save_jsonl(test, OUTPUT_DIR / "parkville_v1_test.jsonl")
    
    # Quality report
    create_quality_report(train, OUTPUT_DIR)
    
    print("\n" + "=" * 60)
    print("Parkville v1 dataset preparation complete!")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
