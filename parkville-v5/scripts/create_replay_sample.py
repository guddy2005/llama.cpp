"""Create replay sample from foundation dataset for catastrophic forgetting prevention.

This script:
1. Loads the foundation dataset
2. Samples 20-30% of examples as replay buffer
3. Ensures language balance (en/hi-dev/hi-ro)
4. Ensures coverage of different project types
5. Saves the replay sample for incremental training
"""
import json
import random
import hashlib
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent.parent
DATA_DIR = HERE / "data"
FOUNDATION_PATH = DATA_DIR / "foundation" / "foundation_v1.jsonl"
OUTPUT_DIR = DATA_DIR / "replay"

REPLAY_RATIO = 0.25  # 25% replay sample
MIN_PER_LANGUAGE = 20


def hash_message(msg):
    """Create a hash for deduplication."""
    content = ""
    for m in msg:
        if m["role"] in ("user", "assistant"):
            content += m["content"]
    return hashlib.md5(content.encode()).hexdigest()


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


def categorize_project_type(example):
    """Categorize example by project type."""
    content = ""
    for msg in example.get("messages", []):
        content += msg.get("content", "").lower()
    
    if "parkville" in content or "oragadam" in content:
        return "parkville"
    elif "warwick" in content:
        return "warwick"
    elif "woods" in content or "kalyan" in content:
        return "woodspring"
    elif "thane" in content:
        return "thane"
    elif "chatsworth" in content or "chartwell" in content:
        return "oragadam_tower"
    elif "mumbai" in content:
        return "mumbai"
    elif "chennai" in content:
        return "chennai"
    elif "bengaluru" in content or "bangalore" in content:
        return "bengaluru"
    elif "hyderabad" in content:
        return "hyderabad"
    return "general"


def load_foundation():
    """Load foundation dataset."""
    if not FOUNDATION_PATH.exists():
        print(f"ERROR: Foundation dataset not found at {FOUNDATION_PATH}")
        return []
    
    rows = []
    with open(FOUNDATION_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    
    print(f"Loaded {len(rows)} examples from foundation dataset")
    return rows


def stratified_sample(examples, ratio, min_per_group=20):
    """Sample with stratification by language and project type."""
    random.seed(42)
    
    # Group by language and project type
    groups = defaultdict(list)
    for ex in examples:
        lang = categorize_language(ex)
        proj = categorize_project_type(ex)
        key = f"{lang}_{proj}"
        groups[key].append(ex)
    
    sampled = []
    
    for key, group_examples in groups.items():
        n_sample = max(min_per_group, int(len(group_examples) * ratio))
        n_sample = min(n_sample, len(group_examples))
        
        shuffled = group_examples.copy()
        random.shuffle(shuffled)
        sampled.extend(shuffled[:n_sample])
        
        print(f"  {key}: {n_sample}/{len(group_examples)}")
    
    return sampled


def main():
    print("Creating replay sample from foundation dataset\n")
    
    # Load foundation
    foundation = load_foundation()
    if not foundation:
        return 1
    
    # Stratified sample
    print(f"Sampling {REPLAY_RATIO * 100}% (min {MIN_PER_LANGUAGE} per language)\n")
    replay = stratified_sample(foundation, REPLAY_RATIO, MIN_PER_LANGUAGE)
    
    print(f"\nTotal replay samples: {len(replay)}")
    
    # Language distribution
    lang_dist = defaultdict(int)
    for ex in replay:
        lang = categorize_language(ex)
        lang_dist[lang] += 1
    
    print("\nLanguage distribution in replay:")
    for lang, count in sorted(lang_dist.items()):
        print(f"  {lang}: {count}")
    
    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "foundation_replay_v1.jsonl"
    
    with open(output_path, "w", encoding="utf-8") as f:
        for ex in replay:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    
    print(f"\nSaved replay sample to {output_path}")
    
    # Create metadata
    metadata = {
        "source": "foundation_v1.jsonl",
        "replay_ratio": REPLAY_RATIO,
        "total_samples": len(replay),
        "language_distribution": dict(lang_dist),
        "min_per_language": MIN_PER_LANGUAGE,
    }
    
    metadata_path = OUTPUT_DIR / "replay_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to {metadata_path}")
    
    return 0


if __name__ == "__main__":
    exit(main())
