"""Check system prompt diversity in datasets."""
import json
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent.parent
DATA_DIR = HERE / "data"

FILES = [
    "parkville_v1/parkville_v1_train.jsonl",
    "parkville_v1/parkville_v1_validation.jsonl",
    "parkville_v1/parkville_v1_test.jsonl",
]


def main():
    for path in FILES:
        full_path = DATA_DIR / path
        if not full_path.exists():
            continue
        
        print(f"\n{path}:")
        print("-" * 60)
        
        system_prompts = defaultdict(int)
        
        with open(full_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                messages = row.get("messages", [])
                for msg in messages:
                    if msg.get("role") == "system":
                        sp = msg.get("content", "")
                        system_prompts[sp] += 1
        
        for i, (sp, count) in enumerate(system_prompts.items(), 1):
            print(f"\nVariant {i} ({count} examples):")
            print(sp[:200] + "..." if len(sp) > 200 else sp)


if __name__ == "__main__":
    main()
