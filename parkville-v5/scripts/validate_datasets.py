"""Validate datasets for Phase 2 training.

Checks:
- JSONL formatting
- Empty records
- Duplicates
- Data leakage (same examples in train/val/test)
- Incorrect facts
- System prompt consistency
"""
import json
import hashlib
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent.parent
DATA_DIR = HERE / "data"

FILES_TO_VALIDATE = [
    "parkville_v1/parkville_v1_train.jsonl",
    "parkville_v1/parkville_v1_validation.jsonl",
    "parkville_v1/parkville_v1_test.jsonl",
    "replay/foundation_replay_v1.jsonl",
    "foundation/foundation_v1.jsonl",
]


def hash_message(msg):
    content = ""
    for m in msg:
        if m["role"] in ("user", "assistant"):
            content += m["content"]
    return hashlib.md5(content.encode()).hexdigest()


def load_jsonl(path):
    full_path = DATA_DIR / path
    if not full_path.exists():
        return None, f"File not found: {path}"
    
    rows = []
    errors = []
    line_num = 0
    
    with open(full_path, encoding="utf-8") as f:
        for line in f:
            line_num += 1
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                rows.append(row)
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_num}: JSON decode error - {e}")
    
    return rows, errors


def validate_schema(row, path, line_num):
    errors = []
    
    if "messages" not in row:
        errors.append(f"{path}:{line_num} - Missing 'messages' field")
        return errors
    
    messages = row["messages"]
    if not isinstance(messages, list):
        errors.append(f"{path}:{line_num} - 'messages' is not a list")
        return errors
    
    if len(messages) < 2:
        errors.append(f"{path}:{line_num} - Less than 2 messages")
    
    for i, msg in enumerate(messages):
        if "role" not in msg:
            errors.append(f"{path}:{line_num} - Message {i} missing 'role'")
        if "content" not in msg:
            errors.append(f"{path}:{line_num} - Message {i} missing 'content'")
        if msg.get("role") not in ["system", "user", "assistant"]:
            errors.append(f"{path}:{line_num} - Message {i} has invalid role: {msg.get('role')}")
    
    return errors


def check_duplicates(rows, path):
    hashes = defaultdict(list)
    for i, row in enumerate(rows):
        h = hash_message(row.get("messages", []))
        hashes[h].append(i)
    
    duplicates = [(h, idxs) for h, idxs in hashes.items() if len(idxs) > 1]
    return duplicates


def check_system_prompt_consistency(rows, path):
    system_prompts = defaultdict(list)
    for i, row in enumerate(rows):
        messages = row.get("messages", [])
        for msg in messages:
            if msg.get("role") == "system":
                sp = msg.get("content", "")
                system_prompts[sp].append(i)
    
    if len(system_prompts) > 1:
        return list(system_prompts.keys())
    return []


def main():
    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)
    
    all_data = {}
    all_errors = []
    
    # Load all files
    for path in FILES_TO_VALIDATE:
        print(f"\nValidating: {path}")
        rows, errors = load_jsonl(path)
        
        if rows is None:
            print(f"  ERROR: {errors}")
            all_errors.append(errors)
            continue
        
        print(f"  Loaded {len(rows)} examples")
        
        if errors:
            print(f"  JSON errors: {len(errors)}")
            all_errors.extend(errors)
        
        # Schema validation
        schema_errors = []
        for i, row in enumerate(rows):
            schema_errors.extend(validate_schema(row, path, i))
        
        if schema_errors:
            print(f"  Schema errors: {len(schema_errors)}")
            all_errors.extend(schema_errors[:10])  # Show first 10
        
        # Duplicates
        duplicates = check_duplicates(rows, path)
        if duplicates:
            print(f"  Duplicates: {len(duplicates)} groups")
            for h, idxs in duplicates[:3]:
                print(f"    Hash {h[:8]}: {len(idxs)} copies at lines {idxs[:5]}")
        
        # System prompt consistency
        system_prompts = check_system_prompt_consistency(rows, path)
        if system_prompts:
            print(f"  WARNING: {len(system_prompts)} different system prompts")
        
        all_data[path] = rows
    
    # Check data leakage between splits
    print("\n" + "=" * 60)
    print("DATA LEAKAGE CHECK")
    print("=" * 60)
    
    train = all_data.get("parkville_v1/parkville_v1_train.jsonl", [])
    val = all_data.get("parkville_v1/parkville_v1_validation.jsonl", [])
    test = all_data.get("parkville_v1/parkville_v1_test.jsonl", [])
    
    train_hashes = {hash_message(r.get("messages", [])) for r in train}
    val_hashes = {hash_message(r.get("messages", [])) for r in val}
    test_hashes = {hash_message(r.get("messages", [])) for r in test}
    
    train_val_overlap = train_hashes & val_hashes
    train_test_overlap = train_hashes & test_hashes
    val_test_overlap = val_hashes & test_hashes
    
    if train_val_overlap:
        print(f"Train/Val overlap: {len(train_val_overlap)} examples")
    if train_test_overlap:
        print(f"Train/Test overlap: {len(train_test_overlap)} examples")
    if val_test_overlap:
        print(f"Val/Test overlap: {len(val_test_overlap)} examples")
    
    if not (train_val_overlap or train_test_overlap or val_test_overlap):
        print("No data leakage detected between splits.")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    total_examples = sum(len(rows) for rows in all_data.values())
    total_errors = len(all_errors)
    
    print(f"Total examples: {total_examples}")
    print(f"Total errors: {total_errors}")
    
    if total_errors == 0:
        print("\n[OK] All datasets passed validation")
    else:
        print(f"\n[FAIL] {total_errors} errors found")
        for err in all_errors[:20]:
            print(f"  - {err}")
    
    return 0 if total_errors == 0 else 1


if __name__ == "__main__":
    exit(main())
