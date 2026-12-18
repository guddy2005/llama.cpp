"""Smoke tests for V5 core modules (no model weights needed)."""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))


def test_decompose_multiq():
    from inference.decompose import decompose, split_questions
    subs = decompose("Parkville kahan hai, price kya hai aur gym hai?")
    assert len(subs) >= 2, subs
    intents = {s["intent"] for s in subs}
    assert "location" in intents and "price" in intents, intents


def test_decompose_single():
    from inference.decompose import decompose
    subs = decompose("2 BHK ka price kya hai?")
    assert len(subs) == 1 and subs[0]["intent"] == "price"


def test_validator():
    from dataset.validator import process_file
    row = {"messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Parkville kahan hai?"},
        {"role": "assistant", "content": "Oragadam mein hai."}]}
    with tempfile.TemporaryDirectory() as d:
        inp = Path(d) / "in.jsonl"
        out = Path(d) / "out.jsonl"
        inp.write_text(json.dumps(row, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        stats = process_file(str(inp), str(out))
        assert stats["out"] == 1, stats
        got = json.loads(out.read_text(encoding="utf-8").strip())
        assert got["_lang"] == "hi-ro" and got["_category"] == "location"


def test_replay_buffer():
    from continual_learning.replay_buffer import ReplayBuffer
    with tempfile.TemporaryDirectory() as d:
        buf = ReplayBuffer(str(Path(d) / "buf.jsonl"))
        rows = [{"messages": [{"role": "user", "content": f"q{i}"},
                              {"role": "assistant", "content": f"a{i}"}],
                 "_lang": "en", "_hash": f"h{i}", "_category": "other"}
                for i in range(10)]
        assert buf.add(rows) == 10
        assert buf.add(rows[:3]) == 0  # dedup
        s = buf.sample(5, min_per_lang=2)
        assert len(s) == 5
        assert buf.stats()["total"] == 10


def test_chunker():
    from knowledge.chunker import chunk_text
    text = "\n\n".join(f"Paragraph {i} " + "word " * 100 for i in range(10))
    chunks = chunk_text(text, size_tokens=100, overlap_tokens=10)
    assert len(chunks) > 1
    assert all(len(c) > 0 for c in chunks)


def test_adapter_manager():
    from continual_learning.adapter_manager import AdapterManager
    with tempfile.TemporaryDirectory() as d:
        mgr = AdapterManager(d)
        mgr.register_candidate("V5.0", "/tmp/a", "base", "", "data.jsonl", {})
        mgr.register_candidate("V5.1", "/tmp/b", "base", "V5.0", "d2.jsonl", {})
        mgr.promote("V5.1", "reports/x.json")
        assert mgr.stable_version()["version"] == "V5.1"
        assert mgr.lineage("V5.1") == ["V5.0", "V5.1"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
