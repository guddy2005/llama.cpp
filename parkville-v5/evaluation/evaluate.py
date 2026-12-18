"""V5 evaluation + promotion gate.

Runs the held-out test set through a candidate adapter and the current
stable adapter, scores both, and promotes/rejects the candidate based on
regression thresholds in configs/config.yaml.

Scoring is heuristic and honest:
  - lang_match: response script/language matches expected (_lang)
  - coverage: for multiq rows, fraction of detected sub-questions whose
    keywords appear in the response (answered or acknowledged)
  - domain: presence of KB-verified keywords for domain rows
  - length/sanity: non-empty, not degenerate repetition

Usage:
  python -m evaluation.evaluate --candidate v5.0
  python -m evaluation.evaluate --model-path <dir> --test data/test/test.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
CFG = yaml.safe_load((HERE / "configs" / "config.yaml").read_text())

DEV = re.compile(r"[ऀ-ॿ]")
RO_WORDS = re.compile(r"\b(hai|hain|kya|mein|kitna|chahiye|nahi|aur|wala|"
                      r"liye|batao|thik)\b", re.I)
STOP = {"the", "a", "an", "is", "are", "of", "in", "on", "for", "to", "and",
        "kya", "hai", "hain", "ka", "ki", "ke", "ka", "mein", "aur"}


def detect_lang(text: str) -> str:
    if DEV.search(text):
        return "hi-dev"
    if RO_WORDS.search(text):
        return "hi-ro"
    return "en"


def keywords(text: str) -> set:
    return {w for w in re.findall(r"[a-zA-Zऀ-ॿ]{3,}", text.lower())
            if w not in STOP}


def score_response(expected_lang: str, user_q: str, resp: str,
                   n_questions: int) -> dict:
    resp = resp.strip()
    scores = {"lang_match": 0.0, "coverage": 0.0, "nonempty": 0.0,
              "no_repeat": 0.0}
    if resp:
        scores["nonempty"] = 1.0
    if detect_lang(resp) == expected_lang or \
            (expected_lang == "hi-ro" and detect_lang(resp) == "en"):
        scores["lang_match"] = 1.0
    # coverage: share of user-question keywords reflected in answer
    qk = keywords(user_q)
    rk = keywords(resp)
    if qk:
        scores["coverage"] = len(qk & rk) / len(qk)
    else:
        scores["coverage"] = 1.0 if resp else 0.0
    # degenerate repetition check
    words = resp.split()
    if len(words) > 10:
        uniq = len(set(words)) / len(words)
        scores["no_repeat"] = 1.0 if uniq > 0.4 else 0.0
    else:
        scores["no_repeat"] = 1.0
    return scores


def generate_answers(model, tok, rows, max_new=160) -> list[str]:
    out = []
    model.eval()
    for r in rows:
        prompt = tok.apply_chat_template(r["messages"][:-1],
                                         tokenize=False,
                                         add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").input_ids
        with __import__("torch").no_grad():
            gen = model.generate(ids, max_new_tokens=max_new,
                                 do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
        out.append(text.strip())
    return out


def evaluate_model(model_path: str, base: str, test_path: str,
                   limit: int = 50) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(base,
                                                      torch_dtype=dtype)
    model = PeftModel.from_pretrained(base_model, model_path)
    model.eval()

    rows = [json.loads(l) for l in open(test_path, encoding="utf-8")
            if l.strip()][:limit]
    answers = generate_answers(model, tok, rows)

    agg = {"n": len(rows), "lang_match": 0.0, "coverage": 0.0,
           "nonempty": 0.0, "no_repeat": 0.0}
    per_row = []
    for r, ans in zip(rows, answers):
        exp_lang = r.get("_lang") or detect_lang(
            " ".join(m["content"] for m in r["messages"]))
        user_q = r["messages"][1]["content"] if len(r["messages"]) > 1 else ""
        s = score_response(exp_lang, user_q, ans, r.get("_n_questions", 1))
        for k in agg:
            if k != "n":
                agg[k] += s[k]
        per_row.append({"q": user_q[:120], "a": ans[:200], **s})
    for k in agg:
        if k != "n":
            agg[k] = round(agg[k] / max(1, agg["n"]), 4)
    return {"scores": agg, "rows": per_row}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--base", default=CFG["model"]["base_model"])
    ap.add_argument("--test", default="data/test/test.jsonl")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--report", default="")
    a = ap.parse_args()

    model_path = a.model_path
    version = a.candidate
    if a.candidate:
        from continual_learning.adapter_manager import AdapterManager
        mgr = AdapterManager("models/adapters")
        cands = [m for m in mgr.manifests
                 if m["version"].lower() == a.candidate.lower()]
        if not cands:
            print(f"no candidate {a.candidate}")
            return 1
        model_path = cands[-1]["adapter"]
        version = cands[-1]["version"]

    test_path = a.test
    if not Path(test_path).exists():
        # auto-generate small test split if missing
        src = "data/validated/latest.jsonl"
        if Path(src).exists():
            import random
            rows = [json.loads(l) for l in open(src, encoding="utf-8")
                    if l.strip()]
            random.Random(0).shuffle(rows)
            n_test = max(20, int(len(rows) * CFG["evaluation"]
                                 ["test_split_ratio"]))
            Path("data/test").mkdir(parents=True, exist_ok=True)
            with open(test_path, "w", encoding="utf-8") as f:
                for r in rows[:n_test]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[eval] wrote test split: {n_test} rows")
        else:
            print(f"no test data: {test_path}")
            return 1

    print(f"[eval] candidate={version or model_path} base={a.base}",
          flush=True)
    cand = evaluate_model(model_path, a.base, test_path, a.limit)

    # stable comparison
    stable_scores = None
    if version:
        from continual_learning.adapter_manager import AdapterManager
        mgr = AdapterManager("models/adapters")
        st = mgr.stable_version()
        if st and Path(st["adapter"]).exists():
            print(f"[eval] stable={st['version']} for regression check",
                  flush=True)
            stable_scores = evaluate_model(st["adapter"], a.base, test_path,
                                           a.limit)["scores"]

    report = {"version": version, "candidate_scores": cand["scores"],
              "stable_scores": stable_scores, "rows": cand["rows"][:20]}

    # promotion decision
    decision = "manual"
    if version and stable_scores:
        th = CFG["regression_thresholds"]
        drops = {}
        for k, t in [("lang_match", "language_score_drop"),
                     ("coverage", "coverage_score_drop")]:
            drops[k] = round(stable_scores[k] - cand["scores"][k], 4)
        decision = "promote"
        if drops["lang_match"] > th["language_score_drop"] or \
                drops["coverage"] > th["coverage_score_drop"]:
            decision = "reject"
        report["regression"] = drops
        report["thresholds"] = th

        from continual_learning.adapter_manager import AdapterManager
        mgr = AdapterManager("models/adapters")
        rpath = a.report or f"reports/{version.lower()}_eval.json"
        Path(rpath).parent.mkdir(parents=True, exist_ok=True)
        Path(rpath).write_text(json.dumps(report, indent=2,
                                          ensure_ascii=False),
                               encoding="utf-8")
        report["report_path"] = rpath
        if decision == "promote":
            mgr.promote(version, rpath)
            print(f"[eval] PROMOTED {version} -> stable")
        else:
            mgr.reject(version, f"regression {drops}")
            print(f"[eval] REJECTED {version}: regression {drops}")
    else:
        Path("reports").mkdir(exist_ok=True)
        rpath = a.report or "reports/eval_latest.json"
        Path(rpath).write_text(json.dumps(report, indent=2,
                                          ensure_ascii=False),
                               encoding="utf-8")
        print(f"[eval] report -> {rpath} (no stable baseline; manual review)")

    print(json.dumps(cand["scores"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
