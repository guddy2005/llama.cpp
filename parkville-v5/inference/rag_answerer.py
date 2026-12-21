"""RAG-first answering pipeline.

Flow per user message:
  1. ConversationState observes message (memory/entities/language).
  2. decompose() splits multi-question messages.
  3. Each sub-question -> HybridRetriever with Parkville filtering.
  4. Confidence gate: high/medium -> grounded LLM answer; low ->
     verified-info refusal (never hallucinate).
  5. LLM only formats retrieved facts in the user's language.

The LLM callable signature: llm(system_prompt, context, question,
history_messages) -> str
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from inference.decompose import decompose, CoverageTracker  # noqa: E402
from inference.conversation_manager import ConversationState  # noqa: E402

REFUSAL = {
    "en": "I don't have verified information about that yet.",
    "hi-dev": "इस बारे में मेरे पास अभी verified जानकारी नहीं है।",
    "hi-ro": "Iske baare mein mere paas abhi verified information nahi hai.",
}
PARTIAL_NOTE = {
    "en": "(Note: part of this is not confirmed in our verified sources.)",
    "hi-dev": "(नोट: इसका कुछ हिस्सा verified sources में confirm नहीं है।)",
    "hi-ro": "(Note: iska kuch hissa verified sources mein confirm nahi hai.)",
}

# internal markers that must never reach the customer
_SANITIZE_RES = [
    __import__("re").compile(r"\[Parkville fact:[^\]]*\]", __import__("re").I),
    __import__("re").compile(r"Parkville fact:", __import__("re").I),
    __import__("re").compile(r"^\s*\[[^\]\n]{0,120}\]\s*$", __import__("re").M),
    __import__("re").compile(r"^\s*\(Note:[^\n]*\)\s*$", __import__("re").M
                             | __import__("re").I),
]


def sanitize(text: str) -> str:
    """Strip internal retrieval/fact markers from customer-facing text."""
    if not text:
        return text
    for rx in _SANITIZE_RES:
        text = rx.sub("", text)
    # collapse leftover blank lines
    return __import__("re").sub(r"\n{3,}", "\n\n", text).strip()

BASE_SYSTEM = (
    "You are a helpful real-estate assistant for House of Hiranandani "
    "customers. Answer ONLY from the verified context provided. Never "
    "invent prices, dates, sizes, amenities, payment plans, loan terms "
    "or project names. If the context does not contain the answer, say "
    "you don't have verified information. Answer the question directly "
    "and concisely - never describe, restate or comment on what the "
    "customer asked. Match the customer's language and script exactly: "
    "English->English, Devanagari->Devanagari, Roman Hindi->Roman Hindi. "
    "Keep replies natural and conversational, like a human sales "
    "executive on a short chat - 1 to 3 sentences, no lists unless "
    "asked."
)

# small models sometimes narrate instead of answering
_META_RE = __import__("re").compile(
    r"customer is asking|the user (is |was )?ask|they are asking|"
    r"question is about|customer wants to know|customer is interested|"
    r"grahak|sawaal pooch", __import__("re").I)

# sensitive claims that need direct evidence in the retrieved context -
# small models invent these from general real-estate knowledge
_CLAIM_GROUPS = [
    # (output terms, context terms that must appear to allow the claim)
    ({"possession", "handover", "ready to move", "ready-to-move"},
     {"possession", "handover", "tnrera", "ready"}),
    ({"under construction", "construction", "completed", "built"},
     {"construction", "tnrera", "progress", "built"}),
    ({"gst", "stamp duty", "registration charge", "duty"},
     {"gst", "stamp", "duty", "registration", "tax"}),
    ({"payment plan", "installment", "down payment", "emi", "loan",
      "finance", "interest", "bank", "%"},
     {"loan", "emi", "finance", "bank", "payment", "installment",
      "down payment", "%"}),
    ({"offer", "discount", "deal", "scheme", "benefit", "free"},
     {"offer", "discount", "scheme", "benefit", "festive"}),
    ({"booking amount", "token amount", "booking fee", "advance"},
     {"booking", "token", "advance", "registration"}),
    ({"cancellation", "cancel", "refund", "cancellation policy"},
     {"cancel", "refund", "policy"}),
    ({"maintenance", "maintenance charge", "monthly maintenance"},
     {"maintenance"}),
    ({"furnish", "furnished", "fittings", "fitted", "modular"},
     {"furnish", "fitting", "modular"}),
    ({"sample flat", "sample apartment", "transport", "pickup",
      "drop", "shuttle", "cab"},
     {"sample", "transport", "pickup", "shuttle"}),
]


def _unsupported_claims(out: str, ctx: str) -> list:
    """Sensitive claims in the answer whose topic has no supporting
    term anywhere in the retrieved context."""
    o, c = (out or "").lower(), (ctx or "").lower()
    bad = []
    for out_terms, ctx_terms in _CLAIM_GROUPS:
        if any(t in o for t in out_terms) and \
                not any(t in c for t in ctx_terms):
            bad.append(sorted(out_terms)[0])
    return bad


def _norm_text(t: str) -> str:
    return __import__("re").sub(r"\W+", "", (t or "").lower())[:120]


def _lang_ok(out: str, lang: str) -> bool:
    """Answer language must match the detected question language."""
    if not out:
        return False
    has_dev = bool(__import__("re").search(r"[ऀ-ॿ]", out))
    if lang == "hi-dev":
        return has_dev
    if has_dev:
        return False
    if lang == "hi-ro":
        # roman-hindi answer should contain hindi function words or be
        # a short interjection; pure-english paragraphs fail
        return bool(__import__("re").search(
            r"\b(hai|hain|kya|ka|ki|ke|mein|se|par|batao|chahiye|nahi|"
            r"wala|liye|aur|milega|raha|tha|thi|accha|theek)\b",
            out.lower())) or len(out.split()) <= 6
    return True  # en

_NUM_RE = __import__("re").compile(r"\d[\d,]*(?:\.\d+)?%?")


def _ungrounded_numbers(out: str, ctx: str) -> list:
    """Significant numbers in the answer missing from the retrieved
    context - hallucination signal for small models. Single digits
    (2 BHK, 3 BHK) are exempt; >=10, percentages and large figures
    must be grounded."""
    ctx_nums = {_NUM_RE.sub("", n) or n for n in _NUM_RE.findall(ctx or "")}
    norm = lambda s: s.replace(",", "").rstrip("%").rstrip("0").rstrip(".")
    ctx_norm = {norm(n) for n in ctx_nums}
    bad = []
    for raw in _NUM_RE.findall(out or ""):
        is_pct = raw.endswith("%")
        n = norm(raw)
        if not n:
            continue
        try:
            small = float(n) < 10 and not is_pct
        except ValueError:
            small = False
        if small or n in ctx_norm or norm(n) in ctx_norm:
            continue
        bad.append(raw)
    return bad


class RagAnswerer:
    def __init__(self, retriever, llm=None, kb_lookup=None,
                 max_history: int = 8, log=None, llm_stream=None):
        self.retriever = retriever
        self.llm = llm
        self.llm_stream = llm_stream
        self.kb_lookup = kb_lookup
        self.state = ConversationState(max_history=max_history)
        self.log = log or (lambda *a: None)

    def _lang(self, text):
        return self.state.language or ConversationState.detect_lang(text) \
            or "en"

    ANAPHORA_RE = __import__("re").compile(
        r"\b(uska|iska|uski|iski|its|that one|the same|wahi|"
        r"उसका|इसका|उसकी|इसकी|वही)\b", __import__("re").I)

    # short continuation messages that only make sense with context:
    # "is there more?", "aur batao", "what else", "aage bataiye"
    FOLLOWUP_RE = __import__("re").compile(
        r"^\s*(is (there|their)\s+)?(more|else|anything else|what else|"
        r"go on|tell me more|more details|aur|aur kya|kya aur|aur batao|"
        r"aage|aage batao|bataiye aur|baaki|baki|sab batao|pura batao|"
        r"iska aur|uska aur|uski aur|iski aur|detailed|in detail|"
        r"और|आगे|बाकी|सब)\b", __import__("re").I)

    def _is_followup(self, qtext):
        return bool(self.FOLLOWUP_RE.match(qtext)) and \
            len(qtext.split()) <= 8

    def _augmented(self, qtext):
        """Append tracked entities for anaphoric follow-ups so retrieval
        resolves 'iska price' -> 'Parkville 2 BHK price'. Follow-up
        continuations ('is there more?') inherit the last user topic."""
        extra = ""
        if self._is_followup(qtext) and getattr(self, "_prev_user", None):
            extra = " " + self._prev_user
        if self.ANAPHORA_RE.search(qtext):
            ents = [v for v in self.state.entities.values() if v]
            if ents:
                extra += " " + " ".join(ents)
        return qtext + extra if extra else qtext

    def _retrieve(self, qtext, parkville=None):
        """Return (context, confidence)."""
        q = self._augmented(qtext)
        t0 = __import__("time").time()
        try:
            ctx, conf = self.retriever.context_block(
                q, k=2, parkville=parkville, max_chars=1100)
        except Exception:
            return "", "low"
        ms = (__import__("time").time() - t0) * 1000
        self.log(f"[retrieval] {ms:.0f}ms conf={conf} "
                 f"chars={len(ctx or '')}")
        return ctx, conf

    def answer_sub(self, qtext, lang, history):
        """-> (answer_text, status, confidence)."""
        # 1. curated KB lookup (exact facts) if wired; follow-ups skip it
        # so 'is there more?' reaches RAG for richer detail instead of
        # repeating the same canned line
        if self.kb_lookup and not self._is_followup(qtext):
            try:
                res = self.kb_lookup(qtext)
                if res and res.get("answer"):
                    return res["answer"], "answered", "high"
            except Exception:
                pass
        # 2. hybrid retrieval
        ctx, conf = self._retrieve(qtext)
        if conf == "low" or not ctx:
            # retry once without project filter for general/company qs
            ctx2, conf2 = self._retrieve(qtext, parkville=False)
            if conf2 in ("high", "medium") and ctx2:
                ctx, conf = ctx2, conf2
        if conf == "low" or not ctx:
            return REFUSAL.get(lang, REFUSAL["en"]), "unknown", "low"

        # 3. LLM formats grounded answer; medium confidence -> partial
        if self.llm:
            try:
                sys_prompt = BASE_SYSTEM
                note = ""
                if conf == "medium":
                    note = ("Some parts of the question may not be covered "
                            "by the context - answer only what is "
                            "supported and say what is not confirmed.")
                out = self.llm(sys_prompt, ctx, qtext, note, history)
                if out:
                    # reject meta-commentary, ungrounded numbers,
                    # unsupported sensitive claims and wrong language
                    if _META_RE.search(out):
                        self.log(f"[guard] meta-commentary rejected: "
                                 f"{out[:60]}")
                    elif _ungrounded_numbers(out, ctx):
                        self.log(f"[guard] ungrounded numbers "
                                 f"{_ungrounded_numbers(out, ctx)} in: "
                                 f"{out[:60]}")
                    elif _unsupported_claims(out, ctx):
                        self.log(f"[guard] unsupported claims "
                                 f"{_unsupported_claims(out, ctx)} in: "
                                 f"{out[:60]}")
                    elif not _lang_ok(out, lang):
                        self.log(f"[guard] language mismatch "
                                 f"(want {lang}): {out[:60]}")
                    else:
                        status = ("answered" if conf == "high"
                                  else "partial")
                        return out, status, conf
            except Exception:
                pass
        # no usable LLM output: never leak raw retrieval context
        return REFUSAL.get(lang, REFUSAL["en"]), "unknown", "low"

    def _sub_route(self, qtext, history=None):
        """-> ('kb', text) | ('llm', (gen, ctx, conf)) | ('refusal', text)"""
        if self.kb_lookup and not self._is_followup(qtext):
            try:
                res = self.kb_lookup(qtext)
                if res and res.get("answer"):
                    return "kb", res["answer"]
            except Exception:
                pass
        ctx, conf = self._retrieve(qtext)
        if conf == "low" or not ctx:
            ctx2, conf2 = self._retrieve(qtext, parkville=False)
            if conf2 in ("high", "medium") and ctx2:
                ctx, conf = ctx2, conf2
        if conf == "low" or not ctx:
            return "refusal", None
        if self.llm_stream:
            note = ("Some parts of the question may not be covered by "
                    "the context - answer only what is supported and "
                    "say what is not confirmed." if conf == "medium"
                    else "")
            gen = self.llm_stream(BASE_SYSTEM, ctx, qtext, note,
                                  history or [])
            return "llm", (gen, ctx, conf)
        return "llm-nostream", (ctx, conf)

    def respond_stream(self, user_text: str):
        """Yield event dicts for SSE. Streams LLM tokens live for
        single-sub queries; everything else falls back to respond()."""
        subs = decompose(user_text)
        if len(subs) == 1 and self.llm_stream:
            self.state.observe_user(user_text)
            self._prev_user = getattr(self, "_last_user", None)
            self._last_user = user_text
            lang = self._lang(user_text)
            history = self.state.messages_for_model("")[-8:]
            kind, res = self._sub_route(subs[0]["text"], history)
            if kind in ("kb", "refusal"):
                out = res if kind == "kb" else REFUSAL.get(
                    lang, REFUSAL["en"])
                tier = "kb" if kind == "kb" else "refusal"
                self.state.observe_assistant(out)
                yield {"event": "token", "text": out}
                yield {"event": "done", "response": out,
                       "language": lang, "tier": tier}
                return
            if kind == "llm":
                gen, ctx, conf = res
                # NOTE: history is baked into the prompt by the adapter
                parts = []
                for tok in gen:
                    parts.append(tok)
                    yield {"event": "token", "text": tok}
                out = "".join(parts).strip()
                bad = (_META_RE.search(out)
                       or _ungrounded_numbers(out, ctx)
                       or _unsupported_claims(out, ctx)
                       or not _lang_ok(out, lang))
                if bad or not out:
                    self.log(f"[guard] streamed answer rejected: "
                             f"{out[:60]}")
                    out = REFUSAL.get(lang, REFUSAL["en"])
                    yield {"event": "replace", "text": out}
                out = sanitize(out)
                self.state.observe_assistant(out)
                yield {"event": "done", "response": out,
                       "language": lang, "tier": "rag"}
                return
        # multi-sub or no streaming llm: normal path, emit as one chunk
        r = self.respond(user_text)
        yield {"event": "token", "text": r["response"]}
        yield {"event": "done", "response": r["response"],
               "language": r.get("language"),
               "tier": "/".join(r.get("tiers") or ["llm"])}

    def respond(self, user_text: str) -> dict:
        self.state.observe_user(user_text)
        self._prev_user = getattr(self, "_last_user", None)
        self._last_user = user_text
        lang = self._lang(user_text)
        subs = decompose(user_text)
        tracker = CoverageTracker()
        tracker.add_questions(user_text)

        history = self.state.messages_for_model("")[-self.state.history
                                                       .maxlen or -8:]
        answers = []
        tiers = []
        for i, q in enumerate(subs):
            # cheap pre-check to label the serving tier accurately
            tier = "llm"
            if self.kb_lookup and not self._is_followup(q["text"]):
                try:
                    if self.kb_lookup(q["text"]):
                        tier = "kb"
                except Exception:
                    pass
            text, status, conf = self.answer_sub(q["text"], lang, history)
            if status == "unknown":
                tier = "refusal"
            elif tier != "kb" and conf in ("high", "medium"):
                tier = "rag" if self.llm else "rag-nollm"
            tiers.append(tier)
            tracker.mark(i, status if status != "partial" else "answered")
            answers.append((q, text, status, conf))

        # one natural conversational response: dedupe identical sub-
        # answers, strip model-added numbering, join as flowing text
        seen = set()
        uniq = []
        for _, t, _, _ in answers:
            key = _norm_text(t)
            if key and key not in seen:
                seen.add(key)
                uniq.append(__import__("re").sub(
                    r"^\s*\d+\s*[.)]\s*", "", t, count=1).strip())
        body = " ".join(u for u in uniq if u) or REFUSAL.get(
            lang, REFUSAL["en"])
        body = sanitize(body)

        self.state.observe_assistant(body)
        return {
            "response": body,
            "language": lang,
            "subquestions": [
                {"text": q["text"], "intent": q["intent"],
                 "status": s, "confidence": c, "tier": t}
                for (q, _, s, c), t in zip(answers, tiers)],
            "tiers": tiers,
            "coverage": tracker.coverage(),
            "entities": dict(self.state.entities),
        }


# ---- LLM adapter for llama-cli / llama-server -------------------------
def make_cli_llm(model_path: str, n_predict: int = 160,
                 ctx: int = 2048, extra_args: list | None = None):
    """Returns llm(system, ctx, question, note, history)->str using
    llama-cli one-shot. History is flattened into the prompt."""
    import subprocess

    def llm(system, context, question, note, history):
        hist_txt = ""
        for m in (history or [])[-6:]:
            role = "Customer" if m["role"] == "user" else "Assistant"
            hist_txt += f"{role}: {m['content']}\n"
        prompt = (
            f"{system}\n\n{note}\n\nVERIFIED CONTEXT:\n{context}\n\n"
            f"CONVERSATION SO FAR:\n{hist_txt}\n"
            f"Customer: {question}\nAssistant:")
        args = ["llama-cli", "-m", model_path, "-c", str(ctx),
                "-n", str(n_predict), "--no-display-prompt"]
        if extra_args:
            args += extra_args
        out = subprocess.run(args, input=prompt, capture_output=True,
                             text=True, timeout=600)
        return out.stdout.strip()
    return llm


def make_http_llm(url: str, model_id: str = "local",
                  max_tokens: int = 80, temperature: float = 0.3,
                  timeout: int = 300, log=None):
    """llm(system, ctx, question, note, history)->str via llama-server
    /v1/chat/completions. Model stays loaded - no per-call startup.
    Logs prompt/completion tokens, tok/s and latency when `log` is a
    callable (e.g. print or logging.info)."""
    import json
    import time
    import urllib.request

    log = log or (lambda *a: None)

    def llm(system, context, question, note, history):
        messages = [{"role": "system", "content": system}]
        hist_txt = ""
        for m in (history or [])[-6:]:
            role = "Customer" if m["role"] == "user" else "Assistant"
            hist_txt += f"{role}: {m['content']}\n"
        user = (f"{note}\n\nVERIFIED CONTEXT:\n{context}\n\n"
                f"CONVERSATION SO FAR:\n{hist_txt}\n"
                f"Customer: {question}\nAssistant:")
        messages.append({"role": "user", "content": user})
        body = json.dumps({
            "model": model_id, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature,
            "stream": False}).encode()
        req = urllib.request.Request(
            url.rstrip("/") + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
        ms = (time.time() - t0) * 1000
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        ptok = usage.get("prompt_tokens")
        ctok = usage.get("completion_tokens")
        prompt_tps = timings.get("prompt_per_second")
        gen_tps = timings.get("predicted_per_second")
        prompt_ms = timings.get("prompt_ms")
        gen_ms = timings.get("predicted_ms")
        log(f"[llm] {ms:.0f}ms prompt_tok={ptok} "
            f"prompt_eval={prompt_ms and round(prompt_ms)}ms"
            f"({prompt_tps and round(prompt_tps)}t/s) "
            f"gen={gen_ms and round(gen_ms)}ms"
            f"({gen_tps and round(gen_tps, 1)}t/s) "
            f"gen_tok={ctok}")
        return data["choices"][0]["message"]["content"].strip()
    return llm


def make_http_llm_stream(url: str, model_id: str = "local",
                         max_tokens: int = 80, temperature: float = 0.3,
                         timeout: int = 300):
    """Streaming variant: yields content deltas from llama-server SSE.
    Same prompt construction as make_http_llm."""
    import json
    import urllib.request

    def llm_stream(system, context, question, note, history):
        messages = [{"role": "system", "content": system}]
        hist_txt = ""
        for m in (history or [])[-6:]:
            role = "Customer" if m["role"] == "user" else "Assistant"
            hist_txt += f"{role}: {m['content']}\n"
        user = (f"{note}\n\nVERIFIED CONTEXT:\n{context}\n\n"
                f"CONVERSATION SO FAR:\n{hist_txt}\n"
                f"Customer: {question}\nAssistant:")
        messages.append({"role": "user", "content": user})
        body = json.dumps({
            "model": model_id, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature,
            "stream": True}).encode()
        req = urllib.request.Request(
            url.rstrip("/") + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except Exception:
                    continue
                for ch in chunk.get("choices", []):
                    d = (ch.get("delta") or {}).get("content")
                    if d:
                        yield d
    return llm_stream
