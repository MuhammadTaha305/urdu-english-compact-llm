"""Inference engine shared by the demo and the factual benchmark.

Wraps the chat model with: our ChatML template, stop at ``<|im_end|>``,
greedy decoding without repetition penalty (it penalised the prompt's words and
made summaries/translations short or invented; loops are cut by a repeated-sentence stop) and optional Urdu
Wikipedia retrieval (``urdu_llm.rag``) for factual Urdu questions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import Thread

from ..chat import DEFAULT_SYSTEM_PROMPT, apply_template_to_tokenizer

STOP = ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]


_SENT_END = ("۔", "؟", "!", "?", ".", "\n")


def split_sentences(text: str) -> list[str]:
    import re

    return [s.strip() for s in re.split(r"(?<=[۔؟!?.])\s+|\n+", text) if len(s.strip()) > 12]


def drop_repeats(text: str) -> str:
    """Cut the text at the first sentence that repeats an earlier one (greedy decoding loops)."""
    seen, out = set(), []
    for s in split_sentences(text):
        if s in seen:
            break
        seen.add(s)
        out.append(s)
    return text if len(out) == len(split_sentences(text)) else " ".join(out)


class RepeatedSentenceStop:
    """Stopping criterion: end generation once the model repeats one of its own sentences."""

    def __init__(self, tok, prompt_len: int):
        self.tok, self.n = tok, prompt_len

    def __call__(self, input_ids, scores, **kw):
        import torch

        text = self.tok.decode(input_ids[0, self.n:], skip_special_tokens=True)
        sents = split_sentences(text) if text.rstrip().endswith(_SENT_END) else []
        stop = len(sents) >= 2 and sents[-1] in sents[:-1]
        return torch.full((input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device)


# ----------------------------------------------------------------------------- summarisation
UR_NUM = ["ایک", "دو", "تین", "چار", "پانچ", "چھ", "سات", "آٹھ", "نو", "دس"]
EN_NUM = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
_COUNT = {w: i + 1 for i, w in enumerate(UR_NUM)} | {w: i + 1 for i, w in enumerate(EN_NUM)}
_UNIT = r"(جملوں|جملے|جملہ|سطروں|سطور|سطر|لائنوں|لائنز|لائن|نکات|نکتوں|sentences?|lines?|points?)"


def summary_prompt(text: str, n: int) -> str:
    """Summarisation instruction in the text's language, asking for exactly n sentences."""
    from ..lang import EN, detect_language

    n = max(1, min(n, 10))
    if detect_language(text) == EN:
        return f"Summarize the following text in {EN_NUM[n - 1]} sentence{'s' if n > 1 else ''}:\n\n{text}"
    unit = "جملے" if n == 1 else "جملوں"
    return f"درج ذیل متن کا {UR_NUM[n - 1]} {unit} میں خلاصہ لکھیں:\n\n{text}"


def summary_request(prompt: str):
    """(source text, wanted sentences) if the prompt asks for a summary of a pasted text, else None.

    The length is read from the instruction: "ایک جملے میں", "5 سطروں میں", "in three sentences",
    "10 lines" ... ; without one, about a third of the text's sentences (at least 1, at most 5).
    """
    import re

    if not re.search(r"خلاصہ|summar", prompt, re.I):
        return None
    parts = re.split(r"\n\s*\n", prompt.strip(), maxsplit=1)
    if len(parts) < 2:
        m = re.match(r"(.{0,120}?(?:خلاصہ|summar\w*)[^:：]*[:：])\s*(.+)", prompt.strip(), re.S | re.I)
        if not m:
            return None
        parts = [m.group(1), m.group(2)]
    instr, source = parts
    if len(source.split()) < len(instr.split()):    # "{text}\n\nخلاصہ ..." layout
        instr, source = source, instr
    source = source.strip()
    n_src = len(split_sentences(source)) or 1
    m = re.search(r"(\d+|" + "|".join(UR_NUM + EN_NUM) + r")\s*" + _UNIT, instr, re.I)
    if m:
        tok = m.group(1).lower()
        n = int(tok) if tok.isdigit() else _COUNT[tok]
    else:
        n = max(1, min(5, round(n_src / 3)))
    return source, max(1, min(n, n_src))


def _content(text: str) -> list[str]:
    import re

    from ..rag import UR_STOPWORDS

    en_stop = {"the", "and", "for", "are", "was", "were", "with", "that", "this", "from", "have", "has", "its",
               "their", "they", "which", "also", "into", "been", "more", "than", "but", "not", "can", "will"}
    return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in UR_STOPWORDS and w not in en_stop]


def coverage(summary: str, source: str) -> float:
    words, src = set(_content(summary)), set(_content(source))
    return len(words & src) / max(1, len(words))


def _overlap(a: set, b: set) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def is_copy(summary: str, source: str, thr: float = 0.8) -> bool:
    """True if (almost) every sentence of the summary is a sentence of the source, copied."""
    src = [set(_content(s)) for s in split_sentences(source)]
    sents = [set(_content(s)) for s in split_sentences(summary)]
    return bool(sents) and all(max((_overlap(s, t) for t in src), default=0) >= thr for s in sents)


def lead_only(summary: str, source: str, n: int) -> bool:
    """True if every summary sentence comes from the first n sentences of a longer text.

    That is the model's habit (its UrSum training "summaries" were article openings): it
    paraphrases the opening and ignores the rest of the text.
    """
    src = [set(_content(s)) for s in split_sentences(source)]
    if len(src) <= n + 1:
        return False
    pos = [max(range(len(src)), key=lambda i: _overlap(set(_content(s)), src[i])) for s in split_sentences(summary)]
    return bool(pos) and max(pos) < n


def extractive_summary(source: str, n: int) -> str:
    """n key sentences covering the whole text, in their original order.

    Score = centrality (how many of the text's frequent words a sentence contains) + a bonus for
    the opening sentence (topic) and the closing one (conclusion); sentences are picked greedily
    with a redundancy penalty (MMR), so two sentences saying the same thing are not both chosen.
    """
    from collections import Counter

    sents = split_sentences(source) or [source]
    if n >= len(sents):
        return " ".join(sents)
    words = [set(_content(s)) for s in sents]
    freq = Counter(w for ws in words for w in ws)
    base = [sum(freq[w] for w in ws) / max(1, len(ws)) ** 0.5 for ws in words]
    top = max(base) or 1
    base = [b / top for b in base]
    base[0] += 0.35
    base[-1] += 0.25 if len(sents) > 2 else 0
    chosen: list[int] = []
    while len(chosen) < n:
        best = max((i for i in range(len(sents)) if i not in chosen),
                   key=lambda i: base[i] - 0.7 * max((_overlap(words[i], words[j]) for j in chosen), default=0))
        chosen.append(best)
    return " ".join(sents[i] for i in sorted(chosen))


def guard_summary(prompt: str, answer: str, min_coverage: float = 0.6) -> tuple[str, str | None]:
    """Make a summary the requested length, faithful, and covering the whole text.

    * model summary longer than requested -> cut to n sentences;
    * not supported by the text (invented facts), copied sentences, only the opening of the
      text, or the wrong number of sentences -> replaced by ``extractive_summary`` over the whole text;
    * otherwise the model's own (abstractive) summary is kept.
    Returns (text, note) with note "extractive" when replaced.
    """
    req = summary_request(prompt)
    if not req:
        return answer, None
    source, n = req
    sents = split_sentences(answer)
    if len(sents) > n:
        answer = " ".join(sents[:n])
    sents = split_sentences(answer)
    if (not sents or len(sents) != min(n, len(split_sentences(source))) or coverage(answer, source) < min_coverage
            or is_copy(answer, source) or lead_only(answer, source, n)):
        return extractive_summary(source, n), "extractive"
    return answer, None


@dataclass
class Answer:
    text: str
    sources: list = field(default_factory=list)
    note: str | None = None      # "extractive" when the summary guard replaced the model's text


class Engine:
    def __init__(self, model_id: str, device: str | None = None, use_rag: bool = True, index_dir=None,
                 expand_query: bool = False):
        # expand_query (search with the model's own first guess) raised retriever recall 80 -> 86 %
        # but lowered answer accuracy: a wrong guess ("لاہور" for the capital) pulls in a
        # passage that the model then repeats. Off by default.
        self.expand_query = expand_query
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(max(1, (__import__("os").cpu_count() or 2)))
        self.tok = AutoTokenizer.from_pretrained(model_id)
        apply_template_to_tokenizer(self.tok)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        self.stop_ids = [self.tok.convert_tokens_to_ids(t) for t in STOP]
        self.model_id = model_id
        self.retriever = None
        if use_rag:
            try:
                from ..rag import DEFAULT_INDEX, Retriever

                self.retriever = Retriever(index_dir or DEFAULT_INDEX)
            except FileNotFoundError:
                print("RAG index not found - run `python -m urdu_llm.rag build`; continuing without retrieval")

    # ------------------------------------------------------------------ prompting
    def prepare(self, messages: list[dict], rag: bool = True):
        """Return (messages for the model, sources). Retrieval rewrites only the last user turn."""
        sources = []
        if rag and self.retriever is not None and messages and messages[-1]["role"] == "user":
            from ..rag import build_rag_prompt, retrieve_for

            from ..rag import should_retrieve

            q = messages[-1]["content"]
            hint = None
            if self.expand_query and should_retrieve(q):   # the model's own guess expands the query
                kw, n = self._gen_kwargs([{"role": "user", "content": q}], 48, 0.0)
                import torch

                with torch.no_grad():
                    hint = self.tok.decode(self.model.generate(**kw)[0, n:], skip_special_tokens=True)
            sources = retrieve_for(self.retriever, q, hint=hint)
            if sources:
                messages = messages[:-1] + [{"role": "user", "content": build_rag_prompt(q, sources)}]
        return messages, sources

    def _gen_kwargs(self, messages, max_new_tokens, temperature):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        # No repetition penalty: HF applies it to the PROMPT tokens too, so it pushed summaries,
        # translations and RAG answers away from the source words (short or invented answers).
        # Loops are cut by RepeatedSentenceStop instead, which only looks at the model's own output.
        from transformers import StoppingCriteriaList

        kw = dict(**enc, max_new_tokens=max_new_tokens, eos_token_id=self.stop_ids,
                  pad_token_id=self.tok.convert_tokens_to_ids("<|endoftext|>"), repetition_penalty=1.0,
                  stopping_criteria=StoppingCriteriaList([RepeatedSentenceStop(self.tok, enc["input_ids"].shape[1])]))
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=0.9, top_k=50)
        else:
            kw.update(do_sample=False)
        return kw, enc["input_ids"].shape[1]

    # ------------------------------------------------------------------ generation
    def stream(self, messages: list[dict], max_new_tokens: int = 384, temperature: float = 0.0, rag: bool = True):
        """Yields (partial_text, sources)."""
        from transformers import TextIteratorStreamer

        messages, sources = self.prepare(messages, rag)
        kw, _ = self._gen_kwargs(messages, max_new_tokens, temperature)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        Thread(target=self.model.generate, kwargs=dict(kw, streamer=streamer), daemon=True).start()
        out = ""
        for piece in streamer:
            out += piece
            yield out, sources
        final, note = guard_summary(messages[-1]["content"], drop_repeats(out))
        if note == "extractive":
            final += "\n\n_(📌 key sentences selected from the whole text)_"
        if final != out:
            yield final, sources

    def answer(self, prompt: str, rag: bool = True, max_new_tokens: int = 256, system: str | None = None) -> Answer:
        import torch

        msgs = [{"role": "system", "content": system or DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        msgs, sources = self.prepare(msgs, rag)
        kw, n = self._gen_kwargs(msgs, max_new_tokens, 0.0)
        with torch.no_grad():
            out = self.model.generate(**kw)
        text, note = guard_summary(prompt, drop_repeats(self.tok.decode(out[0, n:], skip_special_tokens=True).strip()))
        return Answer(text, sources, note)
