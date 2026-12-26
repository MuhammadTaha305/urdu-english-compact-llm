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


# ----------------------------------------------------------------------------- summarisation guard
_COUNT = {"ایک": 1, "دو": 2, "تین": 3, "چار": 4, "one": 1, "two": 2, "three": 3, "four": 4}


def summary_request(prompt: str):
    """(source text, wanted sentences) if the prompt asks for a summary of a pasted text, else None."""
    import re

    if not re.search(r"خلاصہ|summar", prompt, re.I):
        return None
    parts = re.split(r"\n\s*\n", prompt.strip(), maxsplit=1)
    if len(parts) < 2:
        return None
    instr, source = parts
    if len(source.split()) < len(instr.split()):    # "{text}\n\nخلاصہ ..." layout
        instr, source = source, instr
    m = re.search(r"(ایک|دو|تین|چار|one|two|three|four|\d)\s*(جملوں|جملے|sentence)", instr, re.I)
    n = (int(m.group(1)) if m.group(1).isdigit() else _COUNT[m.group(1).lower()]) if m else 2
    return source.strip(), max(1, min(n, 5))


def _content(text: str) -> list[str]:
    import re

    from ..rag import UR_STOPWORDS

    return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in UR_STOPWORDS]


def coverage(summary: str, source: str) -> float:
    words, src = set(_content(summary)), set(_content(source))
    return len(words & src) / max(1, len(words))


def extractive_summary(source: str, n: int) -> str:
    """The n most central sentences (sum of word frequencies / sqrt(length)), in original order."""
    from collections import Counter

    sents = split_sentences(source) or [source]
    freq = Counter(_content(source))
    scored = [(sum(freq[w] for w in _content(s)) / max(1, len(_content(s))) ** 0.5, i) for i, s in enumerate(sents)]
    keep = sorted(i for _, i in sorted(scored, reverse=True)[:n])
    return " ".join(sents[i] for i in keep)


def guard_summary(prompt: str, answer: str, min_coverage: float = 0.6) -> tuple[str, str | None]:
    """Trim a model summary to the requested length; replace it by an extractive one if it is unfaithful.

    Returns (text, note). The 0.5 B model either copies the whole text or, on news, invents
    events; both are caught here: copying -> cut to n sentences, inventing -> extractive.
    """
    req = summary_request(prompt)
    if not req:
        return answer, None
    source, n = req
    sents = split_sentences(answer)
    if len(sents) > n:
        answer = " ".join(sents[:n])
    if coverage(answer, source) < min_coverage:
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
            final += "\n\n_(extractive summary: the model's own summary was not supported by the text)_"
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
