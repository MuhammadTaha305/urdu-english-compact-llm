"""Inference engine shared by the demo and the factual benchmark.

Wraps the chat model with: our ChatML template, stop at ``<|im_end|>``,
greedy decoding (repetition penalty 1.1) and optional Urdu
Wikipedia retrieval (``urdu_llm.rag``) for factual Urdu questions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import Thread

from ..chat import DEFAULT_SYSTEM_PROMPT, apply_template_to_tokenizer

STOP = ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]


@dataclass
class Answer:
    text: str
    sources: list = field(default_factory=list)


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
        kw = dict(**enc, max_new_tokens=max_new_tokens, eos_token_id=self.stop_ids,
                  pad_token_id=self.tok.convert_tokens_to_ids("<|endoftext|>"),
                  repetition_penalty=1.1)  # no n-gram ban: RAG must copy names/numbers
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

    def answer(self, prompt: str, rag: bool = True, max_new_tokens: int = 256, system: str | None = None) -> Answer:
        import torch

        msgs = [{"role": "system", "content": system or DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        msgs, sources = self.prepare(msgs, rag)
        kw, n = self._gen_kwargs(msgs, max_new_tokens, 0.0)
        with torch.no_grad():
            out = self.model.generate(**kw)
        return Answer(self.tok.decode(out[0, n:], skip_special_tokens=True).strip(), sources)
