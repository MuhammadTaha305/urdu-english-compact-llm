"""Retrieval-augmented generation (RAG) over Urdu Wikipedia.

A 0.5 B model cannot store many facts: most of its Urdu factual errors are
*knowledge* errors (fluent Urdu around a wrong name or date). Putting the right
Wikipedia passage into the prompt turns recall into reading comprehension, which
SFT (summarisation / QA) already taught it.

    python -m urdu_llm.rag build                  # index data/raw/wikipedia_ur (or the Hub dump)
    python -m urdu_llm.rag search "پاکستان کا قومی شاعر کون ہے؟"

Index: articles are cut into ~100-word passages (first ``max_passages`` per
article, stubs dropped). Terms are content words **and adjacent-word bigrams**
(so names such as "دریائے سندھ" match as phrases), hashed into a fixed column
space (no vocabulary file), ranked with BM25 - own implementation on a scipy
sparse matrix, no extra dependency. An article whose **title appears in the
question** gets a bonus (entity linking by exact phrase).

Retrieval is *gated* (``retrieve_for``): context is only added to Urdu questions
whose best passage clearly matches, so arithmetic, open-ended requests and texts
pasted for summarising/translating are left alone.
"""
from __future__ import annotations

import argparse
import json
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

from .config import REPO_ROOT
from .data.normalize import normalize
from .lang import UR, detect_language

DEFAULT_PARQUET = REPO_ROOT / "data" / "raw" / "wikipedia_ur" / "20231101.ur" / "train-00000-of-00001.parquet"
DEFAULT_INDEX = REPO_ROOT / "outputs" / "rag_index"
HUB_DUMP = ("wikimedia/wikipedia", "20231101.ur")
N_BUCKETS = 1 << 23      # hashed term space (8.4 M columns)

# Function words carry no topic: they are dropped as unigrams (bigrams of two of them too).
UR_STOPWORDS = set("""
کا کی کے کو سے میں پر نے ہے ہیں تھا تھی تھے ہو ہوں ہوا ہوئی ہوئے ہوتا ہوتی ہوتے اور یا بھی تو کہ جو جس جن اس ان یہ وہ
ایک کیا کیوں کیسے کب کہاں کون کونسا کونسی سا سی کتنا کتنی کتنے کس کن گیا گئی گئے
لیے لئے ساتھ بارے متعلق والا والی والے گا گی گے رہا رہی رہے سکتا سکتی سکتے کر کرتا کرتی کرتے کریں کرو کرنا
بتائیں بتاؤ بتایئے بیان مختصر مختصراً تفصیل سمجھائیں لکھیں جواب سوال نام بھی دیں بتا
""".split())

# letters + Urdu diacritics (Mn); Arabic-block punctuation such as ؟ ۔ ، is NOT part of a word
_WORD = re.compile(r"[\w\u064B-\u065F\u0670\u06D6-\u06ED]+", re.UNICODE)
# Titles never worth linking (lists, meta pages, very generic words)
_BAD_TITLE = re.compile(r"^(فہرست|وثق|ویکیپیڈیا|سانچہ|زمرہ)")


# Arabic-article compounds written both joined and split ("دار الحکومت" / "دارالحکومت",
# "بحر الکاہل", "بین الاقوامی", "عبد الرحمن"): always join them.
_JOIN = re.compile(r"(?<![\w\u0600-\u06FF])(دار|بحر|بین|فی|عبد|بیت|دار) (ال)")


def words(text: str) -> list[str]:
    text = _JOIN.sub(r"\1\2", normalize(text).lower())
    return _WORD.findall(text)


def tokenize(text: str) -> list[str]:
    """Content words + bigrams of consecutive *content* words.

    Postpositions are skipped before pairing, so "پاکستان کا قومی شاعر" and
    "پاکستان کے قومی شاعر" share the phrase terms پاکستان_قومی and قومی_شاعر.
    """
    uni = [w for w in words(text) if w not in UR_STOPWORDS and len(w) > 1]
    bi = [f"{a}_{b}" for a, b in zip(uni, uni[1:])]
    return uni + bi


def term_id(term: str) -> int:
    return zlib.crc32(term.encode("utf-8")) % N_BUCKETS


def title_key(title: str) -> str:
    """'کے ٹو (پہاڑ)' -> 'کے ٹو'  (normalised words, disambiguation removed)."""
    return " ".join(words(re.sub(r"\s*\(.*?\)\s*", " ", title)))


def _passages(title: str, text: str, words_per: int, max_passages: int, min_chars: int) -> list[str]:
    if len(text) < min_chars or _BAD_TITLE.match(title):
        return []
    out, cur = [], []
    for para in text.split("\n"):
        para = para.strip()
        if not para or para == title:
            continue
        cur += para.split()
        while len(cur) >= words_per:
            out.append(" ".join(cur[:words_per]))
            cur = cur[words_per:]
            if len(out) >= max_passages:
                return out
    if len(cur) >= 15 or (cur and not out):
        out.append(" ".join(cur))
    return out[:max_passages]


def build_index(parquet: Path | None = None, out_dir: Path = DEFAULT_INDEX, words_per: int = 100,
                max_passages: int = 6, min_chars: int = 250) -> Path:
    import numpy as np
    import scipy.sparse as sp

    if parquet and Path(parquet).exists():
        import pyarrow.parquet as pq

        table = pq.read_table(parquet, columns=["title", "text"])
        titles, texts = table["title"].to_pylist(), table["text"].to_pylist()
    else:  # e.g. a Hugging Face Space: download the same official dump
        from datasets import load_dataset

        ds = load_dataset(*HUB_DUMP, split="train")
        titles, texts = ds["title"], ds["text"]

    rows, cols, vals, lengths, meta = [], [], [], [], []
    for title, text in zip(titles, texts):
        for p_i, passage in enumerate(_passages(title, text or "", words_per, max_passages, min_chars)):
            counts: dict[int, int] = {}
            toks = tokenize(title) + tokenize(passage)
            for t in toks:
                tid = term_id(t)
                counts[tid] = counts.get(tid, 0) + 1
            d = len(meta)
            rows += [d] * len(counts)
            cols += list(counts)
            vals += list(counts.values())
            lengths.append(len(toks))
            meta.append({"title": title, "text": passage, "part": p_i, "alen": len(text)})

    tf = sp.csr_matrix((np.array(vals, dtype=np.float32), (np.array(rows), np.array(cols))),
                       shape=(len(meta), N_BUCKETS))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out_dir / "tf.npz", tf)
    np.save(out_dir / "lengths.npy", np.array(lengths, dtype=np.float32))
    with open(out_dir / "passages.jsonl", "w", encoding="utf-8") as fh:
        for m in meta:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    (out_dir / "info.json").write_text(json.dumps({"passages": len(meta), "articles": len(titles),
                                                   "buckets": N_BUCKETS, "words_per": words_per}), encoding="utf-8")
    print(f"indexed {len(meta):,} passages from {len(titles):,} articles -> {out_dir}")
    return out_dir


@dataclass
class Hit:
    title: str
    text: str
    score: float
    title_match: bool = False


class Retriever:
    """BM25 (k1 = 1.2, b = 0.75), precomputed as one sparse passage x term weight matrix."""

    def __init__(self, index_dir: Path = DEFAULT_INDEX, k1: float = 1.2, b: float = 0.75,
                 pop_weight: float = 0.3):
        import numpy as np
        import scipy.sparse as sp

        index_dir = Path(index_dir)
        tf = sp.load_npz(index_dir / "tf.npz").tocoo()
        lengths = np.load(index_dir / "lengths.npy")
        self.passages = [json.loads(l) for l in open(index_dir / "passages.jsonl", encoding="utf-8")]
        n = len(self.passages)
        df = np.bincount(tf.col, minlength=N_BUCKETS)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        w = tf.data * (k1 + 1) / (tf.data + norm[tf.row])
        self.weights = sp.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        # Popularity prior: long articles are the central ones ("کراچی", "ماؤنٹ ایورسٹ", "محمد اقبال");
        # short stubs that happen to share the question's words should not beat them.
        alen = np.array([p.get("alen", 1000) for p in self.passages], dtype=np.float32)
        self.prior = 1 + pop_weight * np.log1p(alen / 2000)
        # exact-title lookup -> first passage of the article
        self.titles: dict[str, int] = {}
        for i, p in enumerate(self.passages):
            if p["part"] == 0:
                self.titles.setdefault(title_key(p["title"]), i)

    def _query_terms(self, query: str) -> list[int]:
        return sorted({term_id(t) for t in tokenize(query)})

    def max_possible(self, query: str) -> float:
        """Score of a passage containing every query term once (normaliser for gating)."""
        terms = self._query_terms(query)
        return float(self.idf[terms].sum()) if terms else 0.0

    def title_matches(self, query: str, max_n: int = 6) -> dict[int, float]:
        """Articles whose whole title occurs as a phrase in the query -> bonus (idf of the title)."""
        ws = words(query)
        found: dict[int, float] = {}
        for n in range(max_n, 0, -1):
            for i in range(len(ws) - n + 1):
                gram = ws[i:i + n]
                if n == 1 and (gram[0] in UR_STOPWORDS or len(gram[0]) < 3):
                    continue
                if all(g in UR_STOPWORDS for g in gram):
                    continue
                idx = self.titles.get(" ".join(gram))
                if idx is not None and idx not in found:
                    terms = sorted({term_id(t) for t in tokenize(" ".join(gram))})
                    found[idx] = float(self.idf[terms].sum()) * (1 + 0.5 * (n - 1))
        return found

    def search(self, query: str, k: int = 3) -> list[Hit]:
        import numpy as np

        terms = self._query_terms(query)
        if not terms:
            return []
        scores = np.asarray(self.weights[:, terms] @ self.idf[terms]).ravel() * self.prior
        bonus = self.title_matches(query)
        for idx, b in bonus.items():
            scores[idx] += b
        cand = np.argpartition(-scores, min(k * 4, len(scores) - 1))[: k * 4]
        cand = cand[np.argsort(-scores[cand])]
        hits, seen = [], set()
        for i in cand:
            p = self.passages[i]
            if scores[i] <= 0 or (p["title"], p["part"]) in seen:
                continue
            seen.add((p["title"], p["part"]))
            hits.append(Hit(p["title"], p["text"], float(scores[i]), int(i) in bonus))
            if len(hits) == k:
                break
        return hits


# ----------------------------------------------------------------------------- prompting
RAG_INSTRUCTION_UR = "درج ذیل معلومات کی مدد سے سوال کا مختصر اور درست جواب اردو میں دیں۔"


def should_retrieve(question: str) -> bool:
    """Urdu factual-looking questions only (the index is Urdu)."""
    if detect_language(question) != UR:
        return False
    if re.search(r"\d", question) and re.search(r"روپے|فیصد|کلو|میٹر|گھنٹ|جمع|ضرب|تقسیم|منٹ", question):
        return False                          # arithmetic word problems
    if re.search(r"خلاصہ|ترجمہ|منصوبہ|مضمون لکھ|کہانی|نظم|خط لکھ", question):
        return False                          # summarise / translate / creative tasks
    return len(question.split()) <= 40


_SENT = re.compile(r"(?<=[۔؟!?.])\s+")


def select_sentences(question: str, hits: list[Hit], max_sents: int = 4) -> list[tuple[str, str]]:
    """The sentences that share the most (content-word) terms with the question, in reading order.

    A 0.5 B model reads a few focused sentences far better than 300 words of loosely related text.
    The first sentence of each article (its definition) gets a small bonus.
    """
    q = {t for t in tokenize(question) if "_" not in t}
    scored = []
    for h_i, h in enumerate(hits):
        for s_i, sent in enumerate(_SENT.split(h.text)):
            if len(sent.split()) < 3:
                continue
            terms = set(tokenize(h.title + " " + sent))
            score = len(q & terms) + (0.5 if s_i == 0 else 0) - 0.1 * h_i
            scored.append((score, h_i, s_i, h.title, sent.strip()))
    best = sorted(scored, key=lambda x: -x[0])[:max_sents]
    return [(t, s) for _, _, _, t, s in sorted(best, key=lambda x: (x[1], x[2]))]


def build_rag_prompt(question: str, hits: list[Hit], max_sents: int = 6, style: str | None = None) -> str:
    import os

    style = style or os.environ.get("URDU_RAG_STYLE", "instruction")
    sents = select_sentences(question, hits, max_sents)
    ctx = "\n".join(f"- {s}" for _, s in sents) if sents else "\n\n".join(f"{h.title}: {h.text}" for h in hits)
    if style == "sandwich":   # question before and after the context (tested: 40 % vs 52 %, not used)
        return (f"سوال: {question}\n\nاس سوال کا جواب نیچے دی گئی معلومات میں ہے:\n{ctx}\n\n"
                f"اوپر دی گئی معلومات کی بنیاد پر مختصر جواب دیں۔ سوال: {question}")
    return f"{RAG_INSTRUCTION_UR}\n\nمعلومات:\n{ctx}\n\nسوال: {question}"


def retrieve_for(retriever: Retriever, question: str, k: int = 3, min_rel: float = 0.5,
                 hint: str | None = None) -> list[Hit]:
    """Top passages if a top hit's article is named in the question or the best passage covers enough of it.

    ``min_rel`` = best score / score of a passage containing every query term; 0.5 keeps the
    factual eval questions and drops arithmetic, advice and comparison prompts (0.2 - 0.45).
    """
    if not should_retrieve(question):
        return []
    hits = retriever.search(question, k + 1)
    bound = retriever.max_possible(question)
    if not hits or bound <= 0:
        return []
    if not any(h.title_match for h in hits) and hits[0].score / bound < min_rel:
        return []
    keep = [h for h in hits if h.score >= 0.7 * hits[0].score][:k]
    if hint:
        # Query expansion with the model's own first guess ("علامہ اقبال" for the national poet):
        # interleave its hits with the question-only hits, so a wrong guess cannot take over.
        extra = retriever.search(f"{question} {hint}", k)
        merged, seen = [], set()
        for pair in zip(extra + [None] * k, keep + [None] * k):
            for h in pair:
                if h is not None and (h.title, h.text[:40]) not in seen:
                    seen.add((h.title, h.text[:40]))
                    merged.append(h)
        keep = merged[:k]
    return keep


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--parquet", default=str(DEFAULT_PARQUET))
    b.add_argument("--out", default=str(DEFAULT_INDEX))
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--index", default=str(DEFAULT_INDEX))
    s.add_argument("-k", type=int, default=3)
    args = ap.parse_args()
    if args.cmd == "build":
        build_index(Path(args.parquet), Path(args.out))
        return
    r = Retriever(Path(args.index))
    bound = r.max_possible(args.query)
    for h in r.search(args.query, args.k):
        print(f"{h.score:6.2f} ({h.score / max(bound, 1e-9):.2f}){' T' if h.title_match else ''}  [{h.title}] "
              f"{h.text[:200]}")
    print("gated ->", [h.title for h in retrieve_for(r, args.query)])


if __name__ == "__main__":
    main()
