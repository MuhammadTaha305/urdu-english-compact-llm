"""Stage 5 - Gradio demo of the final bilingual model (Urdu-first UI).

    python -m urdu_llm.demo.app                         # final model from the Hub, Urdu Wikipedia RAG on
    python -m urdu_llm.demo.app --no-rag                # model only
    python -m urdu_llm.demo.app --compare               # + side-by-side tab with the Q2 baseline
    python -m urdu_llm.demo.app --share                 # public gradio.live link

UI: Nastaliq font and right-to-left layout for Urdu messages (detected per
message), streaming answers, "Wikipedia sources" panel when retrieval was used,
task presets (ask / translate / summarise), example chips, settings drawer, and a
results tab with the evaluation numbers. Runs on CPU (~2 GB RAM).
"""
from __future__ import annotations

import argparse
import html
import json
import os

from ..chat import DEFAULT_SYSTEM_PROMPT
from ..config import REPO_ROOT
from ..lang import UR, detect_language
from .engine import Engine, summary_prompt

DEFAULT_MODEL = os.environ.get("URDU_LLM_MODEL", "arehmanshahliani/urdu-english-qwen2.5-0.5b-sft")

EXAMPLES_UR = [
    "قائداعظم محمد علی جناح کب پیدا ہوئے؟",
    "کے ٹو پہاڑ کی بلندی کتنی ہے؟",
    "مینار پاکستان کس شہر میں واقع ہے؟",
    "ضیائی تالیف کا عمل مختصراً سمجھائیں۔",
    "صحت مند رہنے کے تین طریقے بتائیں۔",
    "اس جملے کا انگریزی میں ترجمہ کریں: «آج موسم بہت خوشگوار ہے۔»",
]
EXAMPLES_EN = [
    "Translate into Urdu: «Education is the key to progress.»",
    "Explain photosynthesis in two sentences.",
    "A train travels 180 km in 2 hours. What is its average speed?",
]
TASKS = {
    "💬 Chat / سوال": "{x}",
    "🔁 English → اردو": "Translate the following sentence into Urdu: «{x}»",
    "🔁 اردو → English": "اس جملے کو انگریزی میں ترجمہ کریں: «{x}»",
    "📝 خلاصہ (Summarise)": None,      # built by engine.summary_prompt with the chosen length
}
SUMMARISE = "📝 خلاصہ (Summarise)"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&family=Inter:wght@400;600;700&display=swap');
:root { --brand: #0f766e; --brand-2: #14b8a6; }
.gradio-container { max-width: 1180px !important; margin: auto; font-family: 'Inter', system-ui, sans-serif; }
#hero { background: linear-gradient(135deg, #064e3b 0%, #0f766e 55%, #14b8a6 100%); color: white;
        border-radius: 18px; padding: 22px 28px; margin-bottom: 8px; box-shadow: 0 10px 30px rgba(15,118,110,.25); }
#hero h1 { margin: 0; font-size: 1.75rem; font-weight: 700; color: white; }
#hero .ur { font-family: 'Noto Nastaliq Urdu', serif; font-size: 1.5rem; direction: rtl; line-height: 2.3; }
#hero p { margin: 4px 0 0; opacity: .92; color: white; }
#hero .pills span { display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
        border-radius: 999px; padding: 3px 11px; margin: 8px 6px 0 0; font-size: .82rem; }
.urdu, .urdu * { font-family: 'Noto Nastaliq Urdu', serif !important; direction: rtl; text-align: right;
        line-height: 2.25 !important; font-size: 1.06rem; }
#chatbot .message { font-size: 1rem; }
#chatbot .message:has(.urdu) { direction: rtl; }
#sources { border-left: 4px solid var(--brand); background: rgba(20,184,166,.07); border-radius: 10px; padding: 4px 14px; }
#sources .src-title { font-weight: 600; color: var(--brand); }
#sources .src-text { font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; text-align: right; line-height: 2.1;
        font-size: .92rem; opacity: .9; }
#input textarea { font-size: 1.05rem; }
#input textarea:lang(ur), .rtl textarea { direction: rtl; font-family: 'Noto Nastaliq Urdu', serif; }
.chip button { border-radius: 999px !important; }
.ex-ur button, .ex-ur { font-family: 'Noto Nastaliq Urdu', serif !important; direction: rtl; }
footer { display: none !important; }
.stat { text-align: center; border-radius: 14px; padding: 14px; background: rgba(15,118,110,.08); }
.stat b { font-size: 1.6rem; color: var(--brand); display: block; }
"""

HERO = """
<div id="hero">
  <h1>Urdu–English Compact Assistant <span class="ur">· اردو معاون</span></h1>
  <p>Qwen2.5-0.5B → continual pre-training on 60 M Urdu/English tokens → bilingual instruction tuning
     {rag_note}</p>
  <div class="pills"><span>0.5 B parameters</span><span>runs on CPU</span><span>Urdu PPL 11.5 → 5.2</span>
     <span>Judge 3.5 → 7.5 / 10</span>{rag_pill}</div>
</div>
"""


def wrap(text: str) -> str:
    """Mark Urdu text so CSS renders it right-to-left in Nastaliq."""
    if text and detect_language(text) in (UR, "mixed"):
        return f'<div class="urdu" dir="rtl">\n\n{text}\n\n</div>'
    return text


def unwrap(text) -> str:
    if isinstance(text, list):   # gradio 6 content parts
        text = "".join(c.get("text", "") for c in text if isinstance(c, dict))
    text = str(text or "")
    if text.startswith('<div class="urdu"'):
        text = text.split(">", 1)[1].rsplit("</div>", 1)[0].strip()
    return text


def sources_html(sources) -> str:
    if not sources:
        return ""
    items = "".join(
        f'<p><span class="src-title">📚 {html.escape(s.title)}</span>'
        f' · <a href="https://ur.wikipedia.org/wiki/{html.escape(s.title.replace(" ", "_"))}" target="_blank">'
        f'ur.wikipedia</a><br><span class="src-text">{html.escape(s.text[:320])}…</span></p>' for s in sources)
    return f'<div id="sources"><p><b>Answer grounded in Urdu Wikipedia</b></p>{items}</div>'


def load_results() -> str:
    p = REPO_ROOT / "report" / "results" / "eval_summary.md"
    md = p.read_text(encoding="utf-8") if p.exists() else "_No evaluation summary found._"
    f = REPO_ROOT / "report" / "results" / "factual_final.json"
    f2 = REPO_ROOT / "report" / "results" / "factual_rag_v2.json"
    if f.exists():
        r = json.loads(f.read_text(encoding="utf-8"))["results"]
        if f2.exists():
            r["rag v2 (current)"] = json.loads(f2.read_text(encoding="utf-8"))["results"]["rag"]
        names = {"plain": "model only", "rag": "rag v1"}
        rows = "\n".join(f"| {names.get(m, m)} | {v['accuracy'] * 100:.0f} % ({v['correct']}/{v['n']}) |"
                         for m, v in r.items())
        md = ("## Urdu factual accuracy (50 short-answer questions)\n\n| Mode | Accuracy |\n|---|---:|\n"
              + rows + "\n\n" + md)
    return md


def build_ui(eng: Engine, compare: Engine | None = None):
    import gradio as gr

    has_rag = eng.retriever is not None
    hero = HERO.format(rag_note="+ Urdu Wikipedia retrieval for factual questions." if has_rag else ".",
                       rag_pill="<span>📚 Wikipedia RAG</span>" if has_rag else "")
    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="emerald", neutral_hue="slate",
                           radius_size="lg", font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

    with gr.Blocks(title="اردو–English Assistant") as demo:
        gr.HTML(hero)
        with gr.Tabs():
            # ------------------------------------------------------------------ chat
            with gr.Tab("💬 Chat · گفتگو"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=7):
                        chatbot = gr.Chatbot(elem_id="chatbot", height=500, show_label=False,
                                             placeholder="<div style='text-align:center;opacity:.7'>"
                                                         "<h3>Ask in Urdu or English</h3>"
                                                         "<p class='urdu'>اردو یا انگریزی میں سوال پوچھیں</p></div>")
                        sources = gr.HTML()
                        with gr.Row():
                            task = gr.Dropdown(list(TASKS), value=list(TASKS)[0], show_label=False, scale=2,
                                               container=False)
                            box = gr.Textbox(placeholder="یہاں لکھیں… / Type here…", show_label=False, lines=1,
                                             max_lines=8, scale=7, elem_id="input", autofocus=True,
                                             container=False, rtl=False)
                            send = gr.Button("Send ➤", variant="primary", scale=1, min_width=90)
                        sum_len = gr.Slider(1, 10, 2, step=1, visible=False, interactive=True,
                                            label="Summary length (sentences) · خلاصہ کتنے جملوں میں")
                        with gr.Row():
                            stop = gr.Button("■ Stop", size="sm", variant="secondary")
                            retry = gr.Button("↻ Regenerate", size="sm", variant="secondary")
                            clear = gr.Button("🗑 New chat", size="sm", variant="secondary")
                    with gr.Column(scale=3, min_width=260):
                        gr.Markdown("**Try an example**")
                        ex_ur = gr.Dataset(components=[gr.Textbox(visible=False)], samples=[[e] for e in EXAMPLES_UR],
                                           type="values", elem_classes=["ex-ur"], label="اردو")
                        ex_en = gr.Dataset(components=[gr.Textbox(visible=False)], samples=[[e] for e in EXAMPLES_EN],
                                           type="values", label="English")
                        with gr.Accordion("⚙️ Settings", open=False):
                            use_rag = gr.Checkbox(has_rag, label="📚 Use Urdu Wikipedia for factual questions",
                                                  interactive=has_rag)
                            temp = gr.Slider(0.0, 1.2, 0.0, step=0.1, label="Creativity (temperature, 0 = most accurate)")
                            max_new = gr.Slider(32, 768, 320, step=32, label="Max answer length (tokens)")
                            system = gr.Textbox(DEFAULT_SYSTEM_PROMPT, label="System prompt", lines=3)
                        gr.Markdown("<small>A 0.5 B model can still be wrong: check important facts. "
                                    "Wikipedia grounding is used only for Urdu factual questions.</small>")

                def user_turn(msg, hist, task_name, n_sum):
                    msg = (msg or "").strip()
                    if not msg:
                        return gr.update(), hist
                    content = summary_prompt(msg, int(n_sum)) if task_name == SUMMARISE else TASKS[task_name].format(x=msg)
                    return "", hist + [{"role": "user", "content": wrap(content)}]

                def bot_turn(hist, sys_prompt, rag, t, n):
                    if not hist or hist[-1]["role"] != "user":
                        yield hist, gr.update()
                        return
                    msgs = [{"role": "system", "content": sys_prompt}] if sys_prompt.strip() else []
                    msgs += [{"role": m["role"], "content": unwrap(m["content"])} for m in hist
                             if m.get("role") in ("user", "assistant")]
                    hist = hist + [{"role": "assistant", "content": "…"}]
                    src = []
                    for partial, src in eng.stream(msgs, int(n), float(t), bool(rag)):
                        hist[-1]["content"] = wrap(partial)
                        yield hist, sources_html(src)
                    yield hist, sources_html(src)

                def drop_last_answer(hist):
                    while hist and hist[-1]["role"] == "assistant":
                        hist = hist[:-1]
                    return hist

                gen_inputs = [chatbot, system, use_rag, temp, max_new]
                task.change(lambda t: gr.update(visible=t == SUMMARISE), task, sum_len, queue=False)
                ev1 = box.submit(user_turn, [box, chatbot, task, sum_len], [box, chatbot], queue=False).then(
                    bot_turn, gen_inputs, [chatbot, sources])
                ev2 = send.click(user_turn, [box, chatbot, task, sum_len], [box, chatbot], queue=False).then(
                    bot_turn, gen_inputs, [chatbot, sources])
                ev3 = retry.click(drop_last_answer, chatbot, chatbot, queue=False).then(
                    bot_turn, gen_inputs, [chatbot, sources])
                stop.click(None, None, None, cancels=[ev1, ev2, ev3])
                clear.click(lambda: ([], ""), None, [chatbot, sources], queue=False)
                ex_ur.click(lambda v: v[0], ex_ur, box, queue=False)
                ex_en.click(lambda v: v[0], ex_en, box, queue=False)

            # ------------------------------------------------------------------ compare
            if compare is not None:
                with gr.Tab("⚖️ Compare models"):
                    q = gr.Textbox(label="Prompt", placeholder=EXAMPLES_UR[0], lines=2)
                    go = gr.Button("Generate both", variant="primary")
                    with gr.Row():
                        a = gr.Markdown(label="CPT → SFT (final)")
                        b = gr.Markdown(label="base → SFT (Q2)")

                    def both(prompt):
                        msgs = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
                        ra = rb = ""
                        for ra, _ in eng.stream(msgs, rag=False):
                            yield f"### CPT → SFT (final)\n{wrap(ra)}", ""
                        for rb, _ in compare.stream(msgs, rag=False):
                            yield f"### CPT → SFT (final)\n{wrap(ra)}", f"### base → SFT (Q2)\n{wrap(rb)}"

                    go.click(both, q, [a, b])

            # ------------------------------------------------------------------ results / about
            with gr.Tab("📊 Results"):
                gr.Markdown(load_results())
                for fig in ("eval_judge_scores.png", "eval_perplexity.png", "cpt_ablation_ppl.png"):
                    p = REPO_ROOT / "report" / "figures" / fig
                    if p.exists():
                        gr.Image(str(p), show_label=False, interactive=False)
            with gr.Tab("ℹ️ About"):
                gr.Markdown(f"""
**Model:** `{eng.model_id}` · device: `{eng.device}` · retrieval: {'on' if has_rag else 'off'}

**Pipeline.** Qwen2.5-0.5B → CPT with LoRA (+ embeddings) on 60 M tokens (70 % Urdu, 30 % English replay)
→ SFT on 40 k bilingual ChatML conversations → optional retrieval from 257 k Urdu Wikipedia passages (BM25 with
phrase matching and title linking) for factual Urdu questions.

**Tips.** Ask in Urdu for an Urdu answer and in English for an English one. Keep temperature at 0 for facts,
raise it for creative writing. Use the task menu for translation and summarisation (choose the summary length
with the slider, or just write e.g. "اس متن کا ایک جملے میں خلاصہ لکھیں" / "summarize in 5 sentences" in chat).
""")
    demo.launch_kwargs = {"theme": theme, "css": CSS}   # gradio 6: styling is passed to launch()
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--compare", nargs="?", const=DEFAULT_MODEL.replace("-sft", "-sft-from-base"),
                    help="also load the Q2 baseline for a side-by-side tab")
    ap.add_argument("--no-rag", action="store_true", help="disable Urdu Wikipedia retrieval")
    ap.add_argument("--device")
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    eng = Engine(args.model, args.device, use_rag=not args.no_rag)
    compare = Engine(args.compare, args.device, use_rag=False) if args.compare else None
    demo = build_ui(eng, compare)
    demo.queue().launch(server_port=args.port, share=args.share, **demo.launch_kwargs)


if __name__ == "__main__":
    main()
