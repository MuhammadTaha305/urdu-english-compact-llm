"""Stage 5 - Gradio demo of the final bilingual model.

    python -m urdu_llm.demo.app                         # final model from the Hub, Urdu Wikipedia RAG on
    python -m urdu_llm.demo.app --no-rag                # model only
    python -m urdu_llm.demo.app --compare               # + side-by-side tab with the Q2 baseline
    python -m urdu_llm.demo.app --share                 # public gradio.live link

Full-screen chat UI: slim top bar with a light/dark switch, collapsible sidebar
(new chat, examples, settings), large chat area with Nastaliq right-to-left
rendering for Urdu, task presets (chat / translate / summarise with a length
slider). Retrieval and the summary guard work silently behind the answers.
"""
from __future__ import annotations

import argparse
import json
import os

from ..chat import DEFAULT_SYSTEM_PROMPT
from ..config import REPO_ROOT
from ..lang import UR, detect_language
from .engine import Engine, summary_prompt

DEFAULT_MODEL = os.environ.get("URDU_LLM_MODEL", "arehmanshahliani/urdu-english-qwen2.5-0.5b-sft")

EXAMPLES = [
    "قائداعظم محمد علی جناح کب پیدا ہوئے؟",
    "کے ٹو پہاڑ کی بلندی کتنی ہے؟",
    "ضیائی تالیف کا عمل مختصراً سمجھائیں۔",
    "صحت مند رہنے کے تین طریقے بتائیں۔",
    "Translate into Urdu: «Education is the key to progress.»",
    "Explain photosynthesis in two sentences.",
]
TASKS = {
    "Chat": "{x}",
    "English → اردو": "Translate the following sentence into Urdu: «{x}»",
    "اردو → English": "اس جملے کو انگریزی میں ترجمہ کریں: «{x}»",
    "Summarise · خلاصہ": None,      # built by engine.summary_prompt with the chosen length
}
SUMMARISE = "Summarise · خلاصہ"

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap" rel="stylesheet">
<script>
  // apply the saved (or system) colour scheme before first paint
  (function () {
    if (new URLSearchParams(location.search).has("__theme")) return;   // explicit ?__theme= wins
    const saved = localStorage.getItem("ue-theme");
    const dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    const apply = () => document.body && document.body.classList.toggle("dark", dark);
    if (document.body) apply(); else document.addEventListener("DOMContentLoaded", apply);
  })();
</script>
"""

TOGGLE_JS = """
() => {
  const dark = !document.body.classList.contains("dark");
  document.body.classList.toggle("dark", dark);
  localStorage.setItem("ue-theme", dark ? "dark" : "light");
}
"""

CSS = """
:root { --ue-accent: #2f5bea; --ue-accent-soft: rgba(47,91,234,.10); }
.dark { --ue-accent: #7c9cff; --ue-accent-soft: rgba(124,156,255,.14); }

/* full-screen layout */
.gradio-container { max-width: 100% !important; width: 100% !important; padding: 0 28px !important;
                    font-family: 'Inter', system-ui, sans-serif !important; }
.main, .wrap, .contain { max-width: 100% !important; }
footer { display: none !important; }

/* top bar */
#topbar { display: flex; align-items: center; justify-content: space-between; padding: 14px 4px 10px;
          border-bottom: 1px solid var(--border-color-primary); margin-bottom: 14px; }
#brand { display: flex; align-items: center; gap: 14px; }
#brand .logo { width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center;
               background: var(--ue-accent); color: #fff; font-family: 'Noto Nastaliq Urdu', serif;
               font-size: 19px; line-height: 1; padding-bottom: 8px; letter-spacing: 1px; box-shadow: 0 6px 18px var(--ue-accent-soft); }
#brand h1 { margin: 0; font-size: 1.3rem; font-weight: 700; letter-spacing: -.01em; color: var(--body-text-color); }
#brand p { margin: 2px 0 0; font-size: .9rem; color: var(--body-text-color-subdued); }
#brand .ur-inline { font-family: 'Noto Nastaliq Urdu', serif; }
#brand .sep { opacity: .5; margin: 0 4px; }
#theme-btn { max-width: 150px; min-width: 120px; border-radius: 999px !important; }

/* chat */
#chatbot { border-radius: 16px !important; border: 1px solid var(--border-color-primary) !important;
           background: var(--background-fill-primary) !important; }
#chatbot .message-content, #chatbot .message-content * { font-size: 17px !important; line-height: 1.7 !important; }
#chatbot .prose, #chatbot .prose * { font-size: 17px !important; }
#chatbot { --color-accent-soft: var(--ue-accent-soft); }
.urdu, .urdu * { font-family: 'Noto Nastaliq Urdu', serif !important; direction: rtl; text-align: right;
                 font-size: 19px !important; line-height: 2.3 !important; }

/* composer */
#composer { border: 1px solid var(--border-color-primary); border-radius: 16px; padding: 10px 12px;
            background: var(--background-fill-primary); margin-top: 12px; gap: 10px; align-items: center; }
#composer:focus-within { border-color: var(--ue-accent); box-shadow: 0 0 0 3px var(--ue-accent-soft); }
#input, #input > *, #input label, #input .wrap, .dark #input, .dark #input > * {
    background: transparent !important; border: none !important; box-shadow: none !important; }
#input textarea { font-size: 17px !important; line-height: 1.6 !important; border: none !important;
                  box-shadow: none !important; background: transparent !important; padding: 10px 6px !important; }
#task-select { max-width: 210px; }
#send-btn { border-radius: 12px !important; min-height: 46px; font-weight: 600; }
.tool-btn button, .tool-btn { border-radius: 10px !important; }

/* sidebar */
.sidebar { font-size: 15px; }
.sidebar .ex-btn { justify-content: flex-start !important; text-align: start !important; white-space: normal !important;
                   font-weight: 400 !important; border-radius: 10px !important; }
.sidebar .ex-ur { font-family: 'Noto Nastaliq Urdu', serif !important; direction: rtl; text-align: right !important;
                  justify-content: flex-end !important; line-height: 2 !important; }
.muted { color: var(--body-text-color-subdued); font-size: .85rem; }

/* tabs */
.tab-nav button { font-size: 15px !important; font-weight: 500 !important; }
.tab-nav button.selected { color: var(--ue-accent) !important; border-color: var(--ue-accent) !important; }
"""


def make_theme():
    import gradio as gr

    return gr.themes.Base(
        primary_hue=gr.themes.Color(c50="#eef2ff", c100="#e0e7ff", c200="#c7d2fe", c300="#a5b4fc", c400="#7c9cff",
                                    c500="#2f5bea", c600="#2648c9", c700="#1f3ba6", c800="#1b3187", c900="#172a6e",
                                    c950="#0f1b47"),
        neutral_hue="slate", radius_size="lg", text_size="lg",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#f6f7fb", body_background_fill_dark="#0e1117",
        background_fill_primary="#ffffff", background_fill_primary_dark="#161b22",
        background_fill_secondary="#f8fafc", background_fill_secondary_dark="#1c2230",
        border_color_primary="#e5e7eb", border_color_primary_dark="#2a3140",
        block_border_width="0px", block_shadow="none",
        button_primary_background_fill="#2f5bea", button_primary_background_fill_dark="#4c6ef5",
        button_primary_background_fill_hover="#2648c9", button_primary_background_fill_hover_dark="#5f7ff7",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="#ffffff", button_secondary_background_fill_dark="#1c2230",
        button_secondary_border_color="#e5e7eb", button_secondary_border_color_dark="#2a3140",
        input_background_fill="#ffffff", input_background_fill_dark="#161b22",
    )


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
    with gr.Blocks(title="Urdu–English Assistant", fill_height=True, fill_width=True) as demo:
        # ---------------------------------------------------------------- top bar
        with gr.Row(elem_id="topbar", equal_height=True):
            gr.HTML('<div id="brand"><div class="logo">اب</div><div><h1>Urdu–English Assistant</h1>'
                    '<p>English <span class="sep">·</span> <span class="ur-inline">اردو</span></p></div></div>')
            theme_btn = gr.Button("◐  Light / Dark", elem_id="theme-btn", size="sm", variant="secondary", scale=0)
        theme_btn.click(None, js=TOGGLE_JS)

        # ---------------------------------------------------------------- sidebar
        with gr.Sidebar(open=True, width=300):
            new_chat = gr.Button("＋  New chat", variant="primary")
            gr.Markdown("#### Try asking")
            ex_btns = [gr.Button(e, size="sm", variant="secondary",
                                 elem_classes=["ex-btn"] + (["ex-ur"] if detect_language(e) == UR else []))
                       for e in EXAMPLES]
            with gr.Accordion("Settings", open=False):
                use_rag = gr.Checkbox(has_rag, label="Knowledge lookup for factual questions", interactive=has_rag)
                temp = gr.Slider(0.0, 1.2, 0.0, step=0.1, label="Creativity")
                max_new = gr.Slider(32, 768, 320, step=32, label="Max answer length (tokens)")
                system = gr.Textbox(DEFAULT_SYSTEM_PROMPT, label="System prompt", lines=3)
            gr.Markdown('<p class="muted">Qwen2.5-0.5B, adapted to Urdu. Answers can contain mistakes.</p>')

        # ---------------------------------------------------------------- main area
        with gr.Tabs():
            with gr.Tab("Chat"):
                chatbot = gr.Chatbot(elem_id="chatbot", height="calc(100vh - 300px)", show_label=False,
                                     autoscroll=True,
                                     placeholder="<div style='text-align:center;opacity:.75;padding-top:8vh'>"
                                                 "<h2 style='margin-bottom:4px'>How can I help?</h2>"
                                                 "<p class='urdu' style='text-align:center'>آپ کی کیا مدد کر سکتا ہوں؟</p>"
                                                 "</div>")
                with gr.Row(elem_id="composer", equal_height=True):
                    task = gr.Dropdown(list(TASKS), value="Chat", show_label=False, container=False,
                                       elem_id="task-select", scale=0, min_width=190)
                    box = gr.Textbox(placeholder="Message in Urdu or English…  ·  یہاں لکھیں", show_label=False,
                                     lines=1, max_lines=10, scale=8, elem_id="input", autofocus=True, container=False)
                    send = gr.Button("Send", variant="primary", elem_id="send-btn", scale=0, min_width=100)
                sum_len = gr.Slider(1, 10, 2, step=1, visible=False, label="Summary length (sentences)")
                with gr.Row():
                    stop = gr.Button("Stop", size="sm", variant="secondary", elem_classes=["tool-btn"], scale=0)
                    retry = gr.Button("Regenerate", size="sm", variant="secondary", elem_classes=["tool-btn"], scale=0)

                def user_turn(msg, hist, task_name, n_sum):
                    msg = (msg or "").strip()
                    if not msg:
                        return gr.update(), hist
                    content = summary_prompt(msg, int(n_sum)) if task_name == SUMMARISE \
                        else TASKS[task_name].format(x=msg)
                    return "", hist + [{"role": "user", "content": wrap(content)}]

                def bot_turn(hist, sys_prompt, rag, t, n):
                    if not hist or hist[-1]["role"] != "user":
                        yield hist
                        return
                    msgs = [{"role": "system", "content": sys_prompt}] if sys_prompt.strip() else []
                    msgs += [{"role": m["role"], "content": unwrap(m["content"])} for m in hist
                             if m.get("role") in ("user", "assistant")]
                    hist = hist + [{"role": "assistant", "content": "…"}]
                    for partial, _ in eng.stream(msgs, int(n), float(t), bool(rag)):
                        hist[-1]["content"] = wrap(partial)
                        yield hist

                def drop_last_answer(hist):
                    while hist and hist[-1]["role"] == "assistant":
                        hist = hist[:-1]
                    return hist

                gen_inputs = [chatbot, system, use_rag, temp, max_new]
                turn_inputs = [box, chatbot, task, sum_len]
                task.change(lambda t: gr.update(visible=t == SUMMARISE), task, sum_len, queue=False)
                ev1 = box.submit(user_turn, turn_inputs, [box, chatbot], queue=False).then(bot_turn, gen_inputs, chatbot)
                ev2 = send.click(user_turn, turn_inputs, [box, chatbot], queue=False).then(bot_turn, gen_inputs, chatbot)
                ev3 = retry.click(drop_last_answer, chatbot, chatbot, queue=False).then(bot_turn, gen_inputs, chatbot)
                stop.click(None, None, None, cancels=[ev1, ev2, ev3])
                new_chat.click(lambda: ([], ""), None, [chatbot, box], queue=False)
                for b, e in zip(ex_btns, EXAMPLES):
                    b.click(lambda e=e: (e, "Chat"), None, [box, task], queue=False)

            if compare is not None:
                with gr.Tab("Compare models"):
                    q = gr.Textbox(label="Prompt", placeholder=EXAMPLES[0], lines=3)
                    go = gr.Button("Generate both", variant="primary")
                    with gr.Row():
                        a = gr.Markdown()
                        b = gr.Markdown()

                    def both(prompt):
                        msgs = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
                        ra = rb = ""
                        for ra, _ in eng.stream(msgs, rag=False):
                            yield f"#### CPT → SFT (final)\n{wrap(ra)}", ""
                        for rb, _ in compare.stream(msgs, rag=False):
                            yield f"#### CPT → SFT (final)\n{wrap(ra)}", f"#### base → SFT\n{wrap(rb)}"

                    go.click(both, q, [a, b])

            with gr.Tab("Evaluation"):
                gr.Markdown(load_results())
                with gr.Row():
                    for fig in ("eval_judge_scores.png", "eval_perplexity.png", "cpt_ablation_ppl.png"):
                        p = REPO_ROOT / "report" / "figures" / fig
                        if p.exists():
                            gr.Image(str(p), show_label=False, interactive=False)
            with gr.Tab("About"):
                gr.Markdown(f"""
### Model
`{eng.model_id}` — Qwen2.5-0.5B, continually pre-trained on Urdu (70 %) and English (30 %) text, then
instruction-tuned on 40 k bilingual conversations.

### Tips
Ask in Urdu for an Urdu answer and in English for an English one. Use the menu next to the message box for
translation and summaries (choose the number of sentences), or simply write the request in the chat.
""")
    demo.launch_kwargs = {"theme": make_theme(), "css": CSS, "head": HEAD}   # gradio 6: styling goes to launch()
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
