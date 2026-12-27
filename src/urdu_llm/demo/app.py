"""Stage 5 - Gradio demo of the final bilingual model.

    python -m urdu_llm.demo.app                         # final model from the Hub, Urdu Wikipedia RAG on
    python -m urdu_llm.demo.app --no-rag                # model only
    python -m urdu_llm.demo.app --compare               # + side-by-side tab with the Q2 baseline
    python -m urdu_llm.demo.app --share                 # public gradio.live link

Header with page navigation and a light/dark switch, a collapsible panel with
examples and settings, and a chat with Nastaliq right-to-left rendering for Urdu
and task presets (chat / translate / summarise with a length slider). The look
lives in ``style.py``. Retrieval and the summary guard work silently behind the
answers.
"""
from __future__ import annotations

import argparse
import json
import os

from ..chat import DEFAULT_SYSTEM_PROMPT
from ..config import REPO_ROOT
from ..lang import UR, detect_language
from .engine import Engine, summary_prompt
from .style import CHAT_BAR, CSS, EMPTY_CHAT, HEAD, header_html, make_theme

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

PLACEHOLDERS = {
    "Chat": "Write in Urdu or English",
    "English → اردو": "English sentence to translate",
    "اردو → English": "ترجمے کے لیے اردو جملہ لکھیں",
    SUMMARISE: "Paste the text to summarise",
}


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
    pages = [("chat", "Chat"), ("evaluation", "Evaluation"), ("about", "About")]
    if compare is not None:
        pages.insert(1, ("compare", "Compare"))

    with gr.Blocks(title="Urdu–English Assistant", fill_width=True) as demo:
        with gr.Row(elem_id="header"):
            gr.HTML(header_html(pages), padding=False)
            new_chat = gr.Button("New chat", variant="primary", elem_id="new-chat", scale=0)

        # ---------------------------------------------------------------- chat
        with gr.Row(elem_id="page-chat", elem_classes=["ue-page"]):
            with gr.Column(elem_id="side"):
                gr.HTML("<h3>Try one of these</h3>", padding=False)
                ex_btns = [gr.Button(e, size="sm", variant="secondary",
                                     elem_classes=["ex-btn"] + (["ex-ur"] if detect_language(e) == UR else []))
                           for e in EXAMPLES]
                with gr.Accordion("Settings", open=False):
                    use_rag = gr.Checkbox(has_rag, label="Look facts up in Urdu Wikipedia", interactive=has_rag)
                    temp = gr.Slider(0.0, 1.2, 0.0, step=0.1, label="Creativity")
                    max_new = gr.Slider(32, 768, 320, step=32, label="Max answer length (tokens)")
                    system = gr.Textbox(DEFAULT_SYSTEM_PROMPT, label="System prompt", lines=3)
                gr.HTML('<p class="ue-note">A small model (0.5B). It gets things wrong, so check what matters.</p>')

            with gr.Column(elem_id="talk"):
                with gr.Row(elem_id="talk-bar"):
                    gr.HTML(CHAT_BAR, padding=False)
                    retry = gr.Button("Answer again", size="sm", elem_id="retry-btn", scale=0)
                chatbot = gr.Chatbot(elem_id="chatbot", show_label=False, autoscroll=True, layout="bubble",
                                     buttons=["copy"], placeholder=EMPTY_CHAT)
                with gr.Column(elem_id="composer"):
                    task = gr.Radio(list(TASKS), value="Chat", show_label=False, container=False, elem_id="task")
                    sum_len = gr.Slider(1, 10, 2, step=1, visible=False, label="Summary length (sentences)")
                    with gr.Row(elem_id="write"):
                        box = gr.Textbox(placeholder=PLACEHOLDERS["Chat"], show_label=False, lines=1, max_lines=8,
                                         elem_id="input", autofocus=True, container=False)
                        send = gr.Button("Send", variant="primary", elem_id="send-btn", scale=0)
                        stop = gr.Button("Stop", variant="primary", elem_id="stop-btn", scale=0, visible=False)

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
                task.change(lambda t: (gr.update(visible=t == SUMMARISE), gr.update(placeholder=PLACEHOLDERS[t])),
                            task, [sum_len, box], queue=False)

                def busy(on):   # Stop takes the place of Send while an answer is being written
                    return lambda: (gr.update(visible=not on), gr.update(visible=on))

                def answer(first):
                    run = first.then(busy(True), None, [send, stop], queue=False).then(bot_turn, gen_inputs, chatbot)
                    run.then(busy(False), None, [send, stop], queue=False)
                    return run

                runs = [answer(box.submit(user_turn, turn_inputs, [box, chatbot], queue=False)),
                        answer(send.click(user_turn, turn_inputs, [box, chatbot], queue=False)),
                        answer(retry.click(drop_last_answer, chatbot, chatbot, queue=False))]
                stop.click(busy(False), None, [send, stop], cancels=runs, queue=False)
                new_chat.click(lambda: ([], "", *busy(False)()), None, [chatbot, box, send, stop], cancels=runs,
                               queue=False, js="() => { uePage('chat'); }")
                for b, e in zip(ex_btns, EXAMPLES):
                    b.click(lambda e=e: (e, "Chat"), None, [box, task], queue=False,
                            js="() => { document.getElementById('page-chat').classList.remove('ue-panel-open'); }")

        if compare is not None:
            with gr.Column(elem_id="page-compare", elem_classes=["ue-page", "ue-doc"]):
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

        with gr.Column(elem_id="page-evaluation", elem_classes=["ue-page", "ue-doc"]):
            gr.Markdown(load_results())
            with gr.Row():
                for fig in ("eval_judge_scores.png", "eval_perplexity.png", "cpt_ablation_ppl.png"):
                    p = REPO_ROOT / "report" / "figures" / fig
                    if p.exists():
                        gr.Image(str(p), show_label=False, interactive=False)
        with gr.Column(elem_id="page-about", elem_classes=["ue-page", "ue-doc"]):
            gr.Markdown(f"""
### Model
`{eng.model_id}` — Qwen2.5-0.5B, continually pre-trained on Urdu (70 %) and English (30 %) text, then
instruction-tuned on 40 k bilingual conversations.

### Tips
Ask in Urdu for an Urdu answer and in English for an English one. Use the buttons above the message box for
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
