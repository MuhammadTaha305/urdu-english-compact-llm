"""Look of the demo: colours, header, chat bubbles. No model or event logic in here.

Warm stone surfaces with one accent, the firoza (turquoise) of glazed Multani tiles.
Every colour is a ``--ue-*`` variable with a light and a dark value; the Gradio theme
points at the same variables, so a palette change happens in one place.
"""
from __future__ import annotations

# Speech bubble split down the middle, one half per language.
LOGO = """
<svg class="ue-logo" viewBox="0 0 48 50" aria-hidden="true">
  <path class="l" d="M23 2v38H14C6.8 40 2 35.2 2 28V14C2 6.8 6.8 2 14 2z"/>
  <path class="r" d="M25 6h9c7.2 0 12 4.8 12 12v13c0 7.2-4.8 12-12 12h-1l-8 6z"/>
  <text x="13" y="27" font-family="'Nunito Sans', sans-serif" font-weight="800" font-size="19">a</text>
  <text x="35" y="28" font-family="Tahoma, 'Segoe UI', sans-serif" font-weight="700" font-size="17">ب</text>
</svg>"""

ICON_THEME = """
<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8.5" fill="none"
  stroke="currentColor" stroke-width="2"/><path d="M12 3.500a8.5 8.5 0 0 1 0 17z" fill="currentColor"/></svg>"""


def header_html(pages: list[tuple[str, str]]) -> str:
    links = "".join(f'<button type="button" data-page="{key}" onclick="uePage(\'{key}\')"'
                    + (' aria-current="page"' if key == "chat" else "") + f">{label}</button>"
                    for key, label in pages)
    return (f'<div class="ue-head"><div class="ue-brand">{LOGO}<h1>Urdu–English <span>Assistant</span></h1></div>'
            f'<nav aria-label="Pages">{links}</nav>'
            f'<button type="button" class="ue-icon" onclick="ueTheme()" aria-label="Switch light or dark mode" '
            f'title="Light / dark">{ICON_THEME}</button></div>')


CHAT_BAR = """
<div class="ue-bar"><button type="button" class="ue-menu" onclick="uePanel()" aria-label="Show or hide examples and settings">
<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h16M8 12h12M4 18h16" stroke="currentColor"
stroke-width="1.8" stroke-linecap="round"/></svg></button><h2>Questions &amp; answers</h2></div>"""

EMPTY_CHAT = """
<div class="ue-empty"><p class="ue-hello" dir="rtl" lang="ur">جی، پوچھیے</p>
<p>Go ahead, ask. Urdu or English, whichever comes first.</p></div>"""

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Nunito+Sans:wght@400;600;700;800&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap" rel="stylesheet">
<script>
  function uePage(key) {
    document.body.dataset.page = key;
    document.querySelectorAll(".ue-head nav button").forEach(b =>
      b.dataset.page === key ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  }
  function uePanel() {
    // Wide screens start with the panel open, phones with it closed. The class sits on #page-chat, not on
    // body: Gradio prefixes rules inside @media with its own container, so body selectors never match there.
    document.getElementById("page-chat").classList.toggle(innerWidth > 900 ? "ue-panel-closed" : "ue-panel-open");
  }
  function ueTheme() {
    const dark = document.body.classList.toggle("dark");
    localStorage.setItem("ue-theme", dark ? "dark" : "light");
  }
  (function () {
    const start = () => {
      document.body.dataset.page = "chat";
      if (new URLSearchParams(location.search).has("__theme")) return;   // explicit ?__theme= wins
      const saved = localStorage.getItem("ue-theme");
      document.body.classList.toggle("dark",
        saved ? saved === "dark" : matchMedia("(prefers-color-scheme: dark)").matches);
    };
    if (document.body) start(); else document.addEventListener("DOMContentLoaded", start);
  })();
</script>
"""

CSS = """
:root {
  --ue-page: #ebe5e0;  --ue-panel: #f5f1ed;  --ue-ask: #ffffff;  --ue-reply: #d5cdc6;
  --ue-ink: #322e2a;   --ue-soft: #6a625b;   --ue-line: #d9d0c8;
  --ue-accent: #0e6568; --ue-accent-2: #2b8f8c; --ue-accent-deep: #0a4f52; --ue-on-accent: #ffffff;
  --ue-font: 'Nunito Sans', 'Noto Nastaliq Urdu', 'Segoe UI', sans-serif;
}
.dark {
  --ue-page: #1c1a18;  --ue-panel: #262321;  --ue-ask: #37322f;  --ue-reply: #474039;
  --ue-ink: #efe9e3;   --ue-soft: #b0a69d;   --ue-line: #3d3733;
  --ue-accent: #6cc3bd; --ue-accent-2: #3f9792; --ue-accent-deep: #8ad4ce; --ue-on-accent: #10201f;
}

body, gradio-app { background: var(--ue-page) !important; }
.gradio-container { max-width: 100% !important; padding: 0 !important; background: var(--ue-page) !important;
                    font-family: var(--ue-font) !important; color: var(--ue-ink); }
.gradio-container .main { padding: 0 !important; }
.gradio-container main { max-width: 100% !important; padding: 0 clamp(12px, 3vw, 48px) 18px !important; }
footer { display: none !important; }
.gradio-container button:focus-visible { outline: 2px solid var(--ue-accent); outline-offset: 2px; }

/* ---- header ---- */
#header { display: flex; align-items: center; gap: 14px; padding: 14px 0 0; flex-wrap: nowrap; }
#header > :first-child { flex: 1 1 auto; min-width: 0; padding: 0; }
#header .html-container, #talk-bar .html-container { padding: 0; }
.ue-head { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 16px;
           margin-right: -138px; }   /* reach under "New chat" so the links sit in the middle of the page */
.ue-head button { margin: 0; }
.ue-brand { display: flex; align-items: center; gap: 12px; }
.ue-brand h1 { margin: 0; font-size: 1.45rem; font-weight: 800; letter-spacing: -.015em; line-height: 1.1;
               color: var(--ue-accent); white-space: nowrap; }
.ue-brand h1 span { color: var(--ue-ink); font-weight: 600; }
.ue-logo { width: 46px; height: 48px; flex: none; }
.ue-logo .l { fill: var(--ue-accent); } .ue-logo .r { fill: var(--ue-accent-2); }
.ue-logo text { fill: var(--ue-on-accent); text-anchor: middle; }
.ue-head nav { display: flex; gap: 6px; }
.ue-head nav button { border: 0; background: none; cursor: pointer; padding: 10px 20px; border-radius: 999px;
                      font: 600 1.02rem/1.3 var(--ue-font); color: var(--ue-soft); transition: color .15s, background .15s; }
.ue-head nav button:hover { color: var(--ue-ink); }
.ue-head nav button[aria-current] { background: var(--ue-ask); color: var(--ue-ink); box-shadow: 0 1px 3px rgba(60,45,30,.10); }
.ue-icon { justify-self: end; margin-right: 138px !important; width: 44px; height: 44px; padding: 11px; border: 0; border-radius: 50%; cursor: pointer;
           background: none; color: var(--ue-soft); }
.ue-icon:hover { background: var(--ue-panel); color: var(--ue-ink); }
#new-chat { position: relative; flex: none; width: auto; min-width: 0; padding: 13px 26px; border-radius: 14px; font-size: 1.02rem; font-weight: 700; }

/* ---- pages (body[data-page] is set by uePage) ---- */
.ue-page { display: none !important; }
body[data-page="chat"] #page-chat { display: flex !important; }
body[data-page="compare"] #page-compare, body[data-page="evaluation"] #page-evaluation,
body[data-page="about"] #page-about { display: flex !important; }
.ue-doc { background: var(--ue-panel); border-radius: 18px; padding: clamp(18px, 3vw, 40px) !important; }
.ue-doc .prose { font-size: 1.02rem; }
.ue-doc .prose :is(p, li) { max-width: 78ch; }
/* wide tables use the whole page and scroll sideways on small screens instead of squeezing their words */
.ue-doc .prose table { display: block; border: 0; padding: 0; width: max-content; max-width: 100%; overflow-x: auto; font-variant-numeric: tabular-nums; }
.ue-doc .prose :is(th, td) { padding: 10px 12px; word-break: normal; overflow-wrap: normal; vertical-align: bottom; }
.ue-doc .prose td, .ue-doc .prose :is(th, td):first-child { white-space: nowrap; }
.ue-figure { background: #fff; border-radius: 14px; padding: 12px; }
.ue-figure img { width: 100%; height: auto; }
.ue-doc :is(table, tr, th, td) { border-color: var(--ue-line) !important; }
.gradio-container input[type="range"] { --neutral-200: var(--ue-line); }

/* ---- chat page: panel + conversation ---- */
#page-chat { flex-direction: row; flex-wrap: nowrap; gap: 0; height: calc(100dvh - 98px); min-height: 460px;
             border-radius: 18px; overflow: hidden; background: var(--ue-panel); align-items: stretch; }
#side { flex: 0 0 292px !important; min-width: 0 !important; width: 292px; padding: 20px 18px; gap: 8px; overflow-y: auto;
        flex-wrap: nowrap; border-inline-end: 1px solid var(--ue-line); }
#side > * { flex: none; }
#side h3 { margin: 0 0 4px; font-size: 1rem; font-weight: 700; color: var(--ue-ink); }
#page-chat.ue-panel-closed #side { display: none; }
#side .ex-btn { width: 100%; justify-content: flex-start; text-align: start; white-space: normal; font-weight: 400; font-size: .97rem;
                line-height: 1.45; padding: 10px 12px; border: 0; border-radius: 10px; background: none; box-shadow: none;
                color: var(--ue-ink); }
#side .ex-btn:hover { background: var(--ue-page); }
#side .ex-ur { direction: rtl; line-height: 2.1; padding: 4px 12px 8px; }
#side .ue-note { font-size: .86rem; color: var(--ue-soft); margin: 6px 0 0; }

#talk { flex: 1 1 0 !important; min-width: 0 !important; gap: 0; flex-wrap: nowrap; height: 100%; }
#talk-bar { flex: none; align-items: center; flex-wrap: nowrap; border-bottom: 1px solid var(--ue-line); padding-inline-end: 14px; }
#talk-bar > :first-child { flex: 1; padding: 0; }
.ue-bar { display: flex; align-items: center; gap: 18px; }
.ue-bar h2 { margin: 0; white-space: nowrap; font-size: 1.12rem; font-weight: 600; color: var(--ue-ink); }
.ue-menu { flex: none; width: 58px; height: 58px; margin: 0; padding: 16px; border-radius: 0 !important; border: 0; border-inline-end: 1px solid var(--ue-line); background: none;
           color: var(--ue-soft); cursor: pointer; }
.ue-menu:hover { color: var(--ue-ink); background: var(--ue-page); }
#retry-btn { flex: none; width: auto; min-width: 0; border: 0; background: none; box-shadow: none; color: var(--ue-soft); font-weight: 600; }
#retry-btn:hover { color: var(--ue-accent); }

#chatbot { flex: 1 1 0 !important; min-height: 0 !important; height: auto !important; border: 0 !important;
           border-radius: 0 !important; background: none !important; }
#chatbot .bubble-wrap { background: none; padding: 10px 0; }
#chatbot .top-panel, #chatbot .message-buttons-right { display: none; }   /* "New chat" clears; no need to copy a question */
#chatbot .message-buttons-left { margin: -20px 0 14px 68px; opacity: .7; }
#chatbot .message-buttons-left .icon-button-wrapper { border: 0; background: none; box-shadow: none; }
#chatbot .message-wrap { width: 100%; max-width: 860px; margin: 0 auto; padding: 14px 26px; gap: 6px; }

/* question: white bubble on the left with an avatar; answer: stone bubble, set in, tail bottom right */
#chatbot .message-row { max-width: 100%; margin: 0; }
#chatbot .user-row { align-self: flex-start; justify-content: flex-start; align-items: flex-start; margin: 14px 0 8px;
                     padding-inline-start: 0; flex-direction: row; }
#chatbot .user-row::before { content: 'آپ'; flex: none; width: 46px; height: 46px; border-radius: 50%; margin-right: 22px;
    background: var(--ue-accent); color: var(--ue-on-accent); text-align: center;
    font: 600 16px/36px 'Noto Nastaliq Urdu', serif; }
#chatbot .bot-row { align-self: flex-end; justify-content: flex-end; padding-left: 68px; margin: 4px 0 26px; }
#chatbot .flex-wrap > .message { position: relative; overflow: visible; border: 0; box-shadow: none; padding: 14px 20px; color: var(--ue-ink); }
#chatbot .user.message { background: var(--ue-ask); border-radius: 4px 14px 14px 14px; }
#chatbot .bot.message  { background: var(--ue-reply); border-radius: 14px 14px 0 14px; }
#chatbot .user.message::before { content: ''; position: absolute; left: -13px; top: 12px; width: 14px; height: 18px;
    background: var(--ue-ask); clip-path: polygon(100% 0, 100% 100%, 0 100%); }
#chatbot .bot.message::after { content: ''; position: absolute; right: 0; bottom: -13px; width: 22px; height: 14px;
    background: var(--ue-reply); clip-path: polygon(0 0, 100% 0, 100% 100%); }
#chatbot .message .message { padding: 0; }
#chatbot .message .prose, #chatbot .message .prose * { opacity: 1; font-size: 17px; line-height: 1.65; color: var(--ue-ink); }
#chatbot .message .urdu, #chatbot .message .urdu * { font-size: 18px; line-height: 2.25; }
.urdu { font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; text-align: right; }

/* eight-pointed star lattice of glazed tile work, fading out around the greeting */
.ue-empty { position: relative; text-align: center; color: var(--ue-soft); padding: 110px 40px; }
.ue-empty::before { content: ''; position: absolute; inset: -60px -220px; z-index: 0; background: var(--ue-accent); opacity: .17;
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 72 72' fill='none' stroke='%23000' stroke-width='1.6'%3E%3Cpath d='M36 8l8.2 8.2H55.8V27.8L64 36l-8.2 8.2V55.8H44.2L36 64l-8.2-8.2H16.2V44.2L8 36l8.2-8.2V16.2H27.800zM36 8V0M36 64v8M8 36H0M64 36h8M55.800 16.2L72 0M16.200 16.2L0 0M55.800 55.8L72 72M16.200 55.8L0 72'/%3E%3C/svg%3E"),
                radial-gradient(closest-side, transparent 46%, #000 66%, transparent);
    mask-size: 72px 72px, 100% 100%; mask-position: center; mask-composite: intersect; }
.ue-empty p { position: relative; }
.ue-empty p { margin: 0; font-size: 1.08rem; }
.ue-empty .ue-hello { font: 600 clamp(40px, 6vw, 68px)/2.5 'Noto Nastaliq Urdu', serif; color: var(--ue-accent); }

/* ---- composer ---- */
#composer { flex: none !important; gap: 10px; padding: 12px 18px 16px; border-top: 1px solid var(--ue-line); }
#task { padding: 0; border: 0; background: none; }
#task .wrap { gap: 6px; }
#task label { padding: 6px 14px; border: 1px solid var(--ue-line); border-radius: 999px; background: none; box-shadow: none;
              color: var(--ue-soft); font-size: .93rem; font-weight: 600; line-height: 1.6; cursor: pointer; }
#task label:hover { color: var(--ue-ink); }
#task label.selected { background: var(--ue-accent); border-color: var(--ue-accent); color: var(--ue-on-accent); }
#task label:focus-within { outline: 2px solid var(--ue-accent); outline-offset: 2px; }
#task input { position: absolute; opacity: 0; width: 1px; height: 1px; }
#task label span { margin: 0; color: inherit; }
#write { align-items: flex-end; gap: 12px; flex-wrap: nowrap; }
#input { flex: 1; min-width: 0 !important; padding: 0; border: 0; background: none; }
#input textarea { font: 400 17px/1.7 var(--ue-font); padding: 11px 18px; border: 1px solid var(--ue-line); border-radius: 14px;
                  background: var(--ue-ask); color: var(--ue-ink); box-shadow: none; unicode-bidi: plaintext; text-align: start; }
#input textarea:focus { border-color: var(--ue-accent); }
#input textarea::placeholder { color: var(--ue-soft); opacity: 1; }
#send-btn, #stop-btn { flex: none; width: 52px; min-width: 52px; height: 52px; padding: 0; border-radius: 50%; font-size: 0; }
#send-btn::before { content: ''; width: 22px; height: 22px; background: currentColor;
    clip-path: polygon(50% 0, 100% 50%, 86% 64%, 60% 38%, 60% 100%, 40% 100%, 40% 38%, 14% 64%, 0 50%); }
#stop-btn::before { content: ''; width: 16px; height: 16px; border-radius: 3px; background: currentColor; }

@media (max-width: 1080px) {
  .ue-brand h1 span { display: none; }
  .ue-head nav button { padding: 9px 14px; }
}
@media (max-width: 900px) {
  #side { display: none; }
  #page-chat.ue-panel-open #side { display: flex; position: absolute; z-index: 20; top: 57px; bottom: 0; left: 0; background: var(--ue-panel);
                         width: min(320px, 88%); box-shadow: 8px 0 24px rgba(40,30,20,.18); }
  #page-chat { position: relative; }
}
@media (max-width: 720px) {
  #header { padding: 10px 0 0; align-items: flex-start; }
  .ue-head { grid-template-columns: 1fr auto; gap: 10px 4px; margin-right: -112px; }
  .ue-icon { margin-right: 112px !important; }
  .ue-head nav { grid-row: 2; grid-column: 1 / -1; margin-right: 0; overflow-x: auto; }
  .ue-head nav button { padding: 7px 13px; font-size: .96rem; white-space: nowrap; }
  .ue-figure { overflow-x: auto !important; } .ue-figure :is(div, button:has(img), img) { max-width: none; }
  .ue-figure :is(.image-container, button:has(img), .image-frame, img) { width: 720px !important; }
  .ue-brand h1 { font-size: 1.15rem; } .ue-logo { width: 36px; height: 38px; }
  #new-chat { padding: 10px 14px; font-size: .95rem; }
  #page-chat { height: calc(100dvh - 128px); }
  #chatbot .message-wrap { padding: 8px 14px; }
  #chatbot .bot-row { padding-left: 28px; } #chatbot .message-buttons-left { margin-left: 28px; }
  #chatbot .user-row::before { width: 36px; height: 36px; margin-right: 18px; font-size: 13px; line-height: 28px; }
  #composer { padding: 10px 12px 12px; }
  #task .wrap { flex-wrap: nowrap; overflow-x: auto; } #task label { flex: none; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation-duration: .01ms !important; } }
"""


def make_theme():
    import gradio as gr

    both = {   # same variable in both modes; the variable itself changes under .dark
        "body_background_fill": "var(--ue-page)", "body_text_color": "var(--ue-ink)",
        "body_text_color_subdued": "var(--ue-soft)",
        "background_fill_primary": "var(--ue-panel)", "background_fill_secondary": "var(--ue-page)",
        "border_color_primary": "var(--ue-line)", "border_color_accent": "var(--ue-accent)",
        "color_accent_soft": "var(--ue-page)", "link_text_color": "var(--ue-accent)",
        "block_background_fill": "var(--ue-panel)", "block_label_text_color": "var(--ue-soft)",
        "block_title_text_color": "var(--ue-ink)", "block_border_width": "0px", "block_shadow": "none",
        "input_background_fill": "var(--ue-ask)", "input_border_color": "var(--ue-line)",
        "input_border_color_focus": "var(--ue-accent)",
        "slider_color": "var(--ue-accent)", "checkbox_background_color_selected": "var(--ue-accent)",
        "checkbox_border_color_selected": "var(--ue-accent)",
        "button_primary_background_fill": "var(--ue-accent)",
        "button_primary_background_fill_hover": "var(--ue-accent-deep)",
        "button_primary_text_color": "var(--ue-on-accent)", "button_primary_border_color": "transparent",
        "button_secondary_background_fill": "var(--ue-ask)", "button_secondary_text_color": "var(--ue-ink)",
        "button_secondary_background_fill_hover": "var(--ue-page)",
        "button_secondary_border_color": "var(--ue-line)",
        "table_even_background_fill": "var(--ue-panel)", "table_odd_background_fill": "var(--ue-panel)",
    }
    theme = gr.themes.Base(neutral_hue="stone", primary_hue="teal", radius_size="lg", text_size="lg",
                           # Font objects, not strings: launch() compares themes and Font == str raises
                           font=[gr.themes.Font(f) for f in
                                 ("Nunito Sans", "Noto Nastaliq Urdu", "Segoe UI", "sans-serif")])
    import inspect

    known = inspect.signature(theme.set).parameters
    return theme.set(**both, **{f"{k}_dark": v for k, v in both.items() if f"{k}_dark" in known},
                     color_accent="var(--ue-accent)")
