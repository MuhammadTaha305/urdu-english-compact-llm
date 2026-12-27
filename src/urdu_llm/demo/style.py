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
.ue-doc .prose { max-width: 78ch; font-size: 1.02rem; }
.ue-doc table { font-variant-numeric: tabular-nums; }
.ue-doc :is(table, tr, th, td) { border-color: var(--ue-line) !important; }
.gradio-container input[type="range"] { --neutral-200: var(--ue-line); }
"""
