"""LangGraph client — editorial-styled Streamlit interface for the IT help desk agent.

Deviation from the workshop's `simple_client.py`: the chat UI is restyled (custom
CSS, agent-trace rendering, Spanish copy). The transport layer is unchanged — the
same `langgraph_sdk` client, threads, and `runs.stream` loop as upstream.
"""

import html
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import streamlit as st
from langgraph_sdk import get_sync_client

BASE_URL = os.getenv("LANGGRAPH_API_URL", "http://127.0.0.1:2024")
CLIENT = get_sync_client(url=BASE_URL)
STREAMING = False  # Not all models support streaming with tool calling

ROOT = Path(__file__).parent.parent.parent
KB_DIR = ROOT / "data" / "it-knowledge-base"
SKILLS_DIR = ROOT / "skills"

TOOL_LABELS = {
    "company_llc_it_knowledge_base": "Recuperación en <code>company_llc_it_kb</code>",
    "web_search": "Búsqueda web vía MCP",
    "get_skill": "Carga de skill",
    "list_available_skills": "Inventario de skills",
}

st.set_page_config(
    page_title="Agente de conocimiento",
    layout="wide",
    page_icon="🟥",
    initial_sidebar_state="expanded",
)

# =============================================================================
# STYLE
# =============================================================================

st.markdown(
    """
<style>
:root {
  --ink: #111111;
  --ink-soft: #6E6E6E;
  --ink-faint: #9A9A9A;
  --rule: #E3E3E1;
  --accent: #E03C31;
  --bg: #FFFFFF;
  --bg-alt: #F7F7F5;
  --mono: "SF Mono", "Consolas", "JetBrains Mono", "Courier New", monospace;
  --sans: "Helvetica Neue", Inter, -apple-system, "Segoe UI", Arial, sans-serif;
}

/* Chrome removal */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
[data-testid="stAppViewContainer"] { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; height: 0; }
.block-container { padding-top: 1.6rem !important; max-width: 900px; }

html, body, [data-testid="stAppViewContainer"] * { font-family: var(--sans); color: var(--ink); }

/* ---------- Sidebar (pinned: cannot be collapsed) ---------- */
[data-testid="stSidebar"] {
  background: var(--bg); border-right: 1px solid var(--rule);
  position: fixed; top: 0; left: 0; height: 100vh;
  min-width: 300px !important; max-width: 300px !important;
  transform: none !important; visibility: visible !important;
}
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
[data-testid="stSidebar"] > div { height: 100vh; overflow-y: auto; }
/* Remove every affordance that would hide the sidebar */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[data-testid="stSidebarHeader"] button,
[data-testid="stSidebarNavCollapseButton"] { display: none !important; }
[data-testid="stSidebarResizeHandle"] { display: none !important; }

.brand-kicker {
  display: flex; align-items: center; gap: 8px;
  font-size: 10.5px; font-weight: 700; letter-spacing: .14em;
  text-transform: uppercase; color: var(--ink-soft); margin-bottom: 10px;
}
.brand-kicker .chip { width: 11px; height: 11px; background: var(--accent); display: inline-block; }
.brand-title {
  font-size: 30px; font-weight: 800; line-height: 1.03;
  letter-spacing: -.025em; margin: 0 0 18px 0;
}
.rule { border-top: 1px solid var(--rule); margin: 16px 0 14px; }

.label {
  font-size: 10.5px; font-weight: 700; letter-spacing: .14em;
  text-transform: uppercase; color: var(--ink-faint);
  display: block; margin-bottom: 8px;
}
.label-accent { color: var(--accent); }

.thread-box {
  font-family: var(--mono); font-size: 12px; color: var(--ink);
  background: var(--bg-alt); border: 1px solid var(--rule);
  padding: 8px 10px; letter-spacing: .01em;
}

.kb-row {
  display: flex; justify-content: space-between; align-items: baseline;
  padding: 7px 0; border-bottom: 1px solid var(--rule);
}
.kb-row:last-child { border-bottom: none; }
.kb-name { font-family: var(--mono); font-size: 12.5px; color: var(--ink); }
.kb-count { font-family: var(--mono); font-size: 12.5px; color: var(--ink-faint); }

/* Sidebar widgets */
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
  border-radius: 0; border: 1px solid var(--rule); background: var(--bg);
}
[data-testid="stSidebar"] .stButton > button {
  width: 100%; border-radius: 0; border: none;
  background: var(--accent); color: #fff;
  font-weight: 700; font-size: 14px; letter-spacing: -.01em;
  padding: 11px 14px; transition: background .15s ease;
}
[data-testid="stSidebar"] .stButton > button:hover { background: #C22F25; color: #fff; }

/* ---------- Main header ---------- */
.head-bar {
  display: flex; justify-content: space-between; align-items: center;
  border-bottom: 1px solid var(--rule); padding-bottom: 12px; margin-bottom: 26px;
}
.head-title { font-size: 17px; font-weight: 700; letter-spacing: -.015em; }

/* View switch rendered as a segmented control */
[data-testid="stRadio"] > div { flex-direction: row; gap: 0; border: 1px solid var(--rule); width: fit-content; margin-left: auto; }
[data-testid="stRadio"] label {
  margin: 0 !important; padding: 6px 15px; border-right: 1px solid var(--rule);
  background: var(--bg); transition: background .12s ease;
}
[data-testid="stRadio"] label:last-child { border-right: none; }
[data-testid="stRadio"] label:hover { background: var(--bg-alt); }
[data-testid="stRadio"] label > div:first-child { display: none; }
[data-testid="stRadio"] label p { font-size: 12.5px !important; font-weight: 600; letter-spacing: -.005em; }
[data-testid="stRadio"] label:has(input:checked) { background: var(--ink); }
[data-testid="stRadio"] label:has(input:checked) p { color: #fff !important; }

/* Deploy button — disabled on purpose (belongs to LangGraph Studio, not this app) */
.deploy-slot .stButton > button {
  width: 100%; border-radius: 0;
  border: 1px solid var(--rule) !important; background: var(--bg) !important;
  color: var(--ink-faint) !important; font-size: 12.5px; font-weight: 600;
  padding: 6px 14px; cursor: not-allowed;
}
.deploy-slot .stButton > button:hover { background: var(--bg) !important; border-color: var(--rule) !important; }

/* ---------- Exchange ---------- */
.meta-line {
  display: flex; align-items: baseline; gap: 14px; margin-bottom: 6px;
}
.meta-time { font-family: var(--mono); font-size: 11px; color: var(--ink-faint); letter-spacing: 0; }
.question {
  font-size: 34px; font-weight: 800; line-height: 1.08;
  letter-spacing: -.03em; margin: 0 0 26px 0;
}
.trace-head {
  display: flex; justify-content: space-between; align-items: baseline;
  border-bottom: 1px solid var(--rule); padding-bottom: 8px; margin-bottom: 2px;
}
.trace-head .label { margin-bottom: 0; }

details.step { border-bottom: 1px solid var(--rule); }
details.step > summary {
  display: flex; align-items: baseline; gap: 14px;
  padding: 11px 2px; cursor: pointer; list-style: none;
}
details.step > summary::-webkit-details-marker { display: none; }
details.step > summary::before {
  content: "›"; color: var(--ink-faint); font-size: 15px;
  transition: transform .15s ease; display: inline-block; width: 10px;
}
details.step[open] > summary::before { transform: rotate(90deg); }
.step-num { font-family: var(--mono); font-size: 12px; color: var(--ink-faint); }
.step-label { font-size: 14px; flex: 1; }
.step-label code {
  font-family: var(--mono); font-size: 12.5px;
  background: var(--bg-alt); padding: 1px 5px; color: var(--ink);
}
.step-dur { font-family: var(--mono); font-size: 12px; color: var(--ink-faint); }
.step-body {
  padding: 2px 2px 14px 38px; font-size: 13.5px; color: var(--ink-soft);
  line-height: 1.55; white-space: pre-wrap; word-break: break-word;
  max-height: 300px; overflow-y: auto;
}

.answer-head { margin: 30px 0 0; }

/* ---------- Answer markdown ---------- */
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2 {
  font-size: 30px !important; font-weight: 800; line-height: 1.1;
  letter-spacing: -.03em; margin: 4px 0 16px; padding: 0;
}
[data-testid="stMarkdownContainer"] h3 {
  font-size: 17px !important; font-weight: 700; letter-spacing: -.015em; margin: 22px 0 8px;
}
[data-testid="stMarkdownContainer"] p { font-size: 15px; line-height: 1.62; color: var(--ink); }
[data-testid="stMarkdownContainer"] code {
  font-family: var(--mono); font-size: 12.5px;
  background: var(--bg-alt); padding: 1px 5px; color: var(--ink);
}
[data-testid="stMarkdownContainer"] ol { list-style: none; counter-reset: ed; padding-left: 0; }
[data-testid="stMarkdownContainer"] ol > li {
  counter-increment: ed; position: relative;
  padding: 14px 0 14px 52px; border-top: 1px solid var(--rule);
  font-size: 15px; line-height: 1.55;
}
[data-testid="stMarkdownContainer"] ol > li::before {
  content: counter(ed, decimal-leading-zero);
  position: absolute; left: 0; top: 13px;
  font-family: var(--mono); font-size: 15px; font-weight: 700; color: var(--accent);
}
[data-testid="stMarkdownContainer"] ul { padding-left: 18px; }
[data-testid="stMarkdownContainer"] ul > li { font-size: 15px; line-height: 1.6; margin: 4px 0; }

/* ---------- Input ---------- */
[data-testid="stChatInput"] {
  border-radius: 0; border: 1px solid var(--rule); background: var(--bg);
}
[data-testid="stChatInput"] textarea { font-size: 14.5px; }
[data-testid="stBottomBlockContainer"] { max-width: 900px; padding-bottom: 1rem; }

/* ---------- Empty state ---------- */
.hero-note {
  font-size: 15px; color: var(--ink-soft); line-height: 1.6;
  border-left: 2px solid var(--accent); padding-left: 14px; margin-top: 4px;
}
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# DATA HELPERS
# =============================================================================


@st.cache_data(show_spinner=False, ttl=90)
def list_assistants() -> List[Dict[str, Any]]:
    """Fetch available assistants from the server."""
    try:
        return CLIENT.assistants.search(limit=50)
    except httpx.ConnectError:
        st.markdown(
            '<div class="brand-kicker"><span class="chip"></span>ERROR DE CONEXIÓN</div>'
            '<h1 class="question">El servidor de LangGraph no responde</h1>'
            '<p class="hero-note">Arranca el agente antes de abrir esta interfaz:<br>'
            "<code>langgraph dev --allow-blocking</code></p>",
            unsafe_allow_html=True,
        )
        st.stop()


@st.cache_data(show_spinner=False)
def knowledge_sources() -> List[tuple]:
    """Real corpus counts, read from disk."""
    rows = []
    if KB_DIR.is_dir():
        rows.append(("company_llc_it_kb", len(list(KB_DIR.glob("*.md")))))
    if SKILLS_DIR.is_dir():
        skills = [d for d in SKILLS_DIR.iterdir() if (d / "SKILL.md").is_file()]
        rows.append(("skills", len(skills)))
    return rows


def fmt_seconds(value: float) -> str:
    return f"{value:.1f}".replace(".", ",") + " s"


# =============================================================================
# STATE
# =============================================================================

if "threads" not in st.session_state:
    st.session_state.threads: Dict[str, str] = {}
if "history" not in st.session_state:
    st.session_state.history: Dict[str, List[Dict[str, Any]]] = {}

ALL_ASSISTANTS = list_assistants()
if not ALL_ASSISTANTS:
    st.warning("No hay asistentes en el servidor. Crea uno primero.")
    st.stop()


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown(
        '<div class="brand-kicker"><span class="chip"></span>IT HELPDESK · RAG</div>'
        '<div class="brand-title">Agente de<br>conocimiento</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<span class="label">Asistente</span>', unsafe_allow_html=True)
    ASSISTANT = st.selectbox(
        "Asistente",
        ALL_ASSISTANTS,
        format_func=lambda a: a.get("name") or a["assistant_id"],
        label_visibility="collapsed",
    )
    ASSISTANT_ID = ASSISTANT["assistant_id"]

    if st.button("+  Nueva conversación", use_container_width=True):
        st.session_state.threads[ASSISTANT_ID] = None
        st.session_state.history[ASSISTANT_ID] = None

    if (
        ASSISTANT_ID not in st.session_state.threads
        or st.session_state.threads[ASSISTANT_ID] is None
    ):
        st.session_state.threads[ASSISTANT_ID] = CLIENT.threads.create()["thread_id"]
        st.session_state.history[ASSISTANT_ID] = []
    THREAD_ID = st.session_state.threads[ASSISTANT_ID]

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown(
        '<span class="label">Thread actual</span>'
        f'<div class="thread-box">{html.escape(THREAD_ID[:18])}</div>',
        unsafe_allow_html=True,
    )

    sources = knowledge_sources()
    if sources:
        st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
        rows = "".join(
            f'<div class="kb-row"><span class="kb-name">{html.escape(name)}</span>'
            f'<span class="kb-count">{count}</span></div>'
            for name, count in sources
        )
        st.markdown(
            f'<span class="label">Base de conocimiento</span>{rows}',
            unsafe_allow_html=True,
        )


# =============================================================================
# MAIN — HEADER
# =============================================================================

HISTORY = st.session_state.history.setdefault(ASSISTANT_ID, [])
conv_title = HISTORY[0]["question"] if HISTORY else "Nueva consulta"
if len(conv_title) > 58:
    conv_title = conv_title[:55].rstrip() + "…"

head_left, head_mid, head_right = st.columns([4, 3, 1], vertical_alignment="center")
with head_left:
    st.markdown(
        f'<div class="head-title">{html.escape(conv_title)}</div>',
        unsafe_allow_html=True,
    )
with head_mid:
    VIEW = st.radio(
        "Vista",
        ["Todo", "Pensando", "Respuesta"],
        horizontal=True,
        label_visibility="collapsed",
    )
with head_right:
    st.markdown('<div class="deploy-slot">', unsafe_allow_html=True)
    st.button(
        "↑  Deploy",
        disabled=True,
        use_container_width=True,
        help=(
            "Deshabilitado a propósito. Publicar es una función de LangGraph "
            "Platform (LangSmith), no de esta app: requiere cuenta y facturación "
            "propias. El agente corre localmente con `langgraph dev`."
        ),
    )
    st.markdown("</div>", unsafe_allow_html=True)
VIEW = VIEW or "Todo"
st.markdown('<div class="head-bar"></div>', unsafe_allow_html=True)


# =============================================================================
# MAIN — RENDERING
# =============================================================================


def render_steps(steps: List[Dict[str, Any]]) -> None:
    st.markdown(
        f'<div class="trace-head"><span class="label">Traza del agente · '
        f'{len(steps)} paso{"s" if len(steps) != 1 else ""}</span></div>',
        unsafe_allow_html=True,
    )
    blocks = []
    for index, step in enumerate(steps, 1):
        body = html.escape(step.get("body") or "").strip() or "Sin detalle."
        blocks.append(
            f'<details class="step"><summary>'
            f'<span class="step-num">{index:02d}</span>'
            f'<span class="step-label">{step["label"]}</span>'
            f'<span class="step-dur">{fmt_seconds(step["seconds"])}</span>'
            f'</summary><div class="step-body">{body}</div></details>'
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


def render_exchange(exchange: Dict[str, Any]) -> None:
    st.markdown(
        '<div class="meta-line"><span class="label label-accent">Consulta</span>'
        f'<span class="meta-time">{exchange["time"]}</span></div>'
        f'<h1 class="question">{html.escape(exchange["question"])}</h1>',
        unsafe_allow_html=True,
    )

    if exchange["steps"] and VIEW in ("Todo", "Pensando"):
        render_steps(exchange["steps"])

    if exchange.get("answer") and VIEW in ("Todo", "Respuesta"):
        st.markdown(
            '<div class="answer-head"><span class="label label-accent">Respuesta</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(exchange["answer"])

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)


for exchange in HISTORY:
    render_exchange(exchange)

if not HISTORY:
    st.markdown(
        '<div class="meta-line"><span class="label label-accent">Sin consultas</span></div>'
        '<h1 class="question">¿En qué puedo ayudarte?</h1>'
        '<p class="hero-note">Consulta la base de conocimiento interna de Company LLC, '
        "busca en la web cuando haga falta, o pide cargar una skill.<br>"
        "Las respuestas citan <code>[KB]</code> para la base interna y <code>[Web]</code> "
        "para resultados externos.</p>",
        unsafe_allow_html=True,
    )


# =============================================================================
# INPUT + STREAMING
# =============================================================================

USER_INPUT = st.chat_input("Pregunta sobre la documentación de IT…")

if USER_INPUT:
    exchange = {
        "question": USER_INPUT,
        "time": time.strftime("%H:%M"),
        "steps": [],
        "answer": "",
    }

    st.markdown(
        '<div class="meta-line"><span class="label label-accent">Consulta</span>'
        f'<span class="meta-time">{exchange["time"]}</span></div>'
        f'<h1 class="question">{html.escape(USER_INPUT)}</h1>',
        unsafe_allow_html=True,
    )

    status = st.empty()
    status.markdown(
        '<span class="label">Consultando al agente…</span>', unsafe_allow_html=True
    )

    last_mark = time.perf_counter()
    stream_mode = ["updates", "messages"] if STREAMING else ["updates", "values"]

    for msg in CLIENT.runs.stream(
        thread_id=THREAD_ID,
        assistant_id=ASSISTANT_ID,
        input={"messages": [{"role": "user", "content": USER_INPUT}]},
        stream_mode=stream_mode,
    ):
        event = msg.event.split("/")
        if "metadata" in event or not isinstance(msg.data, dict):
            continue

        if event[0] != "updates":
            continue

        now = time.perf_counter()

        for tool_call in (msg.data.get("tools") or {}).get("messages", []):
            name = tool_call.get("name", "herramienta")
            label = TOOL_LABELS.get(name, f"<code>{html.escape(name)}</code>")
            body = tool_call.get("content") or ""
            if name == "company_llc_it_knowledge_base":
                fragments = body.count("Source:") or body.count("\n\n") + 1
                label = f"{label} · {fragments} fragmentos"
            exchange["steps"].append(
                {"label": label, "body": body, "seconds": now - last_mark}
            )
            last_mark = now

        for agent_message in (msg.data.get("agent") or {}).get("messages", []):
            reasoning = (agent_message.get("additional_kwargs") or {}).get(
                "reasoning_content", ""
            )
            content = agent_message.get("content") or ""
            if "</think>" in content:
                reasoning = reasoning or content.split("</think>")[0].strip()
                content = content.split("</think>")[-1].strip()
            if reasoning:
                exchange["steps"].append(
                    {
                        "label": "Razonamiento",
                        "body": reasoning,
                        "seconds": now - last_mark,
                    }
                )
                last_mark = now
            if content:
                exchange["answer"] = content

    status.empty()

    if exchange["steps"] and VIEW in ("Todo", "Pensando"):
        render_steps(exchange["steps"])
    if exchange["answer"] and VIEW in ("Todo", "Respuesta"):
        st.markdown(
            '<div class="answer-head"><span class="label label-accent">Respuesta</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(exchange["answer"])
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    HISTORY.append(exchange)
