"""Generate the self-contained architecture diagrams used by README.md.

GitHub strips inline <svg> from markdown, so the diagrams ship as standalone .svg
files referenced as images. That means they cannot rely on page CSS: no custom
properties, no `currentColor`, no external fonts. Every color is written as an
explicit attribute, and each figure paints its own background so it stays legible
whatever the surrounding page does.

Two variants per figure (light/dark) let README.md pick one with <picture> and a
prefers-color-scheme <source>, which GitHub honors.

Regenerate:  python docs/diagrams/generate.py
"""

from pathlib import Path

OUT_DIR = Path(__file__).parent
MONO = "ui-monospace, SFMono-Regular, Consolas, Menlo, monospace"
PAD = 20

LIGHT = {
    "name": "light",
    "plate": "#FAFAF8",
    "paper": "#F0F1EC",
    "ink": "#161A16",
    "soft": "#4A5049",
    "faint": "#7C8279",
    "rule": "#C9CCC2",
    "accent": "#4F7C1B",
    "edge": "#A8492A",
}

DARK = {
    "name": "dark",
    "plate": "#1B1F1C",
    "paper": "#131614",
    "ink": "#E6E8E1",
    "soft": "#A8AEA3",
    "faint": "#767C72",
    "rule": "#333833",
    "accent": "#8FBF45",
    "edge": "#D97B4E",
}


# --------------------------------------------------------------------------
# element helpers
# --------------------------------------------------------------------------

def box(p, x, y, w, h, stroke=None):
    stroke = stroke or p["ink"]
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" '
        f'fill="{p["paper"]}" stroke="{stroke}" stroke-width="1.25"/>'
    )


def line(p, x1, y1, x2, y2, stroke=None, width=1.25, marker=None, dash=None):
    stroke = stroke or p["ink"]
    extra = f' marker-end="url(#{marker})"' if marker else ""
    extra += f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{stroke}" stroke-width="{width}" fill="none"{extra}/>'
    )


def path(p, d, stroke=None, width=1.25, dash=None):
    stroke = stroke or p["ink"]
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" stroke="{stroke}" stroke-width="{width}" fill="none"{extra}/>'


def circle(p, cx, cy, r, fill=None, stroke=None):
    if fill:
        return f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>'
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" '
        f'stroke="{stroke or p["ink"]}" stroke-width="1.25"/>'
    )


def text(s, x, y, size, fill, anchor=None, weight=None, ls=None):
    a = f' text-anchor="{anchor}"' if anchor else ""
    w = f' font-weight="{weight}"' if weight else ""
    l = f' letter-spacing="{ls}"' if ls else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}"{a}{w}{l}>{s}</text>'


# label styles, mirroring the artifact's type scale
def t_n(p, s, x, y, anchor="middle", fill=None):
    return text(s, x, y, 13, fill or p["ink"], anchor, 600)


def t_nm(p, s, x, y, anchor="middle", fill=None):
    return text(s, x, y, 11, fill or p["ink"], anchor, 600)


def t_s(p, s, x, y, anchor="middle"):
    return text(s, x, y, 10, p["faint"], anchor)


def t_e(p, s, x, y, anchor="middle"):
    return text(s, x, y, 11, p["soft"], anchor)


def t_z(p, s, x, y, anchor="middle", fill=None):
    return text(s, x, y, 9.5, fill or p["faint"], anchor, None, ".9")


def markers(p):
    """Arrowheads. One per color, since markers cannot inherit a stroke here."""
    out = []
    for name, color in (("a", p["ink"]), ("acc", p["accent"]), ("edg", p["edge"])):
        out.append(
            f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,1 L9,5 L0,9 z" fill="{color}"/></marker>'
        )
    return "<defs>" + "".join(out) + "</defs>"


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

def fig_graph(p):
    """The LangGraph structure: two nodes, one conditional edge, one cycle."""
    e = [
        circle(p, 56, 170, 11, fill=p["ink"]),
        t_s(p, "__start__", 56, 200),
        line(p, 72, 170, 160, 170, marker="a"),
        t_e(p, "message", 116, 159),

        box(p, 170, 138, 170, 64, stroke=p["accent"]),
        t_n(p, "agent", 255, 164),
        t_s(p, "ChatNVIDIA · nemotron", 255, 182),

        box(p, 520, 138, 170, 64),
        t_n(p, "tools", 605, 164),
        t_s(p, "4 tools", 605, 182),

        line(p, 340, 156, 515, 156, width=2, marker="a"),
        t_e(p, "if tool_calls present", 428, 145),

        line(p, 520, 190, 345, 190, width=2, marker="a"),
        t_e(p, "ToolMessage(s)", 432, 207),

        line(p, 255, 202, 255, 302, marker="a"),
        t_s(p, "conditional edge", 272, 230, anchor="start"),
        t_e(p, "if no tool_calls", 272, 252, anchor="start"),
        t_e(p, "final answer", 272, 268, anchor="start"),

        circle(p, 255, 318, 11),
        circle(p, 255, 318, 6, fill=p["ink"]),
        t_s(p, "__end__", 255, 348),
    ]
    return 860, 380, e


def fig_tools(p):
    """Where each of the four tools actually lands, and which cross the boundary."""
    e = [
        t_z(p, "IN PROCESS · PYTHON", 245, 22),
        t_z(p, "OUTSIDE THE PROCESS", 690, 22),
        line(p, 478, 34, 478, 420, stroke=p["rule"], width=1, dash="4 5"),

        box(p, 16, 195, 104, 56),
        t_n(p, "tools", 68, 228),

        line(p, 122, 215, 146, 86, marker="a"),
        line(p, 122, 219, 146, 180, marker="a"),
        line(p, 122, 228, 146, 280, marker="a"),
        line(p, 122, 233, 146, 373, marker="a"),

        box(p, 150, 54, 222, 52),
        t_nm(p, "company_llc_it_knowledge_base", 261, 78),
        t_s(p, "retriever tool", 261, 94),

        box(p, 150, 154, 222, 52),
        t_nm(p, "web_search", 261, 178),
        t_s(p, "async · MultiServerMCPClient", 261, 194),

        box(p, 150, 254, 222, 52),
        t_nm(p, "get_skill", 261, 284),

        box(p, 150, 349, 222, 52),
        t_nm(p, "list_available_skills", 261, 379),

        box(p, 400, 60, 66, 40),
        t_s(p, "FAISS", 433, 84),
        line(p, 374, 80, 396, 80, marker="a"),

        line(p, 468, 80, 504, 80, stroke=p["accent"], marker="acc"),
        t_z(p, "HTTPS", 486, 70, fill=p["accent"]),
        box(p, 508, 54, 292, 52, stroke=p["accent"]),
        t_nm(p, "NVIDIA API", 654, 78, fill=p["accent"]),
        t_s(p, "query embed · rerank", 654, 94),

        line(p, 374, 180, 504, 180, stroke=p["edge"], marker="edg"),
        t_z(p, "STDIO", 440, 170, fill=p["edge"]),
        box(p, 508, 154, 192, 52, stroke=p["edge"]),
        t_nm(p, "npx mcp-remote", 604, 178, fill=p["edge"]),
        t_s(p, "subprocess", 604, 194),
        line(p, 702, 180, 720, 180, stroke=p["edge"], marker="edg"),
        box(p, 724, 154, 142, 52, stroke=p["edge"]),
        t_nm(p, "mcp.tavily.com", 795, 178, fill=p["edge"]),
        t_s(p, "hosted MCP", 795, 194),

        line(p, 374, 280, 504, 292, marker="a"),
        line(p, 374, 375, 504, 352, marker="a"),
        box(p, 508, 254, 358, 148),
        t_nm(p, "skills/", 687, 284),
        t_s(p, "code_review/SKILL.md", 687, 312),
        t_s(p, "technical_writing/SKILL.md", 687, 332),
        t_z(p, "DISK READ · NO CACHE", 687, 372),
    ]
    return 880, 440, e


def fig_retrieval(p):
    """Box width tracks volume: splitting widens, the two stages narrow."""
    e = [
        box(p, 14, 80, 116, 140),
        t_nm(p, "12 documents", 72, 144),
        t_s(p, "markdown", 72, 162),

        line(p, 134, 150, 164, 150, marker="a"),
        t_z(p, "SPLIT", 149, 138),

        box(p, 168, 62, 110, 176),
        t_nm(p, "chunks", 223, 144),
        t_s(p, "800 / 120", 223, 162),

        line(p, 282, 150, 312, 150, stroke=p["accent"], marker="acc"),
        t_z(p, "EMBED", 297, 138, fill=p["accent"]),

        box(p, 316, 62, 110, 176),
        t_nm(p, "FAISS", 371, 144),
        t_s(p, "in memory", 371, 162),

        line(p, 430, 150, 462, 150, marker="a"),
        t_z(p, "SIM.", 446, 138),

        box(p, 466, 114, 90, 72),
        t_nm(p, "k = 6", 511, 146),
        t_s(p, "candidates", 511, 164),

        line(p, 560, 150, 592, 150, stroke=p["accent"], marker="acc"),

        box(p, 596, 124, 110, 52, stroke=p["accent"]),
        text("NVIDIARerank", 651, 146, 10, p["accent"], "middle"),
        t_s(p, "reorders", 651, 163),

        line(p, 710, 150, 742, 150, marker="a"),

        box(p, 746, 124, 120, 52),
        t_nm(p, "context", 806, 146),
        t_s(p, "to the LLM", 806, 163),

        path(p, "M14,262 L14,272 L426,272 L426,262", stroke=p["rule"], width=1, dash="4 5"),
        t_z(p, "ONCE, AT MODULE IMPORT", 220, 292),

        path(p, "M466,262 L466,272 L866,272 L866,262", stroke=p["rule"], width=1, dash="4 5"),
        t_z(p, "ON EVERY QUERY", 666, 292),
    ]
    return 880, 330, e


def fig_topology(p):
    """Three processes, two ports, one place the keys live."""
    e = [
        box(p, 14, 66, 150, 68),
        t_nm(p, "browser", 89, 96),
        t_s(p, "localhost:8501", 89, 114),

        line(p, 168, 100, 208, 100, marker="a"),

        box(p, 212, 66, 218, 68),
        t_nm(p, "simple_client.py", 321, 96),
        t_s(p, "streamlit · no keys", 321, 114),

        line(p, 434, 100, 470, 100, marker="a"),
        t_z(p, "HTTP", 452, 88),
        t_e(p, "langgraph_sdk", 452, 146),

        box(p, 474, 66, 218, 68),
        t_nm(p, "langgraph dev", 583, 96),
        t_s(p, "127.0.0.1:2024", 583, 114),

        line(p, 696, 100, 730, 100, marker="a"),

        box(p, 734, 66, 132, 68, stroke=p["accent"]),
        t_nm(p, "AGENT", 800, 96, fill=p["accent"]),
        t_s(p, "rag_agent.py", 800, 114),

        line(p, 583, 196, 583, 140, marker="a"),
        box(p, 474, 198, 218, 42),
        t_s(p, "secrets.env", 583, 216),
        t_z(p, "NVIDIA_API_KEY · TAVILY_API_KEY", 583, 232),
    ]
    return 880, 250, e


# (figure, alt text, crop). The crop is the drawn content's bounding box in the
# figure's own coordinates; it trims the dead margins the layout coordinates leave
# behind so each plate sits evenly inside its frame.
FIGURES = {
    "graph": (fig_graph, "LangGraph structure: two nodes, agent and tools, joined by a "
                         "conditional edge that loops while the model emits tool_calls.",
              (20, 128, 700, 356)),
    "tools": (fig_tools, "The four tools and the process boundary two of them cross: "
                         "FAISS and the NVIDIA API, an npx mcp-remote subprocess talking "
                         "to mcp.tavily.com, and skill files read from disk.",
              (6, 6, 876, 424)),
    "retrieval": (fig_retrieval, "Two-stage retrieval: 12 documents are split, embedded "
                                 "and indexed once at import; every query pulls k=6 "
                                 "candidates from FAISS and reranks them before the LLM.",
                  (4, 48, 876, 302)),
    "topology": (fig_topology, "Runtime topology: browser to Streamlit on 8501, Streamlit "
                               "to langgraph dev on 2024, which loads secrets.env before "
                               "importing the agent.",
                 (4, 48, 876, 248)),
}


def render(fig_fn, palette, title, crop):
    w, h, elements = fig_fn(palette)
    x0, y0, x1, y1 = crop
    vw, vh = (x1 - x0) + PAD * 2, (y1 - y0) + PAD * 2
    body = "\n  ".join(elements)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vw} {vh}" '
        f'width="{vw}" height="{vh}" font-family="{MONO}" role="img" '
        f'aria-label="{title}">\n'
        f'  <title>{title}</title>\n'
        f'  <rect width="{vw}" height="{vh}" fill="{palette["plate"]}"/>\n'
        f'  <rect x="0.5" y="0.5" width="{vw - 1}" height="{vh - 1}" fill="none" '
        f'stroke="{palette["rule"]}" stroke-width="1"/>\n'
        f'  {markers(palette)}\n'
        f'  <g transform="translate({PAD - x0},{PAD - y0})">\n'
        f'  {body}\n'
        f'  </g>\n'
        f'</svg>\n'
    )


def main():
    for name, (fn, title, crop) in FIGURES.items():
        for palette in (LIGHT, DARK):
            svg = render(fn, palette, title, crop)
            out = OUT_DIR / f"{name}-{palette['name']}.svg"
            out.write_text(svg, encoding="utf-8")
            print(f"wrote {out.relative_to(OUT_DIR.parent.parent)} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
