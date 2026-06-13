"""
Agentic RAG Engine — Professional UI
Modern AI assistant: sidebar nav, chat panel, right insights panel, analytics.
"""
from __future__ import annotations

import datetime
import os
import sys
import time
import uuid

import streamlit as st
from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
load_dotenv(os.path.join(ROOT_DIR, ".env"))

from src.graph.workflow import AgenticRAGEngine
from src.ingest import extract_text, chunk_text

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  DESIGN SYSTEM CSS
# ─────────────────────────────────────────────────────────────────────────────
DARK = {
    "bg": "#09090f", "surface": "#111118", "surface2": "#16161f",
    "border": "#1e1e2e", "border2": "#2a2a3d", "text": "#e2e8f0",
    "muted": "#64748b", "subtle": "#94a3b8",
    "user_bg": "#1e1b4b", "user_bdr": "#4338ca",
}
LIGHT = {
    "bg": "#f8fafc", "surface": "#ffffff", "surface2": "#f1f5f9",
    "border": "#e2e8f0", "border2": "#cbd5e1", "text": "#0f172a",
    "muted": "#64748b", "subtle": "#475569",
    "user_bg": "#ede9fe", "user_bdr": "#7c3aed",
}

def _inject_css(dark: bool) -> None:
    t = DARK if dark else LIGHT
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Base ─── */
html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, sans-serif !important;
    background: {t['bg']} !important;
    color: {t['text']} !important;
}}
.main {{ background: {t['bg']} !important; }}
.block-container {{ padding: 1rem 1.5rem 3rem !important; max-width: 100% !important; }}

/* Hide ONLY Streamlit branding — keep sidebar toggle untouched */
#MainMenu {{ visibility: hidden !important; }}
footer   {{ visibility: hidden !important; }}
[data-testid="stDecoration"]       {{ display: none !important; }}
[data-testid="stAppDeployButton"]  {{ display: none !important; }}

/* Keep the top header bar but make it blend in */
header[data-testid="stHeader"] {{
    background: {t['bg']} !important;
    border-bottom: 1px solid {t['border']} !important;
    height: 2.75rem !important;
}}

/* Style the sidebar open/close toggle — covers both expanded and collapsed states */
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{
    visibility: visible !important;
    display: flex !important;
    opacity: 1 !important;
    background: {t['surface']} !important;
    border: 1px solid {t['border2']} !important;
    border-radius: 0 8px 8px 0 !important;
    box-shadow: 3px 0 10px rgba(0,0,0,0.2) !important;
    z-index: 9999 !important;
    top: 50% !important;
    position: fixed !important;
    left: 0 !important;
    padding: 0.5rem 0.4rem !important;
    cursor: pointer !important;
    transition: background 0.15s, border-color 0.15s !important;
}}
[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="collapsedControl"]:hover {{
    background: {t['surface2']} !important;
    border-color: #6366f1 !important;
}}
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg {{
    fill: {t['text']} !important;
    stroke: {t['text']} !important;
}}

/* ── Scrollbar ─── */
::-webkit-scrollbar {{ width: 5px; }}
::-webkit-scrollbar-track {{ background: {t['surface']}; }}
::-webkit-scrollbar-thumb {{ background: {t['border2']}; border-radius: 3px; }}

/* ── Sidebar ─── */
[data-testid="stSidebar"] {{
    background: {t['surface']} !important;
    border-right: 1px solid {t['border']} !important;
}}
[data-testid="stSidebar"] * {{ color: {t['text']} !important; }}
section[data-testid="stSidebar"] [data-testid="stButton"] button {{
    width: 100%;
    text-align: left;
    background: transparent;
    border: none;
    border-radius: 8px;
    color: {t['muted']} !important;
    font-size: 0.875rem;
    font-weight: 500;
    padding: 0.5rem 0.75rem;
    transition: all 0.15s;
}}
section[data-testid="stSidebar"] [data-testid="stButton"] button:hover {{
    background: {t['surface2']} !important;
    color: {t['text']} !important;
}}

/* ── Main buttons ─── */
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
    box-shadow: 0 2px 10px rgba(99,102,241,0.35) !important;
}}
.stButton > button[kind="primary"]:hover {{
    transform: translateY(-1px) !important;
    box-shadow: 0 5px 18px rgba(99,102,241,0.5) !important;
}}
.stButton > button[kind="secondary"] {{
    background: transparent !important;
    border: 1px solid {t['border2']} !important;
    border-radius: 8px !important;
    color: {t['muted']} !important;
    font-size: 0.82rem !important;
}}
.stButton > button[kind="secondary"]:hover {{
    background: {t['surface2']} !important;
    color: {t['text']} !important;
    border-color: {t['muted']} !important;
}}

/* ── Cards ─── */
.card {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 12px; padding: 1.25rem; margin-bottom: 0.75rem;
    transition: border-color 0.2s, box-shadow 0.2s;
}}
.card:hover {{ border-color: #6366f1; box-shadow: 0 0 0 1px rgba(99,102,241,0.2); }}
.card-sm {{
    background: {t['surface2']}; border: 1px solid {t['border']};
    border-radius: 8px; padding: 0.65rem 0.9rem; margin-bottom: 0.4rem;
}}

/* ── Feature cards ─── */
.feat-card {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 14px; padding: 1.5rem; text-align: center;
    transition: all 0.2s; height: 100%;
}}
.feat-card:hover {{
    border-color: #6366f1; transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(99,102,241,0.18);
}}

/* ── Chat bubbles ─── */
.msg-user {{
    display: flex; justify-content: flex-end;
    margin: 0.6rem 0; animation: fadeUp 0.2s ease;
}}
.msg-user-bubble {{
    background: {t['user_bg']}; border: 1px solid {t['user_bdr']};
    border-radius: 18px 18px 4px 18px;
    padding: 0.75rem 1rem; max-width: 72%;
    font-size: 0.9rem; line-height: 1.6; color: {t['text']};
}}
.msg-asst {{
    display: flex; gap: 0.65rem;
    margin: 0.6rem 0; animation: fadeUp 0.2s ease;
}}
.msg-avatar {{
    width: 30px; height: 30px; flex-shrink: 0; margin-top: 2px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    border-radius: 50%; display: flex; align-items: center;
    justify-content: center; font-size: 0.8rem;
}}
.msg-asst-bubble {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 4px 18px 18px 18px;
    padding: 0.8rem 1rem; font-size: 0.9rem;
    line-height: 1.7; color: {t['text']}; flex: 1; min-width: 0;
}}
.msg-meta {{
    font-size: 0.7rem; color: {t['muted']}; margin-top: 0.3rem;
    display: flex; gap: 0.6rem; align-items: center;
}}
@keyframes fadeUp {{
    from {{ opacity: 0; transform: translateY(6px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}

/* ── Score bars ─── */
.score-row {{
    display: flex; align-items: center; gap: 0.65rem; margin-bottom: 0.45rem;
}}
.score-label {{ font-size: 0.77rem; color: {t['muted']}; width: 110px; flex-shrink: 0; }}
.score-track {{ flex: 1; height: 5px; background: {t['surface2']}; border-radius: 3px; overflow: hidden; }}
.score-fill  {{ height: 100%; border-radius: 3px; transition: width 0.5s; }}
.score-val   {{ font-size: 0.73rem; font-weight: 700; width: 34px; text-align: right; flex-shrink: 0; }}

/* ── Workflow nodes ─── */
.wf-node {{
    display: flex; align-items: center; gap: 0.55rem;
    padding: 0.45rem 0.7rem; border-radius: 7px;
    margin-bottom: 0.25rem; font-size: 0.78rem; font-weight: 500;
    border: 1px solid {t['border']}; background: {t['surface']};
    color: {t['muted']}; transition: all 0.25s;
}}
.wf-done  {{ border-color:rgba(16,185,129,0.35); background:rgba(16,185,129,0.06); color:#10b981; }}
.wf-conn  {{ width:1px; height:12px; background:{t['border2']}; margin:0 auto 0 15px; }}

/* ── Badges ─── */
.badge {{ display:inline-flex; align-items:center; gap:0.25rem;
    border-radius:20px; padding:0.18rem 0.6rem;
    font-size:0.73rem; font-weight:600; }}
.badge-high   {{ background:rgba(16,185,129,0.1);  color:#10b981; border:1px solid rgba(16,185,129,0.3); }}
.badge-medium {{ background:rgba(245,158,11,0.1);  color:#f59e0b; border:1px solid rgba(245,158,11,0.3); }}
.badge-low    {{ background:rgba(239,68,68,0.1);   color:#ef4444; border:1px solid rgba(239,68,68,0.3); }}

/* ── Citations ─── */
.cit {{
    display:inline-flex; align-items:center; gap:0.25rem;
    background:{t['surface2']}; border:1px solid {t['border2']};
    border-radius:5px; padding:0.15rem 0.5rem; font-size:0.73rem;
    color:{t['subtle']}; margin:0.1rem; cursor:default;
}}
.cit-web {{ border-color:#0ea5e9; color:#0ea5e9; }}
.cit-pdf {{ border-color:#f59e0b; color:#f59e0b; }}
.cit-sql {{ border-color:#10b981; color:#10b981; }}

/* ── Status dot ─── */
.dot {{ display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:4px; }}
.dot-on  {{ background:#10b981; box-shadow:0 0 5px rgba(16,185,129,0.5); }}
.dot-off {{ background:#64748b; }}

/* ── Misc ─── */
.section-lbl {{
    font-size:0.68rem; font-weight:700; color:{t['muted']};
    text-transform:uppercase; letter-spacing:0.09em;
    margin:0.9rem 0 0.4rem; padding:0 0.1rem;
}}
.hr {{ border:none; border-top:1px solid {t['border']}; margin:0.6rem 0; }}

/* ── Hero ─── */
.hero {{ text-align:center; padding:3.5rem 1rem 2.5rem; }}
.hero-badge {{
    display:inline-flex; align-items:center; gap:0.35rem;
    background:rgba(99,102,241,0.1); border:1px solid rgba(99,102,241,0.25);
    border-radius:20px; padding:0.28rem 0.85rem; font-size:0.77rem;
    color:#818cf8; font-weight:600; margin-bottom:1.25rem; letter-spacing:0.03em;
}}
.hero-title {{
    font-size:clamp(2rem,4.5vw,3rem); font-weight:800;
    line-height:1.15; margin-bottom:0.9rem; letter-spacing:-0.02em;
    color:{t['text']};
}}
.grad {{ background:linear-gradient(135deg,#6366f1,#8b5cf6,#06b6d4);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text; }}
.hero-sub {{
    font-size:1rem; color:{t['muted']}; max-width:520px;
    margin:0 auto 2rem; line-height:1.7;
}}

/* ── Insight panel ─── */
.insight-panel {{
    background:{t['surface']}; border:1px solid {t['border']};
    border-radius:12px; padding:0.9rem; position:sticky; top:0.5rem;
}}
.insight-title {{
    font-size:0.7rem; font-weight:700; color:{t['muted']};
    text-transform:uppercase; letter-spacing:0.09em; margin-bottom:0.7rem;
}}

/* ── Upload ─── */
[data-testid="stFileUploader"] {{
    background:{t['surface2']} !important;
    border:2px dashed {t['border2']} !important;
    border-radius:12px !important;
}}
[data-testid="stFileUploader"]:hover {{ border-color:#6366f1 !important; }}

/* ── Chat input ─── */
[data-testid="stChatInput"] {{
    background:{t['surface']} !important; border:1px solid {t['border2']} !important;
    border-radius:12px !important;
}}
[data-testid="stChatInput"]:focus-within {{
    border-color:#6366f1 !important; box-shadow:0 0 0 3px rgba(99,102,241,0.12) !important;
}}
[data-testid="stChatInput"] textarea {{ background:transparent !important; color:{t['text']} !important; }}

/* ── Expander ─── */
[data-testid="stExpander"] {{
    background:{t['surface']} !important; border:1px solid {t['border']} !important;
    border-radius:9px !important;
}}

/* ── Metrics ─── */
[data-testid="stMetric"] {{
    background:{t['surface']}; border:1px solid {t['border']};
    border-radius:9px; padding:0.7rem 0.9rem !important;
}}
[data-testid="stMetricLabel"] {{ color:{t['muted']} !important; font-size:0.73rem !important; }}
[data-testid="stMetricValue"] {{ color:{t['text']} !important; font-weight:700 !important; }}

/* ── Progress ─── */
[data-testid="stProgressBar"] > div > div {{
    background:linear-gradient(90deg,#6366f1,#8b5cf6) !important;
}}

/* ── Selectbox / multiselect ─── */
[data-testid="stSelectbox"] > div, [data-testid="stMultiSelect"] > div {{
    background:{t['surface']} !important; border-color:{t['border2']} !important;
}}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
def _load_docs_from_chroma(engine) -> list[dict]:
    """
    Read what is actually stored in ChromaDB and build the docs_meta list.
    This ensures the Documents tab shows previously-indexed files even after
    a Streamlit restart — ChromaDB persists to disk, session state does not.
    """
    try:
        col = engine.nodes.vector_retriever._collection
        if col is None:
            return []

        result = col.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []

        # Group by source filename and count chunks
        from collections import defaultdict
        groups: dict[str, int] = defaultdict(int)
        for meta in metadatas:
            src = (meta or {}).get("source", "unknown")
            groups[src] += 1

        docs_meta = []
        for src, chunk_count in groups.items():
            ext = src.rsplit(".", 1)[-1].upper() if "." in src else "?"
            docs_meta.append({
                "name":   src,
                "size":   "—",          # size not stored in ChromaDB metadata
                "date":   "persisted",  # previously indexed
                "chunks": chunk_count,
                "type":   ext,
            })
        return docs_meta
    except Exception:
        return []


def _init():
    if "engine" not in st.session_state:
        st.session_state.engine = AgenticRAGEngine()
    if "dark" not in st.session_state:
        st.session_state.dark = True
    if "page" not in st.session_state:
        st.session_state.page = "home"   # home | chat | documents | analytics | settings
    if "chats" not in st.session_state:
        st.session_state.chats = []
    if "active" not in st.session_state:
        st.session_state.active = None
    if "docs_meta" not in st.session_state:
        st.session_state.docs_meta = _load_docs_from_chroma(st.session_state.engine)
    if "metrics" not in st.session_state:
        st.session_state.metrics = []
    if "last" not in st.session_state:
        st.session_state.last = None
    if "sources" not in st.session_state:
        st.session_state.sources = ["vector", "web", "sql"]
    if "max_iter" not in st.session_state:
        st.session_state.max_iter = 3


def _ts() -> str:
    return datetime.datetime.now().strftime("%H:%M")


def _new_chat() -> dict:
    c = {"id": str(uuid.uuid4())[:8], "title": "New Chat", "msgs": [], "created": _ts()}
    st.session_state.chats.append(c)
    st.session_state.active = c["id"]
    st.session_state.page = "chat"
    st.session_state.last = None
    return c


def _get_chat(cid: str | None = None) -> dict | None:
    cid = cid or st.session_state.active
    for c in st.session_state.chats:
        if c["id"] == cid:
            return c
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _badge(conf: float) -> str:
    if conf >= 0.75:
        return f'<span class="badge badge-high">🟢 {conf:.0%}</span>'
    if conf >= 0.50:
        return f'<span class="badge badge-medium">🟡 {conf:.0%}</span>'
    return f'<span class="badge badge-low">🔴 {conf:.0%}</span>'


def _bar(label: str, val: float) -> str:
    p = int(val * 100)
    c = "#10b981" if val >= 0.7 else "#f59e0b" if val >= 0.5 else "#ef4444"
    return (f'<div class="score-row"><span class="score-label">{label}</span>'
            f'<div class="score-track"><div class="score-fill" style="width:{p}%;background:{c};"></div></div>'
            f'<span class="score-val" style="color:{c};">{p}%</span></div>')


def _src_icon(s: str) -> str:
    if s.startswith("http"):   return "🌐"
    if "pdf" in s.lower():     return "📄"
    if s.startswith("sqlite"): return "🗄️"
    return "📁"


def _cit(src: str) -> str:
    icon = _src_icon(src)
    cls  = "cit-web" if src.startswith("http") else "cit-pdf" if "pdf" in src else "cit-sql" if "sqlite" in src else ""
    short = src[:44] + "…" if len(src) > 44 else src
    return f'<span class="cit {cls}">{icon} {short}</span>'


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
def _sidebar():
    engine = st.session_state.engine
    llm    = engine.nodes.llm
    dark   = st.session_state.dark

    with st.sidebar:
        # ── Logo ─────────────────────────────────────────────────
        st.markdown(f"""
        <div style="padding:1.1rem 0.8rem 0.4rem;display:flex;align-items:center;gap:0.6rem;">
            <div style="width:34px;height:34px;background:linear-gradient(135deg,#6366f1,#8b5cf6);
                border-radius:9px;display:flex;align-items:center;justify-content:center;font-size:1rem;flex-shrink:0;">🧠</div>
            <div>
                <div style="font-weight:800;font-size:0.95rem;letter-spacing:-0.01em;">Agentic RAG</div>
                <div style="font-size:0.67rem;opacity:0.45;">{llm.provider.upper() if llm.available else 'OFFLINE'} · {llm.model[:20]}</div>
            </div>
            <div style="margin-left:auto;">
        """, unsafe_allow_html=True)

        # Theme toggle (inline with logo)
        if st.button("🌙" if dark else "☀️", key="theme_btn", help="Toggle theme"):
            st.session_state.dark = not dark
            st.rerun()

        st.markdown("</div></div>", unsafe_allow_html=True)
        st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

        # ── New Chat ──────────────────────────────────────────────
        if st.button("＋  New Chat", key="sb_new_chat", use_container_width=True, type="primary"):
            _new_chat()
            st.rerun()

        st.markdown('<div class="section-lbl">Navigation</div>', unsafe_allow_html=True)

        # ── Nav items ─────────────────────────────────────────────
        nav = [("home","🏠","Home"), ("chat","💬","Chat"),
               ("documents","📁","Documents"), ("analytics","📊","Analytics"), ("settings","⚙️","Settings")]

        for pid, icon, label in nav:
            active_marker = "▸ " if st.session_state.page == pid else ""
            if st.button(f"{active_marker}{icon}  {label}", key=f"nav_{pid}", use_container_width=True):
                if pid == "chat":
                    # Go to existing chat or create one
                    if not st.session_state.chats:
                        _new_chat()
                    else:
                        st.session_state.page = "chat"
                        if not st.session_state.active:
                            st.session_state.active = st.session_state.chats[-1]["id"]
                else:
                    st.session_state.page = pid
                st.rerun()

        # ── Recent chats ──────────────────────────────────────────
        chats_with_msgs = [c for c in st.session_state.chats if c["msgs"]]
        if chats_with_msgs:
            st.markdown('<div class="section-lbl">Recent Chats</div>', unsafe_allow_html=True)
            for chat in reversed(chats_with_msgs[-5:]):
                label = ("▸ " if chat["id"] == st.session_state.active else "") + chat["title"][:26]
                if st.button(label, key=f"sel_{chat['id']}", use_container_width=True):
                    st.session_state.active = chat["id"]
                    st.session_state.page   = "chat"
                    st.session_state.last   = None
                    st.rerun()

        # ── Status ────────────────────────────────────────────────
        st.markdown('<div class="hr" style="margin-top:auto;"></div>', unsafe_allow_html=True)
        ndocs   = len(st.session_state.docs_meta)
        nchunks = sum(d.get("chunks", 0) for d in st.session_state.docs_meta)
        web_ok  = engine.nodes.web_retriever.available

        st.markdown(f"""
        <div style="font-size:0.77rem;padding:0 0.2rem 0.8rem;line-height:2;">
            <div><span class="dot {'dot-on' if llm.available else 'dot-off'}"></span>LLM <span style="opacity:0.45;">{llm.provider.upper()}</span></div>
            <div><span class="dot {'dot-on' if web_ok else 'dot-off'}"></span>Web Search <span style="opacity:0.45;">{'On' if web_ok else 'Off'}</span></div>
            <div><span class="dot dot-on"></span>Vector DB <span style="opacity:0.45;">{ndocs} docs · {nchunks} chunks</span></div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  HOME PAGE
# ─────────────────────────────────────────────────────────────────────────────
def _page_home():
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">⚡ LangGraph · Multi-Source · Agentic Pipeline</div>
        <div class="hero-title">Agentic RAG<br><span class="grad">Engine</span></div>
        <div class="hero-sub">
            Intelligent Retrieval-Augmented Generation with autonomous query decomposition,
            parallel retrieval, hybrid evaluation, and grounded citations.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Feature cards
    cols = st.columns(4, gap="medium")
    cards = [
        ("📤", "Upload Documents",  "Index PDFs, TXT, and Markdown into the vector knowledge base with smart chunking."),
        ("💬", "Ask Questions",     "Multi-source retrieval across vector DB, web, and structured SQL data in parallel."),
        ("🔍", "Analyze Sources",   "See exactly which documents grounded each claim with citation markers [1][2]."),
        ("📊", "View Analytics",    "Track confidence, latency, source usage, and evaluation scores across all queries."),
    ]
    for col, (icon, title, desc) in zip(cols, cards):
        with col:
            st.markdown(f"""
            <div class="feat-card">
                <div style="font-size:2rem;margin-bottom:0.6rem;">{icon}</div>
                <div style="font-size:0.95rem;font-weight:700;margin-bottom:0.4rem;">{title}</div>
                <div style="font-size:0.8rem;opacity:0.55;line-height:1.6;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem;'></div>", unsafe_allow_html=True)

    # CTA
    _, c, _ = st.columns([1.5, 1, 1.5])
    with c:
        if st.button("🚀  Start Chatting", key="home_cta", type="primary", use_container_width=True):
            _new_chat()
            st.rerun()

    # Pipeline
    st.markdown("<div style='height:2.5rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div style="text-align:center;font-size:0.7rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;opacity:0.35;margin-bottom:1.25rem;">6-Stage Agentic Pipeline</div>', unsafe_allow_html=True)
    pcols = st.columns(6, gap="small")
    steps = [
        ("🔎", "Analyzer",   "Classifies query type & optimizes"),
        ("✂️", "Decomposer", "Splits complex questions"),
        ("📡", "Retriever",  "Parallel vector + web + SQL"),
        ("⚖️", "Evaluator",  "Hybrid scoring & re-query"),
        ("✍️", "Generator",  "Grounded answer with citations"),
        ("🔬", "Fact Check", "Validates claims vs evidence"),
    ]
    for col, (icon, title, desc) in zip(pcols, steps):
        with col:
            st.markdown(f"""
            <div style="text-align:center;padding:0.75rem 0.25rem;">
                <div style="font-size:1.4rem;margin-bottom:0.35rem;">{icon}</div>
                <div style="font-size:0.77rem;font-weight:700;margin-bottom:0.2rem;">{title}</div>
                <div style="font-size:0.68rem;opacity:0.45;line-height:1.5;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  RIGHT PANEL
# ─────────────────────────────────────────────────────────────────────────────
def _right_panel(state: dict | None):
    st.markdown('<div class="insight-panel">', unsafe_allow_html=True)
    st.markdown('<div class="insight-title">⚡ Agent Insights</div>', unsafe_allow_html=True)

    if not state:
        st.markdown('<div style="font-size:0.8rem;opacity:0.35;text-align:center;padding:2rem 0;">Results appear here after each query</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        return

    conf    = float(state.get("confidence", 0) or 0)
    ev      = state.get("evaluation", {})
    sources = state.get("sources", [])
    iters   = int(state.get("iteration_count", 0))
    lat     = state.get("latency", 0)
    trace   = state.get("retrieval_trace", [])

    # Confidence ring (text-based)
    cc = "#10b981" if conf >= 0.75 else "#f59e0b" if conf >= 0.50 else "#ef4444"
    st.markdown(f"""
    <div style="text-align:center;padding:0.75rem;margin-bottom:0.6rem;
        background:rgba(99,102,241,0.06);border-radius:10px;border:1px solid rgba(99,102,241,0.12);">
        <div style="font-size:1.9rem;font-weight:800;color:{cc};">{conf:.0%}</div>
        <div style="font-size:0.67rem;opacity:0.45;margin-top:0.1rem;">CONFIDENCE</div>
    </div>
    """, unsafe_allow_html=True)

    # Stats
    st.markdown(f"""
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.4rem;margin-bottom:0.6rem;">
        <div style="background:rgba(99,102,241,0.06);border:1px solid rgba(99,102,241,0.12);
            border-radius:8px;padding:0.5rem;text-align:center;">
            <div style="font-size:1.1rem;font-weight:800;">{iters}</div>
            <div style="font-size:0.65rem;opacity:0.45;">ITERATIONS</div>
        </div>
        <div style="background:rgba(99,102,241,0.06);border:1px solid rgba(99,102,241,0.12);
            border-radius:8px;padding:0.5rem;text-align:center;">
            <div style="font-size:1.1rem;font-weight:800;">{lat:.1f}s</div>
            <div style="font-size:0.65rem;opacity:0.45;">LATENCY</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Sources
    if sources:
        st.markdown('<div class="section-lbl">Sources Used</div>', unsafe_allow_html=True)
        icons = {"vector": "🔮", "web": "🌐", "sql": "🗄️"}
        chips = " ".join(f'<span class="cit">{icons.get(s,"📁")} {s}</span>' for s in sources)
        st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)
        st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

    # Workflow
    st.markdown('<div class="section-lbl">Workflow</div>', unsafe_allow_html=True)
    executed = {e["node"] for e in trace}
    nodes = [
        ("QUERY_ANALYZER", "🔎", "Analyzer"),
        ("DECOMPOSER",     "✂️", "Decomposer"),
        ("RETRIEVER",      "📡", "Retriever"),
        ("EVALUATOR",      "⚖️", "Evaluator"),
        ("GENERATOR",      "✍️", "Generator"),
        ("FACT_CHECKER",   "🔬", "Fact Check"),
    ]
    for nid, icon, lbl in nodes:
        done = nid in executed
        cls  = "wf-done" if done else ""
        mark = "✓" if done else "○"
        st.markdown(f'<div class="wf-node {cls}"><span>{mark}</span>{icon} {lbl}</div>', unsafe_allow_html=True)
        if nid != "FACT_CHECKER":
            st.markdown('<div class="wf-conn"></div>', unsafe_allow_html=True)

    # Scores
    if ev:
        st.markdown('<div class="section-lbl" style="margin-top:0.6rem;">Scores</div>', unsafe_allow_html=True)
        bars = "".join(_bar(k, v) for k, v in {
            "Semantic":   ev.get("semantic_similarity", 0),
            "Complete":   ev.get("completeness", 0),
            "Fresh":      ev.get("freshness", 0),
            "Authority":  ev.get("source_authority", 0),
        }.items())
        st.markdown(bars, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  MESSAGE RENDERER
# ─────────────────────────────────────────────────────────────────────────────
def _render_msg(msg: dict):
    role    = msg["role"]
    content = msg["content"]
    ts      = msg.get("ts", "")
    s       = msg.get("state", {})

    if role == "user":
        st.markdown(f"""
        <div class="msg-user">
            <div class="msg-user-bubble">{content}</div>
        </div>
        <div style="text-align:right;font-size:0.68rem;opacity:0.35;margin:-0.25rem 0.2rem 0.5rem;">{ts}</div>
        """, unsafe_allow_html=True)
        return

    # Assistant
    conf    = float(s.get("confidence", 0) or 0)
    lat     = s.get("latency", 0)
    iters   = int(s.get("iteration_count", 0))
    docs    = s.get("retrieved_docs", [])
    ev      = s.get("evaluation", {})
    sub_q   = s.get("sub_queries", [])
    fc      = s.get("fact_check", [])
    trace   = s.get("retrieval_trace", [])

    st.markdown(f"""
    <div class="msg-asst">
        <div class="msg-avatar">🧠</div>
        <div style="flex:1;min-width:0;">
            <div class="msg-asst-bubble">{content}</div>
            <div class="msg-meta">
                <span>{ts}</span>
                {f'<span>· {lat:.1f}s</span>' if lat else ''}
                {f'<span>· {iters} iter</span>' if iters else ''}
                {_badge(conf) if conf else ''}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Source chips
    if docs:
        seen = {}
        for d in docs:
            src = d.get("source", "")
            if src not in seen:
                seen[src] = d
        chips = " ".join(_cit(src) for src in list(seen)[:5])
        st.markdown(f'<div style="margin:-0.1rem 0 0.4rem 2.6rem;">{chips}</div>', unsafe_allow_html=True)

    if not s:
        return

    # Download
    st.download_button("⬇ Save", content, file_name="answer.txt",
                       key=f"dl_{ts}_{id(msg)}")

    # Expanders
    if ev:
        with st.expander("📊 Evaluation Scores"):
            bars = "".join(_bar(k, v) for k, v in {
                "Semantic Sim.": ev.get("semantic_similarity", 0),
                "Completeness":  ev.get("completeness", 0),
                "Freshness":     ev.get("freshness", 0),
                "Authority":     ev.get("source_authority", 0),
                "Overall":       ev.get("overall", 0),
            }.items())
            st.markdown(bars, unsafe_allow_html=True)

    if docs:
        with st.expander(f"📚 Retrieved Sources ({len(docs)})"):
            for i, doc in enumerate(docs[:6], 1):
                src   = doc.get("source", "")
                score = doc.get("score", 0)
                st.markdown(f"""
                <div class="card-sm">
                    <div style="display:flex;justify-content:space-between;margin-bottom:0.3rem;">
                        <span style="font-weight:600;font-size:0.81rem;">{_src_icon(src)} [{i}] {src[:55]}</span>
                        <span style="font-size:0.7rem;opacity:0.4;">{score:.3f}</span>
                    </div>
                    <div style="font-size:0.79rem;opacity:0.6;line-height:1.5;">{doc.get('content','')[:260]}…</div>
                </div>
                """, unsafe_allow_html=True)

    if sub_q and len(sub_q) > 1:
        with st.expander(f"🔀 Sub-Queries ({len(sub_q)})"):
            for i, q in enumerate(sub_q, 1):
                st.markdown(f"**{i}.** {q}")

    if fc:
        item  = fc[0] if isinstance(fc, list) else fc
        unsup = item.get("unsupported_claims", [])
        quals = item.get("qualifications", [])
        if unsup or quals:
            with st.expander("🔬 Fact Check"):
                if unsup:
                    st.markdown("**⚠️ Unverified:**")
                    for c in unsup:
                        st.markdown(f"""<div style="background:rgba(239,68,68,0.08);border-left:3px solid #ef4444;
                            padding:0.35rem 0.7rem;border-radius:0 6px 6px 0;margin:0.2rem 0;
                            font-size:0.81rem;color:#fca5a5;">{c}</div>""", unsafe_allow_html=True)
                if quals:
                    st.markdown("**✅ Supported:**")
                    for q in quals:
                        st.markdown(f'<div style="color:#86efac;font-size:0.81rem;">• {q}</div>', unsafe_allow_html=True)

    with st.expander("🔎 Agent Trace"):
        st.json(trace)


# ─────────────────────────────────────────────────────────────────────────────
#  CHAT PAGE
# ─────────────────────────────────────────────────────────────────────────────
def _run_query(chat: dict, question: str):
    engine   = st.session_state.engine
    sources  = st.session_state.sources
    max_iter = st.session_state.max_iter

    chat["msgs"].append({"role": "user", "content": question, "ts": _ts()})
    if chat["title"] == "New Chat":
        chat["title"] = question[:36]

    with st.spinner("🔍 Retrieving and reasoning…"):
        t0    = time.perf_counter()
        state = engine.run(question=question, sources=sources,
                           max_iterations=max_iter, session_id=chat["id"])
        elapsed = round(time.perf_counter() - t0, 2)

    state["latency"] = elapsed
    ev = state.get("evaluation", {})

    st.session_state.metrics.append({
        "ts":         datetime.datetime.now().isoformat(),
        "question":   question[:60],
        "confidence": float(state.get("confidence", 0) or 0),
        "latency":    elapsed,
        "iterations": int(state.get("iteration_count", 0)),
        "sources":    state.get("sources", []),
        "overall":    ev.get("overall", 0),
    })

    chat["msgs"].append({
        "role":    "assistant",
        "content": state.get("answer", "No answer produced."),
        "ts":      _ts(),
        "state": {
            "confidence":      state.get("confidence", 0),
            "iteration_count": state.get("iteration_count", 0),
            "sources":         state.get("sources", []),
            "evaluation":      ev,
            "retrieved_docs":  state.get("retrieved_docs", []),
            "sub_queries":     state.get("sub_queries", []),
            "fact_check":      state.get("fact_check", []),
            "retrieval_trace": state.get("retrieval_trace", []),
            "latency":         elapsed,
        },
    })
    st.session_state.last = state
    st.rerun()


def _page_chat():
    chat = _get_chat()
    if not chat:
        # No active chat — create one
        chat = _new_chat()
        st.rerun()

    chat_col, insight_col = st.columns([2.3, 0.8], gap="medium")

    with insight_col:
        _right_panel(st.session_state.last)

    with chat_col:
        # Header
        hc1, hc2 = st.columns([3, 1])
        with hc1:
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.5rem;">
                <span style="font-weight:700;font-size:1rem;">{chat['title']}</span>
                <span style="font-size:0.68rem;opacity:0.3;font-family:monospace;">#{chat['id']}</span>
            </div>
            """, unsafe_allow_html=True)
        with hc2:
            if st.button("🗑 Clear", key="clear_chat", type="secondary", use_container_width=True):
                chat["msgs"]  = []
                chat["title"] = "New Chat"
                st.session_state.last = None
                st.rerun()

        # Messages or empty state
        if not chat["msgs"]:
            st.markdown("""
            <div style="text-align:center;padding:2.5rem 1rem;opacity:0.35;">
                <div style="font-size:2.5rem;margin-bottom:0.75rem;">💬</div>
                <div style="font-weight:600;font-size:0.95rem;margin-bottom:0.3rem;">Start the conversation</div>
                <div style="font-size:0.82rem;">Upload documents first, then ask anything about them</div>
            </div>
            """, unsafe_allow_html=True)

            # Suggestion chips
            sugs = ["Summarize the uploaded document",
                    "What is the main conclusion?",
                    "Explain the proposed method",
                    "What technologies are used?"]
            sc1, sc2 = st.columns(2)
            for i, sug in enumerate(sugs):
                col = sc1 if i % 2 == 0 else sc2
                with col:
                    if st.button(f"💡 {sug}", key=f"sug_{i}", use_container_width=True, type="secondary"):
                        _run_query(chat, sug)
        else:
            for msg in chat["msgs"]:
                _render_msg(msg)

        # Input
        q = st.chat_input("Ask anything about your documents…", key=f"ci_{chat['id']}")
        if q:
            _run_query(chat, q)


# ─────────────────────────────────────────────────────────────────────────────
#  DOCUMENTS PAGE
# ─────────────────────────────────────────────────────────────────────────────
def _page_documents():
    st.markdown("## 📁 Documents")
    engine        = st.session_state.engine
    sql_retriever = engine.nodes.sql_retriever

    tab_docs, tab_sql = st.tabs(["📄 Vector Documents (PDF/TXT/MD)", "🗄️ SQL Data (CSV)"])

    # ══════════════════════════════════════════════════════════════
    #  TAB 1 — Vector Documents
    # ══════════════════════════════════════════════════════════════
    with tab_docs:
        with st.expander("📤 Upload Documents", expanded=True):
            uploads = st.file_uploader("Drop files here", accept_multiple_files=True,
                                       type=["pdf","txt","md"], label_visibility="collapsed")
            c1, c2 = st.columns(2)
            chunk_sz = c1.slider("Chunk size (chars)", 400, 2000, 1000, 100)
            chunk_ov = c2.slider("Overlap (chars)", 0, 400, 150, 50)

            if st.button("📥 Index Selected Files", key="index_btn", type="primary", use_container_width=True):
                if not uploads:
                    st.warning("Select at least one file above.")
                else:
                    bar = st.progress(0, text="Starting…")
                    to_index, meta_list = [], []
                    n = len(uploads)
                    for i, f in enumerate(uploads):
                        bar.progress((i + 0.3) / n, text=f"Extracting {f.name}…")
                        text = extract_text(f.name, f.getvalue())
                        if not text:
                            continue
                        chunks = chunk_text(text, chunk_size=chunk_sz, overlap=chunk_ov)
                        for ch in chunks:
                            to_index.append({"content": ch, "source": f.name, "metadata": {"source": f.name}})
                        meta_list.append({"name": f.name,
                                          "size": f"{len(f.getvalue())/1024:.1f} KB",
                                          "date": _ts(), "chunks": len(chunks),
                                          "type": f.name.rsplit(".",1)[-1].upper()})
                        bar.progress((i + 0.8) / n, text=f"Chunked → {len(chunks)} chunks")
                    bar.progress(0.95, text="Embedding…")
                    engine.nodes.vector_retriever.add_documents(to_index)
                    bar.progress(1.0, text="Done!")
                    for m in meta_list:
                        st.session_state.docs_meta = [d for d in st.session_state.docs_meta if d["name"] != m["name"]]
                        st.session_state.docs_meta.append(m)
                    time.sleep(0.4)
                    bar.empty()
                    st.success(f"✅ Indexed {len(to_index)} chunks from {len(meta_list)} file(s)")
                    # Re-sync from ChromaDB to catch any discrepancies
                    st.session_state.docs_meta = _load_docs_from_chroma(engine)

        docs = st.session_state.docs_meta
        if docs:
            total_chunks = sum(d.get("chunks", 0) for d in docs)
            m1, m2, m3 = st.columns(3)
            m1.metric("📄 Documents",  len(docs))
            m2.metric("🔮 Chunks",     total_chunks)
            m3.metric("📁 File Types", len({d["type"] for d in docs}))
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            search   = st.text_input("🔍 Search", placeholder="Filter by filename…", label_visibility="collapsed")
            filtered = [d for d in docs if search.lower() in d["name"].lower()] if search else docs
            for doc in filtered:
                with st.expander(f"{_src_icon(doc['name'])} **{doc['name']}** · {doc['chunks']} chunks · {doc['size']}"):
                    dc1, dc2, dc3 = st.columns([2, 2, 1])
                    dc1.write(f"**Type:** `{doc['type']}`")
                    dc2.write(f"**Added:** {doc['date']}")
                    with dc3:
                        if st.button("🗑 Remove", key=f"rm_{doc['name']}", type="secondary"):
                            st.session_state.docs_meta = [d for d in st.session_state.docs_meta if d["name"] != doc["name"]]
                            st.rerun()
        else:
            st.markdown("""
            <div style="text-align:center;padding:3rem;opacity:0.3;">
                <div style="font-size:2.5rem;">📭</div>
                <div style="margin-top:0.5rem;font-size:0.88rem;">No documents indexed yet</div>
            </div>
            """, unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════
    #  TAB 2 — SQL / CSV Data
    # ══════════════════════════════════════════════════════════════
    with tab_sql:
        st.markdown("""
        <div class="card-sm" style="margin-bottom:1rem;">
            <strong>🗄️ How SQL retrieval works</strong><br>
            <span style="font-size:0.82rem;opacity:0.65;">
            Upload a CSV → it becomes a searchable SQLite table.
            When you ask a question, the SQL retriever finds matching rows using
            keyword overlap and returns them as context alongside your PDF and web results.
            Best for structured data: sales figures, metrics, schedules, inventories.
            </span>
        </div>
        """, unsafe_allow_html=True)

        # ── Upload CSV ────────────────────────────────────────────
        with st.expander("📤 Upload CSV File", expanded=True):
            csv_file = st.file_uploader("Drop a CSV file here",
                                        type=["csv"], key="csv_uploader",
                                        label_visibility="collapsed")
            table_name = st.text_input("Table name (used in queries)",
                                       value=csv_file.name.rsplit(".", 1)[0].replace(" ", "_")
                                             if csv_file else "my_data",
                                       help="Use a descriptive name — the system includes it when scoring relevance.")

            if st.button("📥 Import CSV to SQL", key="import_csv", type="primary", use_container_width=True):
                if not csv_file:
                    st.warning("Select a CSV file first.")
                else:
                    with st.spinner(f"Importing {csv_file.name} → table `{table_name}`…"):
                        rows = sql_retriever.ingest_csv(csv_file.getvalue(), table_name)
                    if rows > 0:
                        st.success(f"✅ Imported **{rows} rows** into table `{table_name}`. Make sure **sql** is selected in Sources.")
                    else:
                        st.error("Import failed — check the CSV has a header row and is UTF-8 encoded.")

        # ── Existing tables ───────────────────────────────────────
        st.markdown("### Indexed SQL Tables")
        tables = sql_retriever.list_tables()

        if not tables:
            st.markdown("""
            <div style="text-align:center;padding:2rem;opacity:0.3;">
                <div style="font-size:2rem;">🗄️</div>
                <div style="font-size:0.85rem;margin-top:0.4rem;">No tables yet — upload a CSV above</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for tbl in tables:
                with st.expander(f"🗄️ **{tbl['table']}** · {tbl['rows']} rows · {len(tbl['columns'])} columns"):
                    st.markdown(f"**Columns:** `{'` · `'.join(tbl['columns'])}`")
                    # Preview
                    try:
                        import pandas as pd
                        preview = pd.read_sql(
                            f"SELECT * FROM [{tbl['table']}]",
                            sql_retriever.conn
                        )
                        st.caption(f"{len(preview)} rows · {len(preview.columns)} columns")
                        st.dataframe(preview, use_container_width=True, hide_index=True)
                    except Exception as e:
                        st.write(f"Preview unavailable: {e}")

                    if st.button(f"🗑 Drop table `{tbl['table']}`",
                                 key=f"drop_{tbl['table']}", type="secondary"):
                        sql_retriever.drop_table(tbl["table"])
                        st.success(f"Dropped table `{tbl['table']}`")
                        st.rerun()

        # ── Example questions ─────────────────────────────────────
        st.markdown("### Example Questions for SQL Data")
        st.markdown("""
        Once your CSV is imported, try questions like:

        | Your table contains | Example question |
        |---------------------|-----------------|
        Sales / revenue data | *"What were total sales in Q3?"*
        Student records | *"Who scored highest in the exam?"*
        Product inventory | *"Which products are low in stock?"*
        HR / employee data | *"How many employees are in each department?"*
        Survey responses | *"What was the average satisfaction rating?"*

        > **Tip:** The SQL retriever scores rows by keyword overlap with your question.
        > Use column names and table name as keywords for best results.
        > Make sure **`sql`** is checked in **Retrieval Sources** (sidebar or Settings).
        """)


# ─────────────────────────────────────────────────────────────────────────────
#  ANALYTICS PAGE
# ─────────────────────────────────────────────────────────────────────────────
def _page_analytics():
    st.markdown("## 📊 Analytics")
    history = st.session_state.metrics

    if not history:
        st.markdown("""
        <div style="text-align:center;padding:4rem;opacity:0.3;">
            <div style="font-size:2.5rem;">📈</div>
            <div style="margin-top:0.5rem;font-size:0.88rem;">Ask questions in Chat to see metrics here</div>
        </div>
        """, unsafe_allow_html=True)
        return

    import plotly.graph_objects as go
    dark  = st.session_state.dark
    paper = "#111118" if dark else "#ffffff"
    fontc = "#e2e8f0" if dark else "#0f172a"
    gridc = "#1e1e2e" if dark else "#e2e8f0"

    def _t(fig):
        fig.update_layout(paper_bgcolor=paper, plot_bgcolor=paper,
                          font=dict(color=fontc, size=11, family="Inter"),
                          margin=dict(l=8,r=8,t=28,b=8),
                          legend=dict(bgcolor="rgba(0,0,0,0)"))
        fig.update_xaxes(gridcolor=gridc, showgrid=True, zeroline=False)
        fig.update_yaxes(gridcolor=gridc, showgrid=True, zeroline=False)
        return fig

    # Summary
    avg_c = sum(h["confidence"] for h in history) / len(history)
    avg_l = sum(h["latency"]    for h in history) / len(history)
    avg_i = sum(h["iterations"] for h in history) / len(history)
    s1,s2,s3,s4 = st.columns(4)
    s1.metric("📨 Queries",       len(history))
    s2.metric("🎯 Avg Confidence", f"{avg_c:.0%}")
    s3.metric("⏱ Avg Latency",   f"{avg_l:.1f}s")
    s4.metric("🔄 Avg Iterations", f"{avg_i:.1f}")
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        st.markdown("#### Confidence Trend")
        fig = go.Figure()
        xs  = list(range(1, len(history)+1))
        fig.add_trace(go.Scatter(x=xs, y=[h["confidence"] for h in history],
            mode="lines+markers", line=dict(color="#6366f1",width=2.5),
            marker=dict(size=5,color="#8b5cf6"),
            fill="tozeroy", fillcolor="rgba(99,102,241,0.07)"))
        fig.add_hline(y=0.75, line_dash="dash", line_color="#10b981", line_width=1)
        fig.add_hline(y=0.50, line_dash="dash", line_color="#f59e0b", line_width=1)
        fig.update_yaxes(range=[0,1.05], tickformat=".0%")
        fig.update_xaxes(title_text="Query #")
        fig.update_layout(height=250, showlegend=False)
        st.plotly_chart(_t(fig), use_container_width=True)

    with c2:
        st.markdown("#### Source Distribution")
        from collections import Counter
        cnt = Counter(s for h in history for s in h.get("sources", []))
        if cnt:
            fig2 = go.Figure(go.Pie(
                labels=list(cnt.keys()), values=list(cnt.values()), hole=0.55,
                marker=dict(colors=["#6366f1","#0ea5e9","#10b981","#f59e0b"]),
                textfont=dict(color=fontc)))
            fig2.update_layout(height=250)
            st.plotly_chart(_t(fig2), use_container_width=True)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        st.markdown("#### Latency per Query")
        fig3 = go.Figure(go.Bar(
            x=list(range(1,len(history)+1)),
            y=[h["latency"] for h in history],
            marker_color=["#10b981" if h["latency"]<3 else "#f59e0b" if h["latency"]<6 else "#ef4444" for h in history]))
        fig3.update_yaxes(title_text="Seconds")
        fig3.update_layout(height=230, showlegend=False)
        st.plotly_chart(_t(fig3), use_container_width=True)

    with c4:
        st.markdown("#### Iterations Distribution")
        iter_cnt = Counter(h["iterations"] for h in history)
        fig4 = go.Figure(go.Bar(
            x=[f"{k} iter" for k in sorted(iter_cnt)],
            y=[iter_cnt[k] for k in sorted(iter_cnt)],
            marker_color="#8b5cf6"))
        fig4.update_layout(height=230, showlegend=False)
        st.plotly_chart(_t(fig4), use_container_width=True)

    # Table
    st.markdown("#### Query Log (last 20)")
    import pandas as pd
    df = pd.DataFrame([{
        "Query":      h["question"], "Confidence": f"{h['confidence']:.0%}",
        "Latency":    f"{h['latency']:.1f}s", "Iterations": h["iterations"],
        "Sources":    ", ".join(h.get("sources",[]))
    } for h in reversed(history[-20:])])
    st.dataframe(df, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
#  SETTINGS PAGE
# ─────────────────────────────────────────────────────────────────────────────
def _page_settings():
    st.markdown("## ⚙️ Settings")
    engine = st.session_state.engine
    llm    = engine.nodes.llm

    t1, t2, t3 = st.tabs(["🔧 Retrieval", "🎨 Appearance", "ℹ️ About"])

    with t1:
        st.markdown("### Retrieval")
        st.session_state.sources = st.multiselect(
            "Active Sources", ["vector","web","sql"],
            default=st.session_state.sources)
        st.session_state.max_iter = st.slider("Max Iterations", 1, 3, st.session_state.max_iter)
        st.markdown("### LLM Provider")
        ok_cls = "badge-high" if llm.available else "badge-low"
        ok_lbl = f"🟢 {llm.provider.upper()}" if llm.available else "🔴 Offline"
        st.markdown(f"""
        <div class="card-sm" style="display:flex;justify-content:space-between;align-items:center;">
            <div><span style="font-weight:600;">Provider</span><br>
            <code style="font-size:0.78rem;">{llm.model}</code></div>
            <span class="badge {ok_cls}">{ok_lbl}</span>
        </div>
        """, unsafe_allow_html=True)
        st.info("To change provider, edit `.env` (GROQ_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY) then restart.")

    with t2:
        dark = st.toggle("Dark Mode", value=st.session_state.dark)
        if dark != st.session_state.dark:
            st.session_state.dark = dark
            st.rerun()

    with t3:
        st.markdown("""
        **Agentic RAG Engine v0.3.0**

        | Component | Details |
        |-----------|---------|
        | Orchestration | LangGraph 1.0 |
        | API | FastAPI 0.109 |
        | UI | Streamlit 1.49 |
        | Auth | JWT + bcrypt |
        | Caching | Redis / in-memory |
        | Evaluation | RAGAS-style metrics |

        Phases 1–16 implemented.
        See [`docs/FEATURES.md`](docs/FEATURES.md) and [`docs/ROADMAP.md`](docs/ROADMAP.md).
        """)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
_init()
_inject_css(st.session_state.dark)
_sidebar()

PAGE = st.session_state.page
if   PAGE == "home":      _page_home()
elif PAGE == "chat":      _page_chat()
elif PAGE == "documents": _page_documents()
elif PAGE == "analytics": _page_analytics()
elif PAGE == "settings":  _page_settings()
else:                     _page_home()
