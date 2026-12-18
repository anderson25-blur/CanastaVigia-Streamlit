from __future__ import annotations

import json
import html as html_lib
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

APP_TITLE = "CanastaVigía"
REPO_URL = "https://github.com/AngelChvz/canastavigia"
DATA_URL = "https://raw.githubusercontent.com/AngelChvz/canastavigia/main/src/data/analysis.json"
CSV_URL = "https://raw.githubusercontent.com/AngelChvz/canastavigia/main/data/raw/mimercado_dataset.csv"
SOURCE_URL = "https://www.datosabiertos.gob.pe/dataset/precios-mayorista-y-minorista-del-mercado-modelo-de-piura-gobierno-regional-piura"
DATA_FILE = Path(__file__).parent / "data" / "analysis.json"

st.set_page_config(
    page_title="CanastaVigía | Aplicación ML",
    page_icon="🥬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

    :root {
      --cream: #f6f3ea;
      --paper: #fcfaf5;
      --forest: #0e3b32;
      --forest-deep: #092923;
      --leaf: #1f6f54;
      --sage: #7fb069;
      --harvest: #e8a33d;
      --terracotta: #d9774f;
      --ink: #152720;
      --muted: #5f7068;
      --line: #e3dfd3;
      --cloud: #eef0ea;
      --shadow-card: 0 14px 34px -24px rgba(14, 59, 50, .30);
    }

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
      color: var(--ink);
      background-color: var(--cream);
      background-image:
        radial-gradient(1100px 520px at 105% -5%, rgba(232,163,61,.11), transparent 62%),
        radial-gradient(900px 480px at -10% 10%, rgba(127,176,105,.13), transparent 58%);
      background-attachment: fixed;
    }
    [data-testid="stAppViewContainer"] { background: transparent; }
    [data-testid="stHeader"] { background: rgba(246,243,234,.72); }
    [data-testid="stMainBlockContainer"], .main .block-container {
      max-width: 1260px;
      padding-top: 2.4rem;
      padding-bottom: 3.6rem;
      padding-left: clamp(1.1rem, 3vw, 2.6rem);
      padding-right: clamp(1.1rem, 3vw, 2.6rem);
    }

    /* Navegación oscura inspirada en el layout React original */
    section[data-testid="stSidebar"] {
      background-color: var(--forest) !important;
      background-image:
        radial-gradient(260px 240px at 105% 0%, rgba(127,176,105,.15), transparent 70%),
        radial-gradient(260px 240px at -15% 100%, rgba(232,163,61,.10), transparent 68%);
      border-right: 1px solid rgba(255,255,255,.08);
      min-width: 280px;
      max-width: 280px;
    }
    section[data-testid="stSidebar"] > div { background: transparent; }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] small { color: #f6f3ea; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: rgba(246,243,234,.52) !important; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.13); }
    .sidebar-brand {
      font-family: 'Sora', sans-serif;
      font-size: 1.62rem;
      line-height: 1.1;
      font-weight: 800;
      color: var(--cream);
      letter-spacing: -.055em;
      padding: .2rem 0 .25rem;
    }
    .sidebar-brand span { color: var(--terracotta) !important; }
    .sidebar-kicker {
      color: rgba(246,243,234,.48) !important;
      font: 500 .62rem 'IBM Plex Mono', monospace;
      letter-spacing: .16em;
      margin-top: .4rem;
      text-transform: uppercase;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
      color: rgba(246,243,234,.48) !important;
      font: 500 .62rem 'IBM Plex Mono', monospace;
      letter-spacing: .16em;
      text-transform: uppercase;
      margin: 1rem 0 .45rem;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap: .28rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
      border-radius: 12px;
      padding: .52rem .58rem;
      margin: 0;
      transition: background .18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
      background: rgba(255,255,255,.065);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p {
      font: 500 .83rem 'Sora', sans-serif;
      color: rgba(246,243,234,.88) !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] div:first-child {
      border-color: rgba(246,243,234,.36) !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
      background: rgba(255,255,255,.105);
      box-shadow: inset 3px 0 0 var(--harvest);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
      color: #fff !important;
      font-weight: 700;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] input:checked + div { background: var(--harvest) !important; border-color: var(--harvest) !important; }
    .sidebar-progress {
      background: rgba(255,255,255,.065);
      border: 1px solid rgba(255,255,255,.10);
      border-radius: 16px;
      padding: .9rem .95rem;
      margin-top: 1.35rem;
    }
    .sidebar-progress-head { display:flex; justify-content:space-between; color:rgba(246,243,234,.78); font-size:.72rem; }
    .sidebar-progress-track { height:6px; background:rgba(255,255,255,.11); border-radius:99px; overflow:hidden; margin:.65rem 0 .48rem; }
    .sidebar-progress-fill { height:100%; background:linear-gradient(90deg,var(--sage),var(--harvest)); border-radius:99px; }
    .sidebar-progress-foot { color:rgba(246,243,234,.43); font-size:.64rem; }
    .sidebar-meta { color:rgba(246,243,234,.54); font-size:.72rem; line-height:1.55; }

    h1, h2, h3, h4 { font-family: 'Sora', sans-serif !important; color: var(--forest) !important; letter-spacing: -.035em; }
    h1 { font-weight: 700 !important; }
    h2 { font-weight: 650 !important; }
    h3 { font-weight: 650 !important; }
    p, li { color: rgba(21,39,32,.86); }
    a { color: var(--leaf) !important; }
    a:hover { color: var(--terracotta) !important; }
    [data-testid="stSidebar"] a { color: var(--cream) !important; }

    .brand { font-family:'Sora',sans-serif; font-size:1.55rem; font-weight:800; color:var(--forest); letter-spacing:-.05em; }
    .brand span { color:var(--terracotta); }
    .eyebrow {
      color: var(--muted);
      display: inline-flex;
      align-items: center;
      gap: .55rem;
      text-transform: uppercase;
      letter-spacing: .17em;
      font: 500 .66rem 'IBM Plex Mono', monospace;
    }
    .chapter-pill {
      display:inline-flex; align-items:center; justify-content:center;
      min-width:1.8rem; height:1.45rem; padding:0 .35rem;
      border-radius:999px; background:var(--forest); color:var(--cream);
      font:500 .65rem 'IBM Plex Mono',monospace; letter-spacing:0;
    }
    .page-header { margin:.25rem 0 2.1rem; max-width:850px; }
    .page-header h1 { font-size:clamp(2rem,3.5vw,2.85rem); line-height:1.08; margin:.85rem 0 .7rem; }
    .page-header p { color:var(--muted); max-width:760px; font-size:.96rem; line-height:1.8; margin:0; }

    .home-kicker {
      display:inline-flex; align-items:center; gap:.55rem;
      padding:.42rem .78rem; border:1px solid var(--line); border-radius:999px;
      color:var(--forest); background:rgba(255,255,255,.68); box-shadow:0 5px 18px -15px rgba(14,59,50,.5);
      font:500 .65rem 'IBM Plex Mono',monospace; letter-spacing:.07em;
    }
    .home-title {
      font:700 clamp(3.45rem,6vw,5.4rem)/.96 'Sora',sans-serif;
      color:var(--forest); letter-spacing:-.075em; margin:.95rem 0 1.2rem;
    }
    .home-title .accent { color:var(--terracotta); position:relative; }
    .home-title .accent:after {
      content:''; position:absolute; height:5px; left:0; right:0; bottom:-.13em;
      border-radius:100%; background:var(--harvest); transform:rotate(-1.3deg); opacity:.92;
    }
    .home-lead { font:600 clamp(1.1rem,2vw,1.45rem)/1.35 'Sora',sans-serif; color:rgba(14,59,50,.88); max-width:610px; }
    .home-copy { color:var(--muted); font-size:.92rem; line-height:1.85; max-width:650px; margin-top:.8rem; }
    .home-meta { color:var(--muted); font-size:.74rem; display:flex; flex-wrap:wrap; gap:.7rem 1rem; margin-top:1.1rem; }
    .home-meta span { display:inline-flex; align-items:center; gap:.35rem; }
    .surface-card, .panel {
      background:rgba(255,255,255,.86);
      border:1px solid var(--line);
      border-radius:24px;
      box-shadow:var(--shadow-card);
      backdrop-filter:blur(8px);
      padding:1.15rem 1.25rem;
    }
    .surface-card-title { font:600 1.05rem 'Sora',sans-serif; color:var(--forest); margin-top:.2rem; }
    .surface-eyebrow { color:var(--muted); font:500 .62rem 'IBM Plex Mono',monospace; text-transform:uppercase; letter-spacing:.15em; }
    .note {
      background:#eaf3ee; border:1px solid rgba(31,111,84,.18); border-left:4px solid var(--leaf);
      padding:.9rem 1.05rem; border-radius:14px; color:#29483c; line-height:1.65;
    }
    .warn {
      background:#fcf3e3; border:1px solid rgba(232,163,61,.25); border-left:4px solid var(--harvest);
      padding:.9rem 1.05rem; border-radius:14px; color:#6f4a10; line-height:1.65;
    }
    div[data-testid="stMetric"] {
      background:rgba(255,255,255,.88); border:1px solid var(--line); border-radius:18px;
      padding:1rem 1.05rem; box-shadow:var(--shadow-card); min-height:105px;
    }
    div[data-testid="stMetricLabel"] { color:var(--muted); font-size:.72rem; font-weight:600; letter-spacing:.04em; }
    div[data-testid="stMetricValue"] { color:var(--forest); font:650 1.7rem 'Sora',sans-serif; letter-spacing:-.045em; }
    div[data-testid="stMetricDelta"] { font-size:.72rem; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
    [data-testid="stExpander"] { background:rgba(255,255,255,.72); border:1px solid var(--line); border-radius:15px; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:.35rem; border-bottom:1px solid var(--line); }
    [data-testid="stTabs"] button[role="tab"] { font-family:'Sora',sans-serif; color:var(--muted); padding:.7rem 1rem; }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:var(--forest); border-bottom-color:var(--harvest); }
    [data-testid="stTextInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] div[data-baseweb="select"] > div { border-color:var(--line); border-radius:12px; background:#fff; }
    [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
      border-radius:13px; border:1px solid var(--line); font-family:'Inter',sans-serif; font-weight:650;
      transition:all .18s ease;
    }
    [data-testid="stButton"] button[kind="primary"] { background:var(--forest); color:var(--cream); border-color:var(--forest); }
    [data-testid="stButton"] button[kind="primary"]:hover { background:var(--leaf); border-color:var(--leaf); }
    [data-testid="stVerticalBlockBorderWrapper"] { background:rgba(255,255,255,.82); border:1px solid var(--line); border-radius:24px; box-shadow:var(--shadow-card); }
    [data-testid="stPlotlyChart"] { background:transparent; }
    [data-testid="stHorizontalBlock"] { gap:1rem; }
    .small-muted { color:var(--muted); font-size:.84rem; line-height:1.7; }
    .section-label { color:var(--muted); text-transform:uppercase; letter-spacing:.14em; font:500 .65rem 'IBM Plex Mono',monospace; }
    .stCaption, [data-testid="stCaptionContainer"] { color:var(--muted) !important; }
    hr { border-color:var(--line); }

    @media (max-width: 900px) {
      section[data-testid="stSidebar"] { min-width:0; max-width:none; }
      .home-title { font-size:3.5rem; }
      .main .block-container { padding-top:1.5rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Plantilla coherente con el sistema visual del proyecto React original.
pio.templates["canastavigia"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, sans-serif", color="#41534b", size=12),
        title=dict(font=dict(family="Sora, sans-serif", color="#0e3b32", size=17)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=["#1f6f54", "#d9774f", "#e8a33d", "#7fb069", "#3a7ca5", "#a63d40", "#6b5b95", "#b56576"],
        xaxis=dict(showgrid=False, zeroline=False, linecolor="#e3dfd3", tickfont=dict(color="#5f7068")),
        yaxis=dict(showgrid=True, gridcolor="#ece8df", zeroline=False, linecolor="#e3dfd3", tickfont=dict(color="#5f7068")),
        legend=dict(bgcolor="rgba(255,255,255,0)", font=dict(color="#41534b")),
        margin=dict(l=12, r=16, t=54, b=12),
    )
)
px.defaults.template = "canastavigia"


@st.cache_data(ttl=3600, show_spinner="Cargando resultados de CanastaVigía...")
def load_analysis() -> dict[str, Any]:
    """Load the published analysis JSON; use a local copy when provided."""
    if DATA_FILE.exists():
        return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    response = requests.get(DATA_URL, timeout=30)
    response.raise_for_status()
    return response.json()


def fmt_num(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    except (TypeError, ValueError):
        return "—"


def pct(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%".replace(".", ",")
    except (TypeError, ValueError):
        return "—"


def money(value: Any) -> str:
    return f"S/ {fmt_num(value, 2)}"


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def section_intro(title: str, subtitle: str) -> None:
    chapter_map = {
        "Contexto del caso": ("02", "Contexto"),
        "Explorador de precios": ("03", "Datos"),
        "Metodología": ("04", "Metodología"),
        "Laboratorio de Machine Learning": ("05", "Clustering"),
        "Sensibilidad y robustez": ("06", "Sensibilidad"),
        "Conclusiones y decisiones de arquitectura": ("07", "Conclusiones"),
    }
    number, label = chapter_map.get(title, ("00", "CanastaVigía"))
    safe_title = html_lib.escape(title)
    safe_subtitle = html_lib.escape(subtitle)
    st.markdown(
        f"<header class='page-header'><div class='eyebrow'><span class='chapter-pill'>{number}</span> Capítulo {number} · {label}</div>"
        f"<h1>{safe_title}</h1><p>{safe_subtitle}</p></header>",
        unsafe_allow_html=True,
    )


def scenario_label(sid: str) -> str:
    return {"base": "A · Base", "winsor": "B · Winsorizado", "robust": "C · Robusto"}.get(sid, sid)


def cluster_label(index: int, k: int) -> str:
    if k == 2:
        return ["Baja volatilidad", "Alta volatilidad"][index]
    if k == 3:
        return ["Baja volatilidad", "Volatilidad intermedia", "Alta volatilidad"][index]
    if k == 4:
        return ["Canasta estable", "Volatilidad estacional", "Volatilidad de corto plazo", "Casos extremos"][index]
    tiers = ["Muy baja", "Baja", "Media-baja", "Media-alta", "Alta", "Muy alta", "Extrema", "Muy extrema", "Máxima"]
    return f"Volatilidad {tiers[index]}" if index < len(tiers) else f"Grupo {index + 1}"


def get_model_labels(sc: dict[str, Any], model: str, k: int) -> list[int]:
    if model == "K-Means":
        return sc["kmeans"]["byK"][str(k)]["labels"]
    if model == "AGNES · Ward":
        return sc["agnes"]["ward"]["byK"][str(k)]["labels"]
    return sc["agnes"]["average"]["byK"][str(k)]["labels"]


def get_silhouette(sc: dict[str, Any], model: str, k: int) -> float:
    if model == "K-Means":
        return sc["kmeans"]["byK"][str(k)]["silhouette"]
    linkage = "ward" if model == "AGNES · Ward" else "average"
    return sc["agnes"][linkage]["byK"][str(k)]["silhouette"]


def feature_frame(analysis: dict[str, Any], sc: dict[str, Any], labels: list[int]) -> pd.DataFrame:
    rows = []
    for product, result, group in zip(analysis["products"], sc["products"], labels):
        features = result["features"]
        rows.append({
            "Producto": product["name"],
            "Categoría": product["category"],
            "Grupo": group,
            "Perfil": cluster_label(group, len(set(labels))),
            "CV minorista": features.get("cvRetail"),
            "Volatilidad minorista": features.get("volRetail"),
            "Frecuencia de picos": features.get("spikeRate"),
            "Rango p90/p10": features.get("rangeRatio"),
            "Amplitud estacional": (pow(2.718281828, features.get("seasonalAmp", 0)) - 1),
            "Volatilidad mayorista": features.get("volWholesale"),
            "Observaciones": features.get("nRetail"),
        })
    return pd.DataFrame(rows)


try:
    ANALYSIS = load_analysis()
except Exception as exc:
    st.error("No se pudieron cargar los resultados del proyecto original.")
    st.info("Comprueba tu conexión o coloca el archivo `analysis.json` en la carpeta `data/` del proyecto Streamlit.")
    st.code(f"Detalle técnico: {exc}")
    uploaded = st.file_uploader("Cargar analysis.json del repositorio original", type=["json"])
    if uploaded is not None:
        ANALYSIS = json.load(uploaded)
    else:
        st.stop()

quality = ANALYSIS["quality"]
products = ANALYSIS["products"]
scenarios = ANALYSIS["scenarios"]

with st.sidebar:
    st.markdown("<div class='sidebar-brand'>Canasta<span>Vigía</span></div><div class='sidebar-kicker'>Monitoreo · Análisis · Machine Learning</div>", unsafe_allow_html=True)
    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    nav = {
        "01  Portada": "Inicio",
        "02  Contexto": "Contexto",
        "03  Explorador de datos": "Explorador de datos",
        "04  Metodología": "Metodología",
        "05  Laboratorio ML": "Laboratorio ML",
        "06  Sensibilidad": "Sensibilidad y robustez",
        "07  Conclusiones": "Conclusiones",
    }
    selected_nav = st.radio(
        "RUTA DEL CASO",
        list(nav.keys()),
        index=0,
        label_visibility="visible",
    )
    page = nav[selected_nav]
    visited = st.session_state.get("canasta_visited", ["Inicio"])
    if page not in visited:
        visited.append(page)
    st.session_state["canasta_visited"] = visited
    completed = len(visited)
    progress_pct = int(completed / len(nav) * 100)
    st.markdown(
        f"<div class='sidebar-progress'><div class='sidebar-progress-head'><span>Tu avance</span><b>{completed}/7</b></div>"
        f"<div class='sidebar-progress-track'><div class='sidebar-progress-fill' style='width:{progress_pct}%'></div></div>"
        f"<div class='sidebar-progress-foot'>{'Recorrido completo' if completed == 7 else 'Capítulos visitados en esta sesión'}</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:.8rem'></div><div class='sidebar-meta'><b>CASO ANALÍTICO 04</b><br>Precios mayorista y minorista<br>Mercado Modelo de Piura</div>", unsafe_allow_html=True)
    st.caption(f"Datos: {quality['firstDate']} — {quality['lastDate']}")
    st.markdown("<div style='height:.25rem'></div>", unsafe_allow_html=True)
    st.markdown(f"[↗ Repositorio GitHub]({REPO_URL})  ", unsafe_allow_html=True)
    st.markdown(f"[↗ Fuente de datos abiertos]({SOURCE_URL})", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# INICIO
# ─────────────────────────────────────────────────────────────────────────────
if page == "Inicio":
    k = ANALYSIS["meta"]["recommendedK"]
    base = scenarios["base"]
    labels = base["kmeans"]["byK"][str(k)]["labels"]
    counts = pd.Series(labels).value_counts().reindex(range(k), fill_value=0).sort_index()
    stable_count = sum(1 for item in ANALYSIS["sensitivity"]["productAssignments"] if item["stable"])

    hero_left, hero_right = st.columns([1.08, .92], gap="large")
    with hero_left:
        st.markdown("<div class='home-kicker'>✦ &nbsp; CASO 4 · MACHINE LEARNING NO SUPERVISADO &nbsp; · &nbsp; 2024—2026</div>", unsafe_allow_html=True)
        st.markdown("<div class='home-title'>Canasta<span class='accent'>Vigía</span></div>", unsafe_allow_html=True)
        st.markdown("<div class='home-lead'>Monitoreo estacional de precios y volatilidad de la canasta básica.</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='home-copy'>Un recorrido interactivo por <b>7.464 precios reales</b> del Mercado Modelo de Piura. "
            "Convertimos series de precios en patrones de volatilidad y aplicamos K-Means, AGNES y KNN para identificar "
            "qué productos forman la canasta esencial y qué tan estables son esos grupos ante valores atípicos.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='home-meta'><span>⌖ Mercado Modelo de Piura</span><span>◷ Ene 2024 — Mar 2026</span>"
            f"<span><a href='{SOURCE_URL}' target='_blank'>Datos abiertos ODC-BY ↗</a></span></div>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:.55rem'></div><div class='small-muted'>Selecciona un capítulo en la navegación lateral para comenzar el recorrido.</div>", unsafe_allow_html=True)

    with hero_right:
        with st.container(border=True):
            st.markdown("<div class='surface-eyebrow'>Índice mensual minorista</div><div class='surface-card-title'>Pulso de la canasta</div>", unsafe_allow_html=True)
            monthly = pd.DataFrame(ANALYSIS["indexSeries"]["overall"])
            monthly["Mes"] = pd.to_datetime(monthly["month"])
            fig = px.area(monthly, x="Mes", y="value", markers=True)
            fig.update_traces(line=dict(color="#1f6f54", width=2.7), fillcolor="rgba(127,176,105,.17)", marker=dict(size=5, color="#e8a33d"))
            fig.update_layout(height=250, margin=dict(l=2, r=6, t=12, b=2), yaxis_title="Índice · base 100", xaxis_title="", showlegend=False)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            mini1, mini2, mini3 = st.columns(3)
            with mini1:
                st.markdown("<div class='section-label'>Fechas</div><b style='color:#0e3b32'>151</b><div class='small-muted'>cortes</div>", unsafe_allow_html=True)
            with mini2:
                st.markdown("<div class='section-label'>Categorías</div><b style='color:#0e3b32'>8</b><div class='small-muted'>grupos</div>", unsafe_allow_html=True)
            with mini3:
                st.markdown("<div class='section-label'>Escenarios</div><b style='color:#0e3b32'>3</b><div class='small-muted'>outliers</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Observaciones", f"{quality['rows']:,}".replace(",", "."), "Precios mayoristas y minoristas")
    with c2: metric_card("Productos", str(quality["products"]), "Productos agrícolas y de la canasta")
    with c3: metric_card("Categorías", str(quality["categories"]), "Clasificación del dataset original")
    with c4: metric_card("K recomendado", str(k), "Tipología operativa seleccionada")

    st.markdown("## Hallazgos principales")
    a, b, c = st.columns(3, gap="medium")
    with a:
        st.markdown("<div class='panel'><div class='section-label'>Agrupamiento</div><h3 style='margin:.3rem 0'>K = 4</h3><p class='small-muted'>La tipología operativa distingue canasta estable, volatilidad estacional, volatilidad de corto plazo y casos extremos.</p></div>", unsafe_allow_html=True)
    with b:
        st.markdown(f"<div class='panel'><div class='section-label'>Validación KNN</div><h3 style='margin:.3rem 0'>{pct(base['knn']['byK']['4']['accuracy'])}</h3><p class='small-muted'>Exactitud leave-one-out al reproducir etiquetas de K-Means para K=4.</p></div>", unsafe_allow_html=True)
    with c:
        st.markdown(f"<div class='panel'><div class='section-label'>Estabilidad global</div><h3 style='margin:.3rem 0'>{stable_count}/51</h3><p class='small-muted'>Productos que conservan su grupo en los tres escenarios de tratamiento de atípicos.</p></div>", unsafe_allow_html=True)
    st.markdown("<div style='height:.7rem'></div><div class='warn'><b>Lectura crítica.</b> La partición fina de cuatro grupos es sensible a los valores atípicos. La solución también reporta K=2 como una estructura gruesa más robusta.</div>", unsafe_allow_html=True)

    st.markdown("## Ruta del caso")
    route = [
        ("02", "Contexto", "Problema analítico, fuente y preguntas de investigación."),
        ("03", "Datos", "Explora productos, precios y calidad del dataset."),
        ("04", "Metodología", "Preprocesamiento, variables y tratamiento de outliers."),
        ("05", "Clustering", "Compara K-Means, AGNES, KNN y el número de grupos."),
        ("06", "Sensibilidad", "Inspecciona estabilidad y cambios de asignación."),
        ("07", "Conclusiones", "Hallazgos, limitaciones y arquitectura de despliegue."),
    ]
    cards = st.columns(3, gap="medium")
    for idx, (num, name, desc) in enumerate(route):
        with cards[idx % 3]:
            st.markdown(f"<div class='panel' style='margin-bottom:.8rem;min-height:130px'><div class='section-label'>CAPÍTULO {num}</div><h3 style='margin:.35rem 0'>{name}</h3><p class='small-muted'>{desc}</p></div>", unsafe_allow_html=True)
    st.caption("Los resultados mostrados proceden del pipeline reproducible publicado en el repositorio de origen. Esta interfaz Streamlit presenta y permite explorar esos resultados; no reentrena automáticamente los modelos al cambiar los controles.")

# ─────────────────────────────────────────────────────────────────────────────
# CONTEXTO
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Contexto":
    section_intro("Contexto del caso", "Problema, alcance y preguntas que orientan el análisis de precios de la canasta básica.")
    st.markdown("### Problema analítico")
    st.write("Los precios minoristas y mayoristas de los productos esenciales presentan fluctuaciones y patrones estacionales diferentes. Una lectura basada solo en promedios puede ocultar productos con picos frecuentes o alta dispersión. CanastaVigía transforma las series de precios en indicadores relativos de volatilidad y agrupa productos con comportamientos similares.")
    st.markdown("### Preguntas de análisis")
    st.markdown("- ¿Qué productos presentan un comportamiento relativamente estable y cuáles muestran mayor volatilidad?\n- ¿Qué número de grupos permite construir perfiles interpretables?\n- ¿En qué medida coinciden K-Means y AGNES?\n- ¿KNN puede reproducir las etiquetas obtenidas por el agrupamiento?\n- ¿Cuánto cambia la tipología cuando se winsorizan o eliminan observaciones atípicas?")
    st.markdown("### Fuente y cobertura")
    c1,c2,c3 = st.columns(3)
    with c1: metric_card("Observaciones", f"{quality['rows']:,}".replace(",", "."))
    with c2: metric_card("Fechas de registro", str(quality["dates"]))
    with c3: metric_card("Meses de cobertura", str(quality["months"]))
    st.write(f"**Dataset:** {ANALYSIS['meta']['datasetName']}.")
    st.write(f"**Periodo:** {quality['firstDate']} a {quality['lastDate']}.")
    st.write(f"**Licencia reportada:** {ANALYSIS['meta']['license']}.")
    st.markdown(f"Consulta la [fuente oficial de datos abiertos]({SOURCE_URL}) y el [repositorio técnico]({REPO_URL}).")
    st.markdown("### Rol de los algoritmos")
    st.markdown("| Algoritmo | Función en el caso |\n|---|---|\n| **K-Means** | Agrupa productos en perfiles de volatilidad mediante distancias sobre variables estandarizadas. |\n| **AGNES** | Construye agrupaciones jerárquicas; se comparan los enlaces Ward y Average. |\n| **KNN** | Valida si las etiquetas generadas por K-Means son reproducibles a partir de los indicadores. No descubre grupos por sí solo. |")

# ─────────────────────────────────────────────────────────────────────────────
# EXPLORADOR DE DATOS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Explorador de datos":
    section_intro("Explorador de precios", "Busca productos, compara los precios minoristas y mayoristas y revisa indicadores de calidad y comportamiento.")
    q1,q2 = st.columns([1.2,1])
    with q1: query = st.text_input("Buscar producto", placeholder="Ej. tomate, arroz, papa...")
    with q2: category = st.selectbox("Filtrar categoría", ["Todas"] + ANALYSIS["categories"])
    filtered = [p for p in products if (category == "Todas" or p["category"] == category) and query.casefold() in p["name"].casefold()]
    st.caption(f"{len(filtered)} productos encontrados de {len(products)}")
    if filtered:
        names = [p["name"] for p in filtered]
        selected_name = st.selectbox("Producto para inspección", names)
        product = next(p for p in filtered if p["name"] == selected_name)
        col1,col2,col3,col4 = st.columns(4)
        with col1: metric_card("Categoría", product["category"])
        with col2: metric_card("Registros minoristas", str(product["nRetail"]))
        with col3: metric_card("Mediana minorista", money(product["medianRetail"]))
        with col4: metric_card("Rango minorista", f"{money(product['minRetail'])} – {money(product['maxRetail'])}")
        series = pd.DataFrame(product["series"], columns=["Fecha", "Minorista", "Mayorista"])
        series["Fecha"] = pd.to_datetime(series["Fecha"])
        price_choice = st.multiselect("Series visibles", ["Minorista", "Mayorista"], default=["Minorista", "Mayorista"])
        long = series.melt(id_vars="Fecha", value_vars=price_choice, var_name="Canal", value_name="Precio") if price_choice else pd.DataFrame()
        if not long.empty:
            fig = px.line(long, x="Fecha", y="Precio", color="Canal", markers=False, title=f"Evolución de precios · {selected_name}", color_discrete_map={"Minorista":"#d9774f","Mayorista":"#2b7657"})
            fig.update_layout(height=390, margin=dict(l=10,r=10,t=50,b=10), yaxis_title="Precio registrado (S/)", xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Indicadores del producto")
        feat = scenarios["base"]["products"][product["id"]]["features"]
        f1,f2,f3,f4,f5,f6 = st.columns(6)
        with f1: metric_card("CV minorista", pct(feat["cvRetail"]))
        with f2: metric_card("Vol. minorista", pct(feat["volRetail"]))
        with f3: metric_card("Frecuencia picos", pct(feat["spikeRate"]))
        with f4: metric_card("Rango p90/p10", f"{fmt_num(feat['rangeRatio'])}×")
        with f5: metric_card("Amplitud estacional", pct(pow(2.718281828,feat["seasonalAmp"])-1))
        with f6: metric_card("Vol. mayorista", pct(feat["volWholesale"]))
    else:
        st.info("No hay productos que coincidan con los filtros.")

    st.subheader("Calidad y cobertura del dataset")
    q1,q2,q3,q4 = st.columns(4)
    with q1: metric_card("Precios en cero", str(quality["zeroRetail"] + quality["zeroWholesale"]))
    with q2: metric_card("Duplicados producto-fecha", str(quality["duplicateProductDate"]))
    with q3: metric_card("Celdas nulas", str(quality["nullRetail"] + quality["nullWholesale"]))
    with q4: metric_card("Productos con brechas", str(len(quality["productsWithGaps"])))
    st.dataframe(pd.DataFrame(quality["productsWithGaps"]).rename(columns={"name":"Producto","nRetail":"Registros minoristas","firstDate":"Primera fecha","lastDate":"Última fecha"}), use_container_width=True, hide_index=True)
    st.markdown("### Indicadores promedio por categoría")
    cat = pd.DataFrame(ANALYSIS["categorySummary"])
    metric_name = st.selectbox("Indicador", ["CV minorista", "Volatilidad semanal", "Frecuencia de picos", "Amplitud estacional"], index=0)
    column_map = {"CV minorista":"avgCvRetail", "Volatilidad semanal":"avgVolRetail", "Frecuencia de picos":"avgSpikeRate", "Amplitud estacional":"avgSeasonalAmpPct"}
    value_col = column_map[metric_name]
    fig = px.bar(cat.sort_values(value_col,ascending=True), x=value_col, y="category", orientation="h", text=value_col, title=f"{metric_name} promedio por categoría", color_discrete_sequence=["#4d896d"])
    fig.update_layout(height=380, margin=dict(l=10,r=10,t=50,b=10), xaxis_title=metric_name, yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Ver tabla completa de productos"):
        st.dataframe(pd.DataFrame([{k:p[k] for k in ["name","category","unitRetail","unitWholesale","nRetail","medianRetail","minRetail","maxRetail"]} for p in filtered]).rename(columns={"name":"Producto","category":"Categoría","unitRetail":"Unidad minorista","unitWholesale":"Unidad mayorista","nRetail":"N minorista","medianRetail":"Mediana minorista","minRetail":"Mínimo","maxRetail":"Máximo"}), use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# METODOLOGÍA
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Metodología":
    section_intro("Metodología", "Etapas del pipeline analítico y decisiones aplicadas al tratamiento de precios y variables de volatilidad.")
    stages = [
        ("01 · Ingesta y auditoría", "Se parte del archivo de precios del Mercado Modelo de Piura. Se verifican dimensiones, cobertura temporal, registros por producto y canal, valores en cero, nulos y duplicados."),
        ("02 · Limpieza", "Los precios iguales a cero se interpretan como valores faltantes. No se imputan precios para evitar introducir variaciones artificiales. Se identifican productos con cobertura parcial."),
        ("03 · Ingeniería de variables", "Se calculan seis indicadores relativos: CV minorista, volatilidad semanal minorista, frecuencia de picos, rango p90/p10, amplitud estacional y volatilidad mayorista."),
        ("04 · Escalado diferencial", "Las variables se transforman según su distribución (raíz cuadrada o logaritmo cuando corresponde) y se estandarizan con z-score antes de calcular distancias. Esto evita que las escalas originales dominen el agrupamiento."),
        ("05 · Modelado", "K-Means se evalúa para K=2…10. AGNES se compara con enlaces Ward y Average. PCA se utiliza para visualizar la estructura en dos dimensiones, no para asignar los grupos."),
        ("06 · Validación y robustez", "KNN se evalúa con leave-one-out sobre las etiquetas de K-Means. El pipeline se compara en tres escenarios: base, winsorizado p5–p95 y robusto (exclusión de observaciones atípicas)."),
    ]
    for title, body in stages:
        with st.expander(title, expanded=True):
            st.write(body)
    st.subheader("Variables utilizadas")
    st.dataframe(pd.DataFrame(ANALYSIS["meta"]["features"])[["short","label","hint"]].rename(columns={"short":"Variable","label":"Nombre completo","hint":"Interpretación"}), use_container_width=True, hide_index=True)
    st.subheader("Matriz de correlación de las variables de volatilidad")
    feature_keys = [item["key"] for item in ANALYSIS["meta"]["features"]]
    feature_names = [item["short"] for item in ANALYSIS["meta"]["features"]]
    matrix_data = pd.DataFrame([{key: item["features"].get(key) for key in feature_keys} for item in scenarios["base"]["products"]])
    corr = matrix_data.corr(method="pearson")
    corr.index = feature_names
    corr.columns = feature_names
    heat = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdYlGn", aspect="auto", title="Correlación de Pearson entre features (escenario base)")
    heat.update_layout(height=500, margin=dict(l=10,r=10,t=55,b=10))
    st.plotly_chart(heat, use_container_width=True)
    st.caption("La matriz se calcula sobre las seis features por producto ya almacenadas en los resultados del pipeline. Correlación alta entre variables puede implicar información redundante y debe considerarse al interpretar distancias y componentes principales.")
    st.subheader("Escenarios de tratamiento de valores atípicos")
    st.dataframe(pd.DataFrame(ANALYSIS["meta"]["scenarios"])[["short","name","description"]].rename(columns={"short":"Escenario","name":"Tratamiento","description":"Descripción"}), use_container_width=True, hide_index=True)
    st.markdown("<div class='warn'><b>Nota para el informe:</b> el repositorio documenta los resultados y las transformaciones. La matriz de correlación y los tiempos de ejecución en segundos no están incluidos en el JSON de resultados; deben calcularse y medirse sobre la ejecución del pipeline si la rúbrica exige reportarlos. No se han inventado valores para completar esos apartados.</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LABORATORIO DE CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Laboratorio ML":
    section_intro("Laboratorio de Machine Learning", "Cambia el escenario, el algoritmo y el número de grupos para inspeccionar cómo se modifica la segmentación.")
    top1,top2,top3 = st.columns([1.2,1,1])
    with top1:
        sid = st.selectbox("Escenario", ["base","winsor","robust"], format_func=scenario_label)
    with top2:
        model = st.selectbox("Algoritmo", ["K-Means","AGNES · Ward","AGNES · Average"])
    with top3:
        k = st.select_slider("Número de grupos (K)", options=list(range(2,11)), value=4)
    sc = scenarios[sid]
    labels = get_model_labels(sc, model, k)
    sil = get_silhouette(sc, model, k)
    counts = pd.Series(labels).value_counts().reindex(range(k),fill_value=0).sort_index()
    m1,m2,m3,m4 = st.columns(4)
    with m1: metric_card("Silueta del modelo", fmt_num(sil,3))
    with m2: metric_card("Grupos", str(k))
    with m3: metric_card("Productos", str(len(labels)))
    with m4: metric_card("Grupo mayor", str(int(counts.max())))
    st.caption(ANALYSIS["meta"]["scenarios"][["base","winsor","robust"].index(sid)]["description"])

    tab1,tab2,tab3 = st.tabs(["Mapa PCA", "Evaluación de K", "Asignación de productos"])
    with tab1:
        coords = sc["products"]
        scatter = pd.DataFrame({"Producto":[p["name"] for p in products],"Categoría":[p["category"] for p in products],"PC1":[p["pca"][0] for p in coords],"PC2":[p["pca"][1] for p in coords],"Grupo": [cluster_label(x,k) for x in labels]})
        fig = px.scatter(scatter,x="PC1",y="PC2",color="Grupo",hover_name="Producto",hover_data=["Categoría"],title="Proyección PCA de productos según la asignación seleccionada",color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_traces(marker=dict(size=12, line=dict(width=1,color="white")))
        fig.update_layout(height=560,margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig,use_container_width=True)
        explained = ANALYSIS["scenarios"]["base"]["pca"]["explained"]
        st.caption(f"Varianza explicada: PC1 {pct(explained[0])} · PC2 {pct(explained[1])}. PCA se usa solo como visualización.")
    with tab2:
        ks=list(range(2,11))
        metric_rows=[]
        for kk in ks:
            metric_rows.append({"K":kk,"K-Means":sc["kmeans"]["byK"][str(kk)]["silhouette"],"AGNES Ward":sc["agnes"]["ward"]["byK"][str(kk)]["silhouette"],"AGNES Average":sc["agnes"]["average"]["byK"][str(kk)]["silhouette"]})
        met=pd.DataFrame(metric_rows).melt(id_vars="K",var_name="Modelo",value_name="Silueta")
        fig=px.line(met,x="K",y="Silueta",color="Modelo",markers=True,title="Comparación de silueta por número de grupos")
        fig.update_layout(height=380,margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig,use_container_width=True)
        if model == "K-Means":
            inertia=pd.DataFrame([{"K":kk,"Inercia":sc["kmeans"]["byK"][str(kk)]["inertia"]} for kk in ks])
            fig2=px.line(inertia,x="K",y="Inercia",markers=True,title="Método del codo · Inercia K-Means")
            fig2.update_traces(line_color="#d9774f")
            fig2.update_layout(height=330,margin=dict(l=10,r=10,t=50,b=10))
            st.plotly_chart(fig2,use_container_width=True)
        st.dataframe(pd.DataFrame({"Grupo":[cluster_label(i,k) for i in range(k)],"Productos":counts.values}),use_container_width=True,hide_index=True)
    with tab3:
        data=feature_frame(ANALYSIS,sc,labels)
        f1,f2=st.columns([1,1])
        with f1: search_product=st.text_input("Filtrar por producto",key="cluster_search")
        with f2: cat_filter=st.selectbox("Categoría",["Todas"]+ANALYSIS["categories"],key="cluster_cat")
        if search_product:
            data=data[data["Producto"].str.contains(search_product,case=False,na=False)]
        if cat_filter!="Todas":
            data=data[data["Categoría"]==cat_filter]
        st.dataframe(data,use_container_width=True,hide_index=True)
        st.download_button("Descargar asignación CSV",data.to_csv(index=False).encode("utf-8-sig"),file_name=f"canastavigia_{sid}_{model.lower().replace(' ','_')}_k{k}.csv",mime="text/csv")

    st.subheader("Comparación de algoritmos · escenario seleccionado")
    comparison=[]
    for mdl in ["K-Means","AGNES · Ward","AGNES · Average"]:
        comparison.append({"Modelo":mdl,"Silueta":get_silhouette(sc,mdl,k)})
    st.dataframe(pd.DataFrame(comparison).sort_values("Silueta",ascending=False),use_container_width=True,hide_index=True)
    knn=sc["knn"]["byK"][str(k)]
    comp=sc["comparison"]["byK"][str(k)]
    x1,x2,x3,x4=st.columns(4)
    with x1: metric_card("KNN · Accuracy",pct(knn["accuracy"]))
    with x2: metric_card("KNN · Macro F1",fmt_num(knn["macroF1"],3))
    with x3: metric_card("K-Means vs Ward · ARI",fmt_num(comp["ariKmWard"],3))
    with x4: metric_card("K-Means vs Ward · NMI",fmt_num(comp["nmiKmWard"],3))
    st.markdown("<div class='note'><b>Interpretación:</b> KNN valida la separabilidad de las etiquetas generadas por K-Means mediante leave-one-out. Su accuracy no debe confundirse con una exactitud supervisada frente a una verdad terreno externa.</div>",unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SENSIBILIDAD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Sensibilidad y robustez":
    section_intro("Sensibilidad y robustez", "Evalúa cuánto cambian los grupos al mantener, recortar o excluir observaciones atípicas.")
    assignments=pd.DataFrame(ANALYSIS["sensitivity"]["productAssignments"])
    stable=int(assignments["stable"].sum())
    a,b,c,d=st.columns(4)
    with a: metric_card("Productos estables",f"{stable}/51")
    with b: metric_card("Cambian en al menos un escenario",str(51-stable))
    with c: metric_card("ARI base vs winsor",fmt_num(ANALYSIS["sensitivity"]["pairs"][0]["ariKmeans"],3))
    with d: metric_card("ARI base vs robust",fmt_num(ANALYSIS["sensitivity"]["pairs"][1]["ariKmeans"],3))
    pair_df=pd.DataFrame([{ "Comparación":f"{scenario_label(p['from'])} → {scenario_label(p['to'])}","ARI K-Means":p["ariKmeans"],"NMI K-Means":p["nmiKmeans"],"ARI AGNES Ward":p["ariAgnesWard"],"Productos que cambian":p["changedCount"],"Porcentaje que cambia":p["changedPct"]} for p in ANALYSIS["sensitivity"]["pairs"]])
    st.subheader("Comparación de estabilidad para K=4")
    st.dataframe(pair_df,use_container_width=True,hide_index=True)
    ari_plot=pair_df.melt(id_vars="Comparación",value_vars=["ARI K-Means","NMI K-Means","ARI AGNES Ward"],var_name="Índice",value_name="Valor")
    fig=px.bar(ari_plot,x="Comparación",y="Valor",color="Índice",barmode="group",title="Acuerdo entre escenarios (ARI y NMI)")
    fig.update_layout(height=350,margin=dict(l=10,r=10,t=50,b=10),yaxis_range=[0,1])
    st.plotly_chart(fig,use_container_width=True)
    st.subheader("Productos que conservan o cambian de grupo")
    status=st.radio("Mostrar",["Todos","Estables","Cambian de grupo"],horizontal=True)
    view=assignments.copy()
    if status=="Estables": view=view[view["stable"]]
    elif status=="Cambian de grupo": view=view[~view["stable"]]
    view["Estado"]=view["stable"].map({True:"Estable",False:"Cambia"})
    st.dataframe(view.rename(columns={"name":"Producto","category":"Categoría","base":"Grupo base","winsor":"Grupo winsorizado","robust":"Grupo robusto"})[["Producto","Categoría","Grupo base","Grupo winsorizado","Grupo robusto","Estado"]],use_container_width=True,hide_index=True)
    st.download_button("Descargar análisis de estabilidad",view.to_csv(index=False).encode("utf-8-sig"),file_name="canastavigia_estabilidad.csv",mime="text/csv")
    st.markdown("<div class='warn'><b>Conclusión de robustez:</b> la estructura gruesa de K=2 muestra mayor estabilidad ante el tratamiento de valores atípicos. La partición K=4 es útil como tipología operativa exploratoria, pero debe interpretarse con cautela porque menos de la mitad de los productos permanece en el mismo grupo en los tres escenarios.</div>",unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONCLUSIONES
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Conclusiones":
    section_intro("Conclusiones y decisiones de arquitectura", "Síntesis de los hallazgos, alcance del modelo y condiciones para una implementación responsable.")
    st.subheader("Resumen de rendimiento disponible")
    base=scenarios["base"]
    rows=[]
    complexity = {
        "K-Means": ("O(n · k · i · d)", "Media"),
        "AGNES · Ward": ("Clásico: O(n³) tiempo / O(n²) memoria", "Media-alta"),
        "AGNES · Average": ("Clásico: O(n³) tiempo / O(n²) memoria", "Media-alta"),
        "KNN (validación)": ("Entrenamiento mínimo; inferencia O(n · d) por consulta", "Alta"),
    }
    for name,model in [("K-Means","K-Means"),("AGNES · Ward","AGNES · Ward"),("AGNES · Average","AGNES · Average")]:
        comp_time, explain = complexity[name]
        rows.append({"Algoritmo":name,"Silueta K=4":fmt_num(get_silhouette(base,model,4),3),"Accuracy": "No aplica*","Precisión": "No aplica*","Recall":"No aplica*","F1":"No aplica*","Tiempo real (s)":"No medido","Complejidad teórica":comp_time,"Explicabilidad":explain})
    knn=base["knn"]["byK"]["4"]
    comp_time, explain = complexity["KNN (validación)"]
    rows.append({"Algoritmo":"KNN (validación)","Silueta K=4":"—","Accuracy":pct(knn["accuracy"]),"Precisión":"No disponible","Recall":"No disponible","F1":fmt_num(knn["macroF1"],3),"Tiempo real (s)":"No medido","Complejidad teórica":comp_time,"Explicabilidad":explain})
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    st.caption("* K-Means y AGNES son algoritmos no supervisados: Accuracy, precisión, Recall y F1 requieren etiquetas de referencia externas. La complejidad temporal indicada es teórica y depende de la implementación; el archivo fuente no conserva mediciones de ejecución en segundos.")
    st.markdown("<div class='warn'><b>Transparencia de métricas:</b> el análisis publicado no almacena tiempos de entrenamiento/inferencia, precisión y recall de KNN, ni etiquetas externas de referencia. En clustering no supervisado, accuracy, precisión y recall no son métricas directas sin una verdad terreno. Estos campos se señalan como no disponibles, en lugar de inventar resultados.</div>",unsafe_allow_html=True)

    st.subheader("Decisiones para un despliegue responsable")
    st.markdown("**1. Modelo recomendado.** Mantener K-Means con K=4 como tipología operativa exploratoria y reportar K=2 como alerta de estructura gruesa más robusta. AGNES Ward aporta contraste jerárquico; KNN sirve como validación complementaria, no como sustituto del agrupamiento.")
    st.markdown("**2. Arquitectura.** Separar ingesta de datos, validación de calidad, construcción de indicadores, ejecución del pipeline ML y capa de visualización. Versionar los datos y los parámetros; registrar fecha de actualización, métricas y cambios de asignación.")
    st.markdown("**3. Operación.** Ejecutar controles cuando falten observaciones, cambien unidades o se degrade la cobertura. No emitir alertas de política pública basadas únicamente en una variación del precio sin revisar calidad, contexto y cobertura.")
    st.markdown("**4. Límites.** Los clusters son descriptivos y no demuestran causalidad climática o económica. No se incorporan variables climáticas, y existen unidades heterogéneas y coberturas parciales para algunos productos.")
    st.subheader("Descargas y trazabilidad")
    st.markdown(f"- [Repositorio del proyecto]({REPO_URL})\n- [Dataset fuente de Datos Abiertos]({SOURCE_URL})\n- [Resultados analíticos JSON]({DATA_URL})")
    try:
        csv_response=requests.get(CSV_URL,timeout=20)
        if csv_response.ok:
            st.download_button("Descargar dataset original CSV",csv_response.content,file_name="mimercado_dataset.csv",mime="text/csv")
    except requests.RequestException:
        st.caption("La descarga directa del CSV no está disponible en este momento; puedes obtenerlo desde el repositorio.")

st.divider()
st.caption("CanastaVigía · Adaptación académica a Streamlit · Resultados analíticos atribuidos al repositorio de origen y al Gobierno Regional de Piura.")
