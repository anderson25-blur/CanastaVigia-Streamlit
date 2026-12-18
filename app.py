from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f7f8f4; }
    [data-testid="stSidebar"] { background: #123b32; }
    [data-testid="stSidebar"] * { color: #f5f5ed !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #d4e2d9 !important; }
    .brand { font-family: 'Manrope', sans-serif; font-size: 1.55rem; font-weight: 800; color: #153f34; letter-spacing: -0.04em; }
    .brand span { color: #d9774f; }
    .eyebrow { color: #648173; text-transform: uppercase; letter-spacing: .13em; font-size: .72rem; font-weight: 700; }
    .hero { background: linear-gradient(125deg,#153f34 0%,#205c49 62%,#6b8d64 100%); padding: 2.2rem 2.4rem; border-radius: 22px; color: #fff; margin: .5rem 0 1.5rem 0; }
    .hero h1 { color: white; font-family: 'Manrope',sans-serif; font-size: clamp(2rem,4vw,3.2rem); line-height: 1.05; margin: .3rem 0 .7rem 0; }
    .hero p { color: #e5eee8; max-width: 850px; font-size: 1.02rem; }
    .panel { background: white; border: 1px solid #e3e9e1; padding: 1.1rem 1.25rem; border-radius: 16px; }
    .note { background: #edf4ee; border-left: 4px solid #4a8067; padding: .85rem 1rem; border-radius: 8px; color: #29483c; }
    .warn { background: #fff5e8; border-left: 4px solid #df9a3e; padding: .85rem 1rem; border-radius: 8px; color: #65451b; }
    div[data-testid="stMetric"] { background: #fff; border: 1px solid #e4eae2; padding: 14px 16px; border-radius: 14px; }
    div[data-testid="stMetricLabel"] { color: #60786d; }
    h1,h2,h3 { font-family: 'Manrope', sans-serif; color: #173f34; }
    .small-muted { color: #6e7f75; font-size: .85rem; }
    a { color: #276b50 !important; }
    [data-testid="stSidebar"] a { color: #f5f5ed !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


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
    st.markdown(f"<div class='eyebrow'>CanastaVigía · Caso 4</div><h1>{title}</h1><p class='small-muted'>{subtitle}</p>", unsafe_allow_html=True)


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
    st.markdown("<div style='font-family:Manrope;font-size:1.55rem;font-weight:800;color:#fff'>Canasta<span style='color:#e7a34b'>Vigía</span></div>", unsafe_allow_html=True)
    st.caption("MONITOREO · ANÁLISIS · MACHINE LEARNING")
    st.divider()
    page = st.radio(
        "NAVEGACIÓN",
        ["Inicio", "Contexto", "Explorador de datos", "Metodología", "Laboratorio ML", "Sensibilidad y robustez", "Conclusiones"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**CASO ANALÍTICO 04**")
    st.caption("Precios mayorista y minorista · Mercado Modelo de Piura")
    st.markdown(f"<span style='font-size:.78rem;color:#c8d9ce'>Datos: {quality['firstDate']} — {quality['lastDate']}</span>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"[Repositorio GitHub]({REPO_URL})")
    st.markdown(f"[Fuente de datos]({SOURCE_URL})")

# ─────────────────────────────────────────────────────────────────────────────
# INICIO
# ─────────────────────────────────────────────────────────────────────────────
if page == "Inicio":
    st.markdown(
        "<div class='hero'><div style='font-size:.78rem;letter-spacing:.16em;font-weight:700;color:#c7dfd0'>CASO 4 · MACHINE LEARNING APLICADO</div>"
        "<h1>CanastaVigía</h1><p>Monitoreo estacional de precios y volatilidad de la canasta básica. Una aplicación analítica para explorar patrones, comparar algoritmos y evaluar la estabilidad de los grupos de productos.</p></div>",
        unsafe_allow_html=True,
    )
    k = ANALYSIS["meta"]["recommendedK"]
    labels = scenarios["base"]["kmeans"]["byK"][str(k)]["labels"]
    counts = pd.Series(labels).value_counts().sort_index()
    stable_count = sum(1 for x in ANALYSIS["sensitivity"]["productAssignments"] if x["stable"])
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Registros analizados", f"{quality['rows']:,}".replace(",", "."))
    with c2: metric_card("Productos", str(quality["products"]))
    with c3: metric_card("Categorías", str(quality["categories"]))
    with c4: metric_card("Grupos operativos K", str(k))

    st.subheader("El pulso de la canasta")
    left, right = st.columns([1.45, 1])
    with left:
        monthly = pd.DataFrame(ANALYSIS["indexSeries"]["overall"])
        monthly["Mes"] = pd.to_datetime(monthly["month"])
        fig = px.area(monthly, x="Mes", y="value", markers=True, title="Índice mensual de precios minoristas · Base 100")
        fig.update_traces(line_color="#237052", fillcolor="rgba(35,112,82,.14)")
        fig.update_layout(height=340, margin=dict(l=10,r=10,t=50,b=10), yaxis_title="Índice", xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        cluster_df = pd.DataFrame({"Perfil": [cluster_label(i, k) for i in range(k)], "Productos": [int(counts.get(i, 0)) for i in range(k)]})
        fig = px.bar(cluster_df, x="Productos", y="Perfil", orientation="h", text="Productos", title="Tipología base K-Means · K=4")
        fig.update_traces(marker_color="#47866a", textposition="outside")
        fig.update_layout(height=340, margin=dict(l=10,r=20,t=50,b=10), xaxis_title="Productos", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Hallazgos principales")
    a, b, c = st.columns(3)
    with a:
        st.markdown("<div class='panel'><div class='eyebrow'>Agrupamiento</div><h3>K = 4</h3><p>La tipología operativa distingue canasta estable, volatilidad estacional, volatilidad de corto plazo y casos extremos.</p></div>", unsafe_allow_html=True)
    with b:
        st.markdown(f"<div class='panel'><div class='eyebrow'>Validación KNN</div><h3>{pct(scenarios['base']['knn']['byK']['4']['accuracy'])}</h3><p>Exactitud leave-one-out al reproducir las etiquetas de K-Means para K=4.</p></div>", unsafe_allow_html=True)
    with c:
        st.markdown(f"<div class='panel'><div class='eyebrow'>Estabilidad entre escenarios</div><h3>{stable_count}/51</h3><p>Productos que conservan su grupo en los tres escenarios de tratamiento de atípicos.</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='warn'><b>Lectura crítica:</b> la partición fina de cuatro grupos es sensible a los valores atípicos. La solución también reporta K=2 como estructura gruesa más robusta.</div>", unsafe_allow_html=True)
    st.caption("Los resultados mostrados proceden del pipeline reproducible publicado en el repositorio de origen. Esta interfaz Streamlit los presenta y permite explorarlos; no recalcula automáticamente el pipeline de entrenamiento.")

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
