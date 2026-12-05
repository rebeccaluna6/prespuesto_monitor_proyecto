from __future__ import annotations

import json
import math
import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from prepare_data import CATEGORICAL_FEATURES
from train_model import NUMERIC_FEATURES

from io import BytesIO
from datetime import datetime
from html import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "presupuesto_limpio.csv.gz"
MODEL_PATH = ROOT / "models" / "modelo_presupuesto.joblib"
METRICS_PATH = ROOT / "models" / "metricas.json"
SOURCE_URL = "https://www.datos.gob.mx/dataset/presupuesto_egresos_federacion_avance_gasto_trimestre"
COLORS = ["#61d4c3", "#f1b95c", "#f47f70"]

st.set_page_config(
    page_title="Monitor del Presupuesto Público",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

def crear_reporte_pdf(data):
    buffer = BytesIO()

    documento = SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        rightMargin=35,
        leftMargin=35,
        topMargin=35,
        bottomMargin=35,
    )

    estilos = getSampleStyleSheet()
    estilo_titulo = ParagraphStyle(
        "TituloReporte",
        parent=estilos["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#12304A"),
        fontSize=18,
        spaceAfter=16,
    )
    estilo_texto = estilos["BodyText"]
    estilo_tabla = ParagraphStyle(
        "TextoTabla",
        parent=estilo_texto,
        fontSize=8,
        leading=10,
    )

    modificado = pd.to_numeric(data["monto_modificado"], errors="coerce").fillna(0)
    pagado = pd.to_numeric(data["monto_pagado"], errors="coerce").fillna(0)

    total_modificado = modificado.sum()
    total_pagado = pagado.sum()
    porcentaje_pagado = (
        total_pagado / total_modificado * 100 if total_modificado > 0 else 0
    )

    contenido = [
        Paragraph("Reporte del presupuesto consultado", estilo_titulo),
        Paragraph(
            f"Generado el {datetime.now().strftime('%d/%m/%Y %H:%M')}",
            estilo_texto,
        ),
        Spacer(1, 10),
        Paragraph(f"Registros incluidos: {len(data):,}", estilo_texto),
        Paragraph(f"Monto modificado: ${total_modificado:,.2f}", estilo_texto),
        Paragraph(f"Monto pagado: ${total_pagado:,.2f}", estilo_texto),
        Paragraph(f"Pagado respecto al modificado: {porcentaje_pagado:.2f}%", estilo_texto),
        Spacer(1, 16),
        Paragraph("Resumen por función de gobierno", estilos["Heading2"]),
        Spacer(1, 6),
    ]

    resumen = (
        data.assign(
            monto_modificado=modificado,
            monto_pagado=pagado,
        )
        .groupby("desc_funcion", as_index=False)[
            ["monto_modificado", "monto_pagado"]
        ]
        .sum()
        .sort_values("monto_pagado", ascending=False)
        .head(12)
    )

    filas = [[
        "Función de gobierno",
        "Monto modificado",
        "Monto pagado",
    ]]

    for _, fila in resumen.iterrows():
        filas.append([
            Paragraph(escape(str(fila["desc_funcion"])), estilo_tabla),
            f"${fila['monto_modificado']:,.2f}",
            f"${fila['monto_pagado']:,.2f}",
        ])

    tabla = Table(filas, colWidths=[430, 145, 145], repeatRows=1)
    tabla.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12304A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F1F5F9")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))

    contenido.append(tabla)
    documento.build(contenido)

    return buffer.getvalue()

@st.cache_data(show_spinner="Cargando los datos presupuestarios…")
def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH, compression="gzip", low_memory=False)
    numeric = [
        "monto_aprobado",
        "monto_modificado",
        "monto_aprobado_mensual",
        "monto_modificado_mensual",
        "monto_pagado",
        "avance_pct",
    ]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def million_pesos(value: float) -> str:
    return f"${value / 1_000_000:,.1f} M"


def percent(value: float) -> str:
    return f"{value:,.1f}%"


def get_secret_key() -> str | None:
    try:
        value = st.secrets.get("GROQ_API_KEY")
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def get_groq_client_and_model():
    api_key = get_secret_key()
    if not api_key:
        return None, None, "Falta configurar GROQ_API_KEY."
    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        response = client.models.list()
        blocked = ("whisper", "guard", "tts", "speech", "embed", "distil")
        active = [
            item.id
            for item in response.data
            if getattr(item, "active", True)
            and not any(token in item.id.lower() for token in blocked)
        ]
        if not active:
            return None, None, "Groq no devolvió modelos de texto activos para esta clave."
        preferred = ["openai/gpt-oss-20b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
        model_id = next((name for name in preferred if name in active), active[0])
        return client, model_id, None
    except Exception as exc:
        return None, None, f"No se pudo consultar Groq: {exc}"


def filtered_data(data: pd.DataFrame) -> pd.DataFrame:
    chosen_states = st.sidebar.multiselect(
        "Entidad federativa",
        sorted(data["entidad_federativa"].dropna().unique()),
        default=[],
        help="Deja vacío para incluir todas las entidades registradas.",
    )
    chosen_branches = st.sidebar.multiselect(
        "Ramo o institución", sorted(data["desc_ramo"].dropna().unique()), default=[]
    )
    chosen_chapters = st.sidebar.multiselect(
        "Capítulo de gasto", sorted(data["desc_capitulo"].dropna().unique()), default=[]
    )
    result = data.copy()
    if chosen_states:
        result = result[result["entidad_federativa"].isin(chosen_states)]
    if chosen_branches:
        result = result[result["desc_ramo"].isin(chosen_branches)]
    if chosen_chapters:
        result = result[result["desc_capitulo"].isin(chosen_chapters)]
    return result


def dashboard(data: pd.DataFrame) -> None:
    approved = data["monto_aprobado"].sum()
    modified = data["monto_modificado"].sum()
    paid = data["monto_pagado"].sum()
    execution = (paid / modified * 100) if modified else 0
    valid_rows = data["nivel_avance"].notna().sum()

    a, b, c, d = st.columns(4)
    a.metric("Presupuesto aprobado", million_pesos(approved), help="Suma de los registros del filtro actual.")
    b.metric("Presupuesto modificado", million_pesos(modified))
    c.metric("Gasto pagado", million_pesos(paid))
    d.metric("Pagado / modificado", percent(execution))
    st.caption(f"Registros en la selección: {len(data):,} · Registros aptos para clasificación: {valid_rows:,}")
    pdf_reporte = crear_reporte_pdf(data)

    st.download_button(
        label="Descargar reporte en PDF",
        data=pdf_reporte,
        file_name="reporte_presupuesto_consultado.pdf",
        mime="application/pdf",
        key="descargar_reporte_pdf",
        help="Descarga un resumen de los datos que corresponden a los filtros actuales.",
    )
        # Observaciones que se actualizan con los filtros seleccionados
    nacional = load_data()
    modificado_nacional = nacional["monto_modificado"].sum()
    pagado_nacional = nacional["monto_pagado"].sum()

    referencia_nacional = (
        pagado_nacional / modificado_nacional * 100
        if modificado_nacional
        else 0
    )

    avance_vs_referencia = execution - referencia_nacional

    entidades = data["entidad_federativa"].nunique()
    ramos = data["desc_ramo"].nunique()

    funciones = data.groupby("desc_funcion")["monto_modificado"].sum()

    if not funciones.empty:
        funcion_principal = funciones.idxmax()
        monto_funcion_principal = funciones.max()
        participacion_funcion = (
            monto_funcion_principal / modified * 100 if modified else 0
        )

    brecha = modified - paid

    with st.container(border=True):
        st.markdown("### Observaciones del presupuesto seleccionado")

        st.write(
            f"El filtro reúne **{len(data):,} registros**, "
            f"de **{entidades} entidades** y **{ramos} ramos o instituciones**."
        )

        st.write(
            f"El avance pagado de esta selección es **{execution:.1f}%**. "
            f"La referencia general del conjunto es **{referencia_nacional:.1f}%**; "
            f"la diferencia es de **{avance_vs_referencia:+.1f} puntos porcentuales**."
        )

        if not funciones.empty:
            st.write(
                f"La función con mayor presupuesto modificado es "
                f"**{funcion_principal}**, con **{million_pesos(monto_funcion_principal)}** "
                f"({participacion_funcion:.1f}% del presupuesto modificado de la selección)."
            )

        st.write(
            f"La diferencia entre presupuesto modificado y pagado es "
            f"**{million_pesos(brecha)}**. Esta diferencia, por sí sola, "
            f"no demuestra que el monto esté sin ejercer."
        )

        st.caption(
            "La referencia nacional es un punto de contexto general y puede incluir "
            "los registros de la selección. Los datos representan gasto federal "
            "asociado a entidades, no necesariamente el presupuesto propio de cada estado."
        )

    with st.expander("¿Cómo interpretar estos datos?"):
        st.markdown(
            "**Presupuesto aprobado:** monto autorizado originalmente."
            "\n\n"
            "**Presupuesto modificado:** monto actualizado después de los cambios "
            "presupuestarios. Se usa como referencia para calcular el avance."
            "\n\n"
            "**Gasto pagado:** monto que aparece como pagado en el corte de datos "
            "incluido en el archivo. No representa necesariamente el cierre anual."
            "\n\n"
            "**Porcentaje pagado:** se calcula como gasto pagado ÷ presupuesto "
            "modificado × 100."
            "\n\n"
            "**Brecha entre modificado y pagado:** es la diferencia entre esos montos. "
            "Por sí sola, no demuestra que el dinero esté sin ejercer."
            "\n\n"
            "**Referencia nacional:** sirve como contexto general y puede incluir "
            "los registros que tienes seleccionados; no es una comparación independiente."
            "\n\n"
            "**Alcance:** se analiza gasto federal asociado a entidades federativas, "
            "no necesariamente el presupuesto propio de cada gobierno estatal."
            "\n\n"
            "**Niveles del modelo:** “Rezago”, “En rango” y “Avance alto” son bandas "
            "definidas para este proyecto; no son categorías oficiales de la SHCP."
        )    
        
        left, right = st.columns(2)
        with left:
            state = (
            data.groupby("entidad_federativa", as_index=False)[["monto_modificado", "monto_pagado"]]
            .sum()
            .sort_values("monto_pagado", ascending=False)
            .head(12)
        )
        state_long = state.melt(
            id_vars="entidad_federativa",
            value_vars=["monto_modificado", "monto_pagado"],
            var_name="momento",
            value_name="monto",
        )
        state_long["momento"] = state_long["momento"].map(
            {"monto_modificado": "Modificado", "monto_pagado": "Pagado"}
        )
        state_long["monto_millones"] = state_long["monto"] / 1_000_000
        fig = px.bar(
            state_long,
            x="monto_millones",
            y="entidad_federativa",
            color="momento",
            barmode="group",
            orientation="h",
            title="Presupuesto modificado y pagado por entidad",
            labels={"monto_millones": "Millones de pesos", "entidad_federativa": "Entidad", "momento": "Momento"},
            color_discrete_map={"Modificado": "#56657b", "Pagado": "#61d4c3"},
        )
        fig.update_xaxes(title="Millones de pesos", tickformat=",.0f", tickprefix="$", exponentformat="none")
        fig.update_traces(hovertemplate="%{y}<br>%{fullData.name}: $%{x:,.1f} M<extra></extra>")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, legend_title_text="")
        with st.container(border=True):
            st.plotly_chart(fig, use_container_width=True)

    with right:
        function = (
            data.groupby("desc_funcion", as_index=False)[["monto_modificado", "monto_pagado"]]
            .sum()
            .sort_values("monto_modificado", ascending=False)
            .head(10)
        )
        function_long = function.melt(
            id_vars="desc_funcion",
            value_vars=["monto_modificado", "monto_pagado"],
            var_name="momento",
            value_name="monto",
        )
        function_long["momento"] = function_long["momento"].map(
            {"monto_modificado": "Modificado", "monto_pagado": "Pagado"}
        )
        function_long["monto_millones"] = function_long["monto"] / 1_000_000
        fig2 = px.bar(
            function_long,
            x="monto_millones",
            y="desc_funcion",
            color="momento",
            barmode="group",
            orientation="h",
            title="Montos por función de gobierno",
            labels={"monto_millones": "Millones de pesos", "desc_funcion": "Función", "momento": "Momento"},
            color_discrete_map={"Modificado": "#56657b", "Pagado": "#f1b95c"},
        )
        fig2.update_xaxes(title="Millones de pesos", tickformat=",.0f", tickprefix="$", exponentformat="none")
        fig2.update_traces(hovertemplate="%{y}<br>%{fullData.name}: $%{x:,.1f} M<extra></extra>")
        fig2.update_layout(yaxis={"categoryorder": "total ascending"}, legend_title_text="")
    with st.container(border=True):
        st.plotly_chart(fig2, use_container_width=True)

    class_counts = data["nivel_avance"].value_counts().reindex(["Rezago", "En rango", "Avance alto"], fill_value=0)
    pie_data = class_counts.rename_axis("nivel").reset_index(name="registros")
    fig3 = px.pie(
        pie_data,
        names="nivel",
        values="registros",
        hole=0.58,
        title="Clasificación del avance del gasto",
        color="nivel",
        color_discrete_map={"Rezago": "#f47f70", "En rango": "#f1b95c", "Avance alto": "#61d4c3"},
    )
    fig3.update_traces(textposition="inside", textinfo="percent+label")
    with st.container(border=True):
        st.plotly_chart(fig3, use_container_width=True)


def model_view(data: pd.DataFrame, metrics: dict) -> None:
    st.subheader("Clasificador de avance presupuestario")
    st.write(
        "El modelo estima la categoría de avance de una partida a partir de su entidad, institución, función, capítulo y montos presupuestarios. "
        "El monto pagado se usa para construir la etiqueta histórica, pero no se entrega como entrada al modelo."
    )
    met1, met2, met3 = st.columns(3)
    met1.metric("Exactitud en prueba", f"{metrics['accuracy_percent']:.2f}%")
    met2.metric("Registros etiquetados", f"{metrics['rows_total']:,}")
    met3.metric("Datos de prueba", f"{metrics['rows_test']:,}")
    st.info(
        "Bandas definidas para este proyecto: Rezago < 15%; En rango 15–35%; Avance alto > 35% del presupuesto modificado pagado. "
        "Son criterios analíticos del proyecto, no categorías oficiales de la SHCP."
    )

    st.markdown("#### Prueba una clasificación")
    base = data[data["nivel_avance"].notna()]
    if base.empty:
        st.warning("No hay registros válidos en los filtros actuales. Limpia o amplía los filtros para clasificar.")
        return
    with st.form("prediction_form"):
        state = st.selectbox("Entidad federativa", sorted(base["entidad_federativa"].unique()))
        branch = st.selectbox("Ramo o institución", sorted(base["desc_ramo"].unique()))
        col1, col2 = st.columns(2)
        with col1:
            group = st.selectbox("Grupo funcional", sorted(base["desc_gpo_funcional"].unique()))
            function = st.selectbox("Función", sorted(base["desc_funcion"].unique()))
            chapter = st.selectbox("Capítulo de gasto", sorted(base["desc_capitulo"].unique()))
            expense_type = st.selectbox("Tipo de gasto", sorted(base["desc_tipogasto"].unique()))
            program_type = st.selectbox("Clasificación del gasto", sorted(base["tipo_gasto"].unique()))
        with col2:
            approved = st.number_input("Monto aprobado (pesos)", min_value=0.0, value=1000000.0, step=100000.0, format="%.2f")
            modified = st.number_input("Monto modificado (pesos)", min_value=1.0, value=1000000.0, step=100000.0, format="%.2f")
            approved_monthly = st.number_input("Aprobado mensual (pesos)", min_value=0.0, value=250000.0, step=50000.0, format="%.2f")
            modified_monthly = st.number_input("Modificado mensual (pesos)", min_value=0.0, value=250000.0, step=50000.0, format="%.2f")
        submitted = st.form_submit_button("Clasificar nivel de avance", type="primary", use_container_width=True)

    if submitted:
        row = {
            "entidad_federativa": state,
            "desc_ramo": branch,
            "desc_gpo_funcional": group,
            "desc_funcion": function,
            "desc_capitulo": chapter,
            "desc_tipogasto": expense_type,
            "tipo_gasto": program_type,
            "monto_aprobado": approved,
            "monto_modificado": modified,
            "monto_aprobado_mensual": approved_monthly,
            "monto_modificado_mensual": modified_monthly,
        }
        features = pd.DataFrame([row])[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
        for column in NUMERIC_FEATURES:
            value = pd.to_numeric(features[column], errors="coerce").fillna(0)
            features[column] = value.map(lambda item: 0 if item == 0 else math.copysign(math.log1p(abs(item)), item))
        model = load_model()
        label = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        classes = model.classes_.tolist()
        left, right = st.columns([1, 2])
        with left:
            st.metric("Resultado estimado", label)
            st.caption("La estimación es una clasificación estadística, no una auditoría del gasto.")
        with right:
            prob_frame = pd.DataFrame({"Categoría": classes, "Probabilidad": probabilities})
            fig = px.bar(
                prob_frame,
                x="Categoría",
                y="Probabilidad",
                color="Categoría",
                color_discrete_map={"Rezago": "#f47f70", "En rango": "#f1b95c", "Avance alto": "#61d4c3"},
                text=prob_frame["Probabilidad"].map(lambda p: f"{p:.1%}"),
            )
            fig.update_yaxes(range=[0, 1], tickformat=".0%", title="Probabilidad estimada")
            fig.update_layout(showlegend=False, xaxis_title="", margin=dict(t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

    importance = getattr(load_model().named_steps["classifier"], "feature_importances_", None)
    if importance is not None:
        names = load_model().named_steps["preprocessor"].get_feature_names_out()
        important = pd.DataFrame({"Variable transformada": names, "Importancia": importance})
        important = important.sort_values("Importancia", ascending=False).head(12)
        with st.expander("Ver qué variables influyen más en el modelo"):
            fig = px.bar(important.sort_values("Importancia"), x="Importancia", y="Variable transformada", orientation="h")
            fig.update_layout(yaxis_title="", xaxis_title="Importancia relativa", margin=dict(l=0))
            st.plotly_chart(fig, use_container_width=True)


def recommendations(data: pd.DataFrame) -> None:
    st.subheader("Recomendaciones con Groq")
    st.write(
        "La IA analiza los datos que corresponden a los filtros seleccionados. "
        "Sus observaciones sirven como apoyo y no sustituyen una revisión financiera."
    )

    columnas_filtro = [
        "entidad_federativa",
        "desc_ramo",
        "desc_capitulo",
    ]

    firma_filtros = tuple(
        tuple(sorted(data[columna].dropna().astype(str).unique()))
        for columna in columnas_filtro
    )

    if "respuesta_groq" not in st.session_state:
        st.session_state["respuesta_groq"] = ""

    if "firma_groq" not in st.session_state:
        st.session_state["firma_groq"] = None

    if "modelo_groq" not in st.session_state:
        st.session_state["modelo_groq"] = ""

    generar = st.button(
        "Generar análisis y recomendaciones",
        type="primary",
        key="generar_recomendaciones_presupuesto",
    )

    if generar:
        client, model_id, error = get_groq_client_and_model()

        if error:
            st.error(error)
            st.caption(
                "Revisa que GROQ_API_KEY esté configurada en "
                ".streamlit/secrets.toml."
            )
        else:
            modificado = float(data["monto_modificado"].sum())
            pagado = float(data["monto_pagado"].sum())
            porcentaje_pagado = (
                100 * pagado / modificado if modificado else 0
            )

            por_entidad = (
                data.groupby("entidad_federativa")["monto_pagado"]
                .sum()
                .sort_values(ascending=False)
                .head(5)
                .round(0)
                .to_dict()
            )

            por_funcion = (
                data.groupby("desc_funcion")["monto_pagado"]
                .sum()
                .sort_values(ascending=False)
                .head(5)
                .round(0)
                .to_dict()
            )

            conteo_avance = data["nivel_avance"].value_counts().to_dict()

            contexto = {
                "alcance": (
                    "Gasto federal asociado a entidades federativas; "
                    "no equivale al presupuesto propio de cada estado."
                ),
                "registros_filtrados": int(len(data)),
                "presupuesto_modificado_pesos": round(modificado, 2),
                "monto_pagado_pesos": round(pagado, 2),
                "pagado_sobre_modificado_pct": round(porcentaje_pagado, 2),
                "clasificacion_registros": conteo_avance,
                "entidades_con_mayor_pago_pesos": por_entidad,
                "funciones_con_mayor_pago_pesos": por_funcion,
            }

            try:
                with st.spinner(
                    f"Consultando el modelo activo de Groq ({model_id})…"
                ):
                    respuesta = client.chat.completions.create(
                        model=model_id,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Analiza datos públicos de México. En español claro, "
                                    "explica qué muestran los datos filtrados, incluye dos "
                                    "observaciones prudentes y tres recomendaciones de "
                                    "transparencia o seguimiento. No inventes causas ni cifras. "
                                    "Aclara que son datos federales asociados a entidades y "
                                    "que las categorías de avance son criterios del proyecto, "
                                    "no categorías oficiales. No lo presentes como auditoría. "
                                    "Usa subtítulos y listas."
                                ),
                            },
                            {
                                "role": "user",
                                "content": json.dumps(contexto, ensure_ascii=False),
                            },
                        ],
                        temperature=0.25,
                        max_tokens=750,
                    )

                st.session_state["respuesta_groq"] = (
                    respuesta.choices[0].message.content or ""
                )
                st.session_state["firma_groq"] = firma_filtros
                st.session_state["modelo_groq"] = model_id

            except Exception as exc:
                st.error(f"No se pudo generar el análisis: {exc}")

    texto_guardado = st.session_state["respuesta_groq"]

    if texto_guardado:
        if st.session_state["firma_groq"] != firma_filtros:
            st.info(
                "Cambiaste los filtros. El análisis visible corresponde a la "
                "selección anterior; pulsa el botón para actualizarlo."
            )

        st.markdown(texto_guardado)
        st.caption(
            f"Modelo activo detectado: {st.session_state['modelo_groq']}"
        )

def main() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #0b1220; color: #edf3fb; }
        [data-testid="stSidebar"] { background: #111b2b; }
        .block-container { padding-top: 1.5rem; max-width: 1440px; }
        [data-testid="stMetric"] { background: #132237; border: 1px solid #253c55; padding: 16px; border-radius: 14px; }
        div[data-testid="stVerticalBlockBorderWrapper"] { border-color: #253c55 !important; background: #101c2c; }
        h1, h2, h3 { color: #edf3fb; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("📊 Monitor del Presupuesto Público")
    st.caption("Asignación y avance del gasto federal por entidad · Datos abiertos de la SHCP")
    data = load_data()
    st.sidebar.title("Explora el presupuesto")
    st.sidebar.caption("Ajusta los filtros para actualizar los indicadores y gráficas.")
    with st.sidebar.expander("ℹ️ Información del proyecto"):
        st.markdown("**Proyecto:** Monitor del Presupuesto Público")
        st.markdown("**Estudiantes:** Rebecca Luna Chin 23020585 y Irasema Ruiz Parra 23020015")
        st.markdown("**Universidad:** Universidad Autónoma de Occidente")
        st.markdown("**Carrera:** Ingeniería de Software")
        st.markdown("**Materia:** Computo en la nube")
        st.markdown("**Docente:** Dra. Aiblis Susej Herrera Palafox")
        st.markdown("**Grupo:** ISOF *01")
        st.markdown("**Fecha de presentación:** 03 DE DICIEMBRE DEL 2026")
    view = st.sidebar.radio("Sección", ["Resumen y visualizaciones", "Modelo predictivo", "Análisis con Groq"])
    selected = filtered_data(data)
    if selected.empty:
        st.warning("No hay registros con esos filtros. Prueba quitando una selección.")
        return

    if view == "Resumen y visualizaciones":
        st.header("Resumen presupuestario")
        dashboard(selected)
    elif view == "Modelo predictivo":
        model_view(selected, load_metrics())
    else:
        recommendations(selected)

    st.divider()
    st.caption(
        "Fuente: Secretaría de Hacienda y Crédito Público (SHCP), datos.gob.mx · "
        f"[Consultar conjunto original]({SOURCE_URL}) · Licencia declarada: Creative Commons Atribución 4.0. "
        "Las cifras son las incluidas en el archivo proporcionado; consulta la fuente para las actualizaciones más recientes."
    )


if __name__ == "__main__":
    main()
