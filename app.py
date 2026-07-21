"""Interfaz Streamlit para estimar aprobación de créditos con regresión logística."""

from __future__ import annotations

import io
import json
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from credit_model import (
    batch_template,
    confidence_level,
    encode_batch,
    make_input_frame,
    prediction_contributions,
)


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


st.set_page_config(
    page_title="RapsodiaAprob | Estimación explicable",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def load_styles() -> None:
    css_path = BASE_DIR / "assets" / "estilos.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cargando modelo…")
def load_artifacts():
    paths = {
        "model": MODELS_DIR / "modelo_logistico.joblib",
        "threshold": MODELS_DIR / "umbral.json",
        "metrics": MODELS_DIR / "metricas.json",
        "coefficients": MODELS_DIR / "coeficientes.json",
    }
    missing = [str(path.name) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Faltan artefactos del modelo: " + ", ".join(missing) + ". Ejecute python train_model.py."
        )
    model = joblib.load(paths["model"])
    with paths["threshold"].open(encoding="utf-8") as handle:
        threshold = json.load(handle)
    with paths["metrics"].open(encoding="utf-8") as handle:
        metrics = json.load(handle)
    with paths["coefficients"].open(encoding="utf-8") as handle:
        coefficients = json.load(handle)
    return model, threshold, metrics, coefficients


@st.cache_data(show_spinner=False)
def template_bytes() -> bytes:
    return batch_template().to_csv(index=False).encode("utf-8-sig")


@st.cache_data(show_spinner=False)
def parse_csv(content: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(content))


def pct(value: float) -> str:
    return f"{value * 100:.2f} %".replace(".", ",")


def decimal(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def render_data_table(frame: pd.DataFrame, max_rows: int | None = None) -> None:
    """Renderiza una tabla compacta y coherente con el tema oscuro."""
    view = frame.head(max_rows) if max_rows is not None else frame
    headers = "".join(f"<th>{escape(str(column))}</th>" for column in view.columns)
    rows = []
    for record in view.itertuples(index=False, name=None):
        cells = "".join(
            f"<td>{escape('—' if pd.isna(value) else str(value))}</td>" for value in record
        )
        rows.append(f"<tr>{cells}</tr>")
    st.markdown(
        f"""
        <div class="data-table-shell">
          <table class="data-table">
            <thead><tr>{headers}</tr></thead>
            <tbody>{''.join(rows)}</tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def probability_gauge(probability: float, threshold: float, approved: bool) -> go.Figure:
    color = "#4AE183" if approved else "#DEB7FF"
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": " %", "font": {"size": 42, "color": "#E2E2E7"}},
            title={"text": "Probabilidad estimada de aprobación", "font": {"size": 15, "color": "#CFC2D5"}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#988D9E", "tickfont": {"color": "#988D9E"}},
                "bar": {"color": color, "thickness": 0.32},
                "bgcolor": "#1A1C1F",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, threshold * 100], "color": "#282A2E"},
                    {"range": [threshold * 100, 100], "color": "#193126"},
                ],
                "threshold": {
                    "line": {"color": "#E2E2E7", "width": 4},
                    "thickness": 0.82,
                    "value": threshold * 100,
                },
            },
            domain={"x": [0.08, 0.92], "y": [0.05, 0.92]},
        )
    )
    figure.update_layout(
        height=275,
        margin=dict(l=20, r=20, t=55, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#CFC2D5"},
    )
    return figure


def render_prediction(model, threshold: float, frame: pd.DataFrame) -> None:
    probability = float(model.predict_proba(frame)[0, 1])
    approved = probability >= threshold
    level, distance, relative_distance = confidence_level(probability, threshold)
    status = "Crédito aprobado" if approved else "Crédito desaprobado"
    card_class = "result-approved" if approved else "result-declined"
    eyebrow = "Por encima del punto de corte" if approved else "Por debajo del punto de corte"

    result_col, gauge_col = st.columns([1.05, 0.95], gap="large")
    with result_col:
        st.markdown(
            f"""
            <section class="result-card {card_class}">
              <div class="result-eyebrow">{eyebrow}</div>
              <h2>Resultado estimado:<br>{status.lower()}</h2>
              <div class="result-probability">{pct(probability)}</div>
              <div class="result-meta">
                <span>Punto de corte: {pct(threshold)}</span>
                <span>Separación del corte: {level}</span>
              </div>
            </section>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"El modelo compara la probabilidad con un punto de corte de {pct(threshold)}. "
            f"La distancia es de {distance * 100:.2f} puntos porcentuales. Su separación relativa del corte "
            f"es {level.lower()} ({relative_distance:.0%}); no representa certeza ni calidad crediticia."
        )
    with gauge_col:
        st.plotly_chart(probability_gauge(probability, threshold, approved), use_container_width=True)

    st.markdown("#### ¿Qué movió esta estimación?")
    st.caption(
        "Las barras verdes empujan la estimación hacia la aprobación y las moradas en sentido contrario. "
        "Su longitud indica la intensidad aproximada dentro del modelo, no una relación causal."
    )
    contributions = prediction_contributions(model, frame)
    chart = go.Figure(
        go.Bar(
            x=contributions["contribution"],
            y=contributions["variable"],
            orientation="h",
            marker_color=["#4AE183" if value >= 0 else "#DEB7FF" for value in contributions["contribution"]],
            hovertemplate="%{y}<br>Contribución al logit: %{x:.3f}<extra></extra>",
        )
    )
    chart.add_vline(x=0, line_width=1, line_color="#988D9E")
    chart.update_layout(
        height=320,
        margin=dict(l=10, r=20, t=10, b=35),
        xaxis_title="Contribución aproximada al logit",
        yaxis_title="",
        yaxis={"autorange": "reversed"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#CFC2D5"},
    )
    st.plotly_chart(chart, use_container_width=True)

    numeric_rows = contributions[contributions["feature"].isin({"s17", "s45", "Ratio_Deuda_Ingreso_Real"})]
    insights = []
    for row in numeric_rows.itertuples():
        verb = "aumentó" if row.contribution >= 0 else "redujo"
        insights.append(f"**{row.variable}:** {verb} la probabilidad estimada dentro del modelo.")
    st.markdown("  \n".join(f"- {item}" for item in insights))
    st.info(
        "Sexo y estado civil se muestran como componentes estadísticos de una base histórica. "
        "No deben interpretarse como mérito, capacidad de pago ni recomendación para una decisión real."
    )
    st.warning(
        "Esta salida es una estimación estadística con fines académicos. No constituye una oferta, "
        "decisión crediticia real ni asesoramiento financiero."
    )


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"<div class='metric-card'><span>{label}</span><strong>{value}</strong><small>{note}</small></div>",
        unsafe_allow_html=True,
    )


def render_model_section(metrics: dict, threshold: dict, coefficients: dict) -> None:
    test = metrics["test_metrics"]
    st.markdown("### Radiografía del modelo")
    st.caption(
        f"Resultados medidos sobre {metrics['dataset']['test_rows']} solicitudes reservadas que no se utilizaron para elegir el modelo ni el punto de corte."
    )
    selected_label = (
        "regresión logística sin ponderación de clases"
        if metrics["model_selection"]["selected_model"] == "unweighted"
        else "regresión logística con clases balanceadas"
    )
    st.markdown(
        f"""
        <section class="model-summary">
          <div><span>MODELO ACTIVO</span><strong>{selected_label.capitalize()}</strong><p>Es la configuración que genera todas las estimaciones de RapsodiaAprob.</p></div>
          <div class="model-fact"><small>Base histórica</small><b>{pct(metrics['dataset']['positive_rate_full'])}</b><p>de solicitudes aprobadas</p></div>
          <div class="model-fact"><small>Punto de corte</small><b>{pct(threshold['threshold'])}</b><p>criterio de clasificación</p></div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    columns = st.columns(4)
    cards = [
        ("Exactitud balanceada", pct(test["balanced_accuracy"]), "métrica principal"),
        ("Sensibilidad", pct(test["recall"]), "aprobaciones detectadas"),
        ("F1-score", decimal(test["f1"]), "equilibrio precisión/recall"),
        ("PR-AUC", decimal(test["pr_auc"]), "útil con clases desbalanceadas"),
    ]
    for column, card in zip(columns, cards, strict=True):
        with column:
            metric_card(*card)

    with st.expander("Consultar todas las métricas", expanded=False):
        metric_labels = {
            "accuracy": ("Exactitud (complementaria)", "Proporción total de clasificaciones correctas."),
            "balanced_accuracy": ("Exactitud balanceada", "Promedia el acierto en aprobados y desaprobados."),
            "precision": ("Precisión", "De los casos marcados como aprobados, cuántos lo eran."),
            "recall": ("Sensibilidad / recall", "Cuántas aprobaciones históricas logra detectar."),
            "specificity": ("Especificidad", "Cuántas desaprobaciones históricas logra detectar."),
            "f1": ("F1-score", "Equilibrio entre precisión y sensibilidad."),
            "roc_auc": ("ROC-AUC", "Capacidad general de ordenar ambos grupos."),
            "pr_auc": ("PR-AUC", "Desempeño sobre la clase aprobada, que es muy escasa."),
            "brier_score": ("Brier score", "Error de probabilidad; menor es mejor."),
        }
        table = pd.DataFrame(
            [
                {"Métrica": metric_labels[key][0], "Resultado": value, "Qué indica": metric_labels[key][1]}
                for key, value in test.items()
                if key in metric_labels
            ]
        )
        table["Resultado"] = table["Resultado"].map(lambda value: decimal(float(value), 4))
        render_data_table(table)
        st.markdown(
            f"**Umbral seleccionado:** {pct(threshold['threshold'])}  \n"
            f"**Criterio:** {threshold['criterion']}  \n"
            f"**F1 de validación:** {decimal(threshold['validation_f1'])}"
        )

    charts_expander = st.expander("Explorar gráficos de evaluación", expanded=False)
    charts_expander.caption(
        "Estos gráficos permiten auditar errores, discriminación y calibración. Son información técnica opcional."
    )
    left, right = charts_expander.columns(2, gap="large")
    matrix = test["confusion_matrix"]
    with left:
        st.markdown("#### Matriz de confusión")
        st.caption("Cuenta aciertos y errores reales de la clasificación en el conjunto de prueba.")
        heatmap = go.Figure(
            go.Heatmap(
                z=matrix,
                x=["Pred. desaprobado", "Pred. aprobado"],
                y=["Real desaprobado", "Real aprobado"],
                text=matrix,
                texttemplate="%{text}",
                colorscale=[[0, "#282A2E"], [1, "#7B2CBF"]],
                showscale=False,
            )
        )
        heatmap.update_layout(
            height=330,
            margin=dict(l=5, r=5, t=10, b=5),
            paper_bgcolor="rgba(0,0,0,0)",
            font={"family": "Inter, sans-serif", "color": "#CFC2D5"},
        )
        st.plotly_chart(heatmap, use_container_width=True)
    with right:
        st.markdown("#### Curva ROC")
        st.caption("Resume la separación entre clases; una curva más cercana a la esquina superior izquierda es mejor.")
        roc = metrics["curves"]["roc"]
        roc_figure = go.Figure()
        roc_figure.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line={"color": "#4AE183", "width": 3}, name="Modelo"))
        roc_figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"color": "#988D9E", "dash": "dash"}, name="Azar"))
        roc_figure.update_layout(height=330, xaxis_title="1 - Especificidad", yaxis_title="Sensibilidad", margin=dict(l=5, r=5, t=10, b=5), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"family": "Inter, sans-serif", "color": "#CFC2D5"})
        st.plotly_chart(roc_figure, use_container_width=True)

    left, right = charts_expander.columns(2, gap="large")
    with left:
        st.markdown("#### Curva precisión–recall")
        st.caption("Es especialmente útil aquí porque las aprobaciones son una clase muy minoritaria.")
        pr = metrics["curves"]["precision_recall"]
        pr_figure = go.Figure(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", line={"color": "#DEB7FF", "width": 3}))
        pr_figure.update_layout(height=330, xaxis_title="Recall", yaxis_title="Precisión", margin=dict(l=5, r=5, t=10, b=5), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"family": "Inter, sans-serif", "color": "#CFC2D5"})
        st.plotly_chart(pr_figure, use_container_width=True)
    with right:
        st.markdown("#### Curva de calibración")
        st.caption("Compara probabilidades estimadas con frecuencias observadas; cuanto más cerca de la diagonal, mejor.")
        calibration = metrics["curves"]["calibration"]
        cal_figure = go.Figure()
        cal_figure.add_trace(go.Scatter(x=calibration["mean_predicted_probability"], y=calibration["fraction_positive"], mode="lines+markers", line={"color": "#4AE183", "width": 3}, name="Modelo"))
        cal_figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"color": "#988D9E", "dash": "dash"}, name="Calibración perfecta"))
        cal_figure.update_layout(height=330, xaxis_title="Probabilidad media", yaxis_title="Fracción observada", margin=dict(l=5, r=5, t=10, b=5), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"family": "Inter, sans-serif", "color": "#CFC2D5"})
        st.plotly_chart(cal_figure, use_container_width=True)

    with st.expander("Consultar coeficientes y odds ratios", expanded=False):
        st.markdown("#### Coeficientes y odds ratios")
        st.caption(
            "Un odds ratio mayor que 1 se asocia con mayores posibilidades estimadas de aprobación; uno menor que 1, con menores posibilidades. No implica causalidad."
        )
        coefficient_table = pd.DataFrame(coefficients["features"])[
            ["label", "coefficient", "sign", "odds_ratio", "interpretation"]
        ].rename(
            columns={
                "label": "Variable",
                "coefficient": "Coeficiente β",
                "sign": "Signo",
                "odds_ratio": "Odds ratio",
                "interpretation": "Interpretación",
            }
        )
        coefficient_table["Coeficiente β"] = coefficient_table["Coeficiente β"].map(
            lambda value: decimal(float(value), 4)
        )
        coefficient_table["Odds ratio"] = coefficient_table["Odds ratio"].map(
            lambda value: decimal(float(value), 4)
        )
        render_data_table(coefficient_table)
        st.caption(f"Intercepto: {decimal(coefficients['intercept'], 4)}. {coefficients['note']}")

    with st.expander("Cómo se eligió y preparó el modelo"):
        comparison = pd.DataFrame(metrics["model_selection"]["candidates"]).rename(
            columns={
                "model": "Modelo",
                "class_weight": "Ponderación",
                "threshold": "Umbral",
                "f1": "F1",
                "recall": "Recall",
                "balanced_accuracy": "Exactitud balanceada",
                "pr_auc": "PR-AUC",
                "roc_auc": "ROC-AUC",
                "brier_score": "Brier",
                "mean_oof_probability": "Prob. media OOF",
                "selection_score": "Puntuación",
            }
        )
        comparison["Modelo"] = comparison["Modelo"].replace(
            {"balanced": "Ponderado", "unweighted": "Sin ponderación"}
        )
        for column in comparison.select_dtypes(include="number").columns:
            comparison[column] = comparison[column].map(lambda value: decimal(float(value), 4))
        render_data_table(comparison)
        st.caption(metrics["model_selection"]["selection_reason"])
        cleaning = metrics["dataset"]["cleaning"]
        st.markdown(
            f"Se partió de **{cleaning['rows_original']:,}** registros; **{cleaning['rows_model']:,}** quedaron válidos. "
            f"Se reemplazaron **{cleaning['missing_codes_replaced']}** códigos cercanos a 999.999 y se excluyeron "
            f"**{cleaning['rows_removed']}** registros con categorías inconsistentes."
        )

    st.markdown("### Antes de interpretar los resultados")
    st.markdown(
        """
        <div class="responsibility-grid">
          <div><span>01</span><strong>Contexto histórico</strong><p>La base contiene solicitudes hipotecarias de Boston de 1990; no representa necesariamente mercados o normas actuales.</p></div>
          <div><span>02</span><strong>Clase minoritaria</strong><p>Las aprobaciones son escasas. Por eso se priorizan F1, sensibilidad, exactitud balanceada y PR-AUC.</p></div>
          <div><span>03</span><strong>Atributos sensibles</strong><p>Sexo y estado civil pueden reproducir sesgos históricos y pueden estar restringidos en decisiones reales.</p></div>
          <div><span>04</span><strong>Uso académico</strong><p>El modelo muestra asociaciones, no causalidad. Un uso operativo exigiría validación, revisión legal y supervisión humana.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    load_styles()
    st.markdown(
        """
        <header class="hero">
          <div class="hero-grid">
            <div class="hero-content">
              <div class="brand-pill"><span>◆</span> RapsodiaAprob</div>
              <p class="hero-kicker">ESTIMACIÓN CREDITICIA · CLARA Y EXPLICABLE</p>
              <h1>La probabilidad es solo <em>el comienzo.</em></h1>
              <p class="hero-copy">
                Convierte cinco datos en una lectura comprensible: probabilidad estimada, punto de corte y factores que influyeron en el resultado.
              </p>
              <div class="hero-proof">
                <span><b>5</b> datos de entrada</span>
                <span><b>1</b> resultado explicado</span>
                <span><b>100 %</b> auditable</span>
              </div>
            </div>
            <div class="analysis-preview" aria-label="Vista previa del análisis">
              <div class="preview-header"><span>VISTA DEL ANÁLISIS</span><i></i></div>
              <div class="preview-score">
                <div class="score-orbit"><span>R</span></div>
                <div><small>LECTURA PRINCIPAL</small><strong>Probabilidad + umbral</strong><p>El resultado siempre se presenta con su criterio de comparación.</p></div>
              </div>
              <div class="preview-factors">
                <div><span>Ingreso</span><b style="--bar: 76%"></b></div>
                <div><span>Carga financiera</span><b style="--bar: 54%"></b></div>
                <div><span>Perfil histórico</span><b style="--bar: 66%"></b></div>
              </div>
              <div class="preview-footer"><span>✓ Resultado explicado</span><span>Modelo auditable</span></div>
            </div>
          </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Cómo usar RapsodiaAprob", expanded=False):
        st.markdown(
            """
            <div class="how-grid">
              <div class="how-card"><span>01</span><strong>Elige una herramienta</strong><p>Evalúa una solicitud, procesa un archivo CSV o consulta el desempeño del modelo.</p></div>
              <div class="how-card"><span>02</span><strong>Completa los datos</strong><p>Usa valores aproximados. En porcentajes, escribe 25 para representar 25 %.</p></div>
              <div class="how-card"><span>03</span><strong>Interpreta con contexto</strong><p>Compara la probabilidad con el punto de corte y revisa los factores del resultado.</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        model, threshold_payload, metrics, coefficients = load_artifacts()
    except Exception as error:
        st.error(str(error))
        st.code("python train_model.py\nstreamlit run app.py", language="bash")
        st.stop()

    threshold = float(threshold_payload["threshold"])
    st.markdown(
        "<div class='workspace-heading'><span>ELIGE QUÉ QUIERES HACER</span><strong>Tu espacio de análisis</strong></div>",
        unsafe_allow_html=True,
    )
    selected_section = st.segmented_control(
        "Herramienta",
        ["Evaluar solicitud", "Procesar archivo CSV", "Revisar el modelo"],
        default="Evaluar solicitud",
        selection_mode="single",
        label_visibility="collapsed",
        key="main_section",
    )

    if selected_section == "Evaluar solicitud":
        st.markdown("<div class='section-kicker'>LECTURA INDIVIDUAL</div>", unsafe_allow_html=True)
        st.markdown("### Evalúa una solicitud")
        st.caption(
            "Completa cinco datos para obtener una estimación explicada. En porcentajes, 25 equivale a 25 %."
        )
        medians = metrics["dataset"]["feature_medians"]
        with st.form("individual_form", border=False):
            first, second = st.columns(2, gap="large")
            with first:
                st.markdown(
                    "<div class='form-section-title'><span>01</span> Datos del solicitante</div>",
                    unsafe_allow_html=True,
                )
                sex = st.selectbox(
                    "Sexo del solicitante",
                    ["Mujer", "Hombre"],
                    help="S15. Se usa una sola selección; mujer es la categoría de referencia del modelo.",
                )
                st.caption("Selecciona una opción. El campo se incorpora como una categoría estadística histórica.")
                income = st.number_input(
                    "Ingreso anual del solicitante",
                    min_value=0.0,
                    max_value=1_000_000.0,
                    value=float(round(medians["s17"], 1)),
                    step=5.0,
                    help="Miles de dólares. Por ejemplo, 50 representa USD 50.000 al año.",
                )
                st.caption("Se expresa en miles de dólares: 50 significa USD 50.000 al año.")
                marital = st.selectbox(
                    "Estado civil del solicitante",
                    ["Casado", "No casado", "Separado"],
                    help="S23A. 'No casado' incluye soltero, divorciado o viudo; casado es la referencia.",
                )
                st.caption("“No casado” incluye soltero, divorciado o viudo.")
            with second:
                st.markdown(
                    "<div class='form-section-title'><span>02</span> Carga financiera</div>",
                    unsafe_allow_html=True,
                )
                housing = st.number_input(
                    "Gasto de vivienda sobre ingresos (%)",
                    min_value=0.0,
                    max_value=300.0,
                    value=float(round(medians["s45"], 1)),
                    step=1.0,
                    help="S45. Un valor de 25 indica que el gasto mensual de vivienda equivale aproximadamente al 25 % del ingreso.",
                )
                st.caption("Ejemplo: 25 significa que la vivienda representa el 25 % de los ingresos.")
                debt = st.number_input(
                    "Obligaciones totales sobre ingresos (%)",
                    min_value=0.0,
                    max_value=300.0,
                    value=float(round(medians["Ratio_Deuda_Ingreso_Real"], 1)),
                    step=1.0,
                    help="S46. Incluye el conjunto de obligaciones financieras respecto de los ingresos.",
                )
                st.caption("Incluye vivienda y las demás obligaciones financieras del solicitante.")
                st.markdown(
                    "<div class='form-note'><strong>¿Qué recibirás?</strong><br>Una probabilidad estimada, su comparación con el punto de corte y una explicación visual de los factores. No es una decisión crediticia real.</div>",
                    unsafe_allow_html=True,
                )
            submitted = st.form_submit_button("Evaluar solicitud  →", use_container_width=True, type="primary")

        if submitted:
            try:
                input_frame = make_input_frame(sex, income, marital, housing, debt)
                render_prediction(model, threshold, input_frame)
            except ValueError as error:
                st.error(str(error))

    if selected_section == "Procesar archivo CSV":
        st.markdown("<div class='section-kicker'>PROCESAMIENTO POR ARCHIVO</div>", unsafe_allow_html=True)
        st.markdown("### Analiza varias solicitudes de una vez")
        st.caption("Descarga la plantilla, conserva sus encabezados y carga el archivo completo en formato CSV.")
        action_col, upload_col = st.columns([0.72, 1.28], gap="large")
        with action_col:
            st.markdown(
                "<div class='batch-card'><span>↓</span><h4>Plantilla compatible</h4><p>Incluye dos ejemplos, los cinco campos obligatorios y las unidades correctas.</p></div>",
                unsafe_allow_html=True,
            )
            st.download_button(
                "Descargar plantilla lista para usar",
                data=template_bytes(),
                file_name="plantilla_solicitantes.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary",
            )
            st.markdown(
                "<div class='batch-card batch-card-compact'><span>✓</span><h4>Datos admitidos</h4><p>Sexo: Hombre/Mujer. Estado civil: Casado/No casado/Separado.</p></div>",
                unsafe_allow_html=True,
            )
        with upload_col:
            uploaded = st.file_uploader("Arrastra o selecciona tu archivo CSV", type=["csv"], help="Máximo recomendado: 50.000 filas.")
            if uploaded is not None:
                try:
                    source = parse_csv(uploaded.getvalue())
                    if len(source) > 50_000:
                        raise ValueError("El archivo supera el máximo recomendado de 50.000 filas.")
                    encoded = encode_batch(source)
                    probabilities = model.predict_proba(encoded)[:, 1]
                    output = source.copy()
                    output["Probabilidad estimada de aprobación"] = probabilities
                    output["Umbral utilizado"] = threshold
                    output["Clasificación estimada"] = [
                        "Crédito aprobado" if probability >= threshold else "Crédito desaprobado"
                        for probability in probabilities
                    ]
                    display = output.copy()
                    display["Probabilidad estimada de aprobación"] = display[
                        "Probabilidad estimada de aprobación"
                    ].map(pct)
                    display["Umbral utilizado"] = display["Umbral utilizado"].map(pct)
                    st.success(f"{len(output):,} solicitudes procesadas correctamente.")
                    st.markdown("#### Vista previa de resultados")
                    preview_rows = min(len(display), 12)
                    st.caption(f"Se muestran {preview_rows} de {len(display):,} filas. La descarga incluye el archivo completo.")
                    render_data_table(display, max_rows=12)
                    st.download_button(
                        "Descargar resultados completos",
                        data=output.to_csv(index=False).encode("utf-8-sig"),
                        file_name="resultados_estimacion_credito.csv",
                        mime="text/csv",
                        use_container_width=True,
                        type="primary",
                    )
                except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
                    st.error(f"No se pudo procesar el archivo. {error}")

    if selected_section == "Revisar el modelo":
        st.markdown("<div class='section-kicker'>TRANSPARENCIA DEL MODELO</div>", unsafe_allow_html=True)
        render_model_section(metrics, threshold_payload, coefficients)

    st.markdown(
        "<footer><span>RAPSODIAAPROB</span><span>Herramienta académica · datos históricos HMDA</span></footer>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
