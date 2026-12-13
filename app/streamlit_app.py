"""App de scoring crediticio. Ejecutar desde la raíz del repo:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd
import streamlit as st

from src.predict import load_artifacts, risk_band, score_client

st.set_page_config(page_title="Scorecard de riesgo crediticio", page_icon="💳", layout="wide")

NOMBRES = {
    "RevolvingUtilizationOfUnsecuredLines": "Utilización de crédito rotativo",
    "age": "Edad",
    "NumberOfTime30-59DaysPastDueNotWorse": "Moras de 30-59 días",
    "MonthlyIncome": "Ingreso mensual",
    "NumberOfOpenCreditLinesAndLoans": "Líneas de crédito abiertas",
    "NumberOfTimes90DaysLate": "Moras de 90+ días",
    "NumberOfTime60-89DaysPastDueNotWorse": "Moras de 60-89 días",
    "NumberOfDependents": "Dependientes",
    "mora_codigo_especial": "Código especial de mora (96/98)",
}
COLORES = {"Bajo": "🟢", "Medio": "🟡", "Alto": "🟠", "Muy alto": "🔴"}


@st.cache_resource
def get_artifacts():
    return load_artifacts(ROOT / "models" / "scorecard.json")


try:
    art = get_artifacts()
except FileNotFoundError:
    st.error("No se encontró `models/scorecard.json`. Ejecuta primero `python -m src.train`.")
    st.stop()

st.title("💳 Scorecard de riesgo crediticio")
st.caption("Ingresa los datos de un cliente para estimar su probabilidad de impago a 2 años "
           "(modelo de regresión logística sobre variables en WoE, dataset Give Me Some Credit).")

with st.form("cliente"):
    col1, col2 = st.columns(2)
    with col1:
        util = st.number_input("Utilización de crédito rotativo (0 = sin uso, 1 = al límite)",
                               min_value=0.0, max_value=10.0, value=0.30, step=0.05)
        age = st.number_input("Edad", min_value=18, max_value=110, value=40, step=1)
        n3059 = st.number_input("Veces con mora de 30-59 días (últimos 2 años)",
                                min_value=0, max_value=20, value=0, step=1)
        n6089 = st.number_input("Veces con mora de 60-89 días (últimos 2 años)",
                                min_value=0, max_value=20, value=0, step=1)
        n90 = st.number_input("Veces con mora de 90+ días",
                              min_value=0, max_value=20, value=0, step=1)
    with col2:
        ingreso = st.number_input("Ingreso mensual", min_value=0.0, max_value=1_000_000.0,
                                  value=5400.0, step=100.0)
        ingreso_desc = st.checkbox("No conozco el ingreso (se usará la mediana de entrenamiento)")
        abiertas = st.number_input("Líneas de crédito y préstamos abiertos",
                                   min_value=0, max_value=60, value=8, step=1)
        dep = st.number_input("Personas dependientes", min_value=0, max_value=10, value=0, step=1)
        dep_desc = st.checkbox("No conozco los dependientes (se usará la mediana de entrenamiento)")
    enviado = st.form_submit_button("Calcular riesgo")

if not enviado:
    st.info("Completa el formulario y pulsa **Calcular riesgo**.")
    st.stop()

cliente = {
    "RevolvingUtilizationOfUnsecuredLines": float(util),
    "age": float(age),
    "NumberOfTime30-59DaysPastDueNotWorse": float(n3059),
    "NumberOfTime60-89DaysPastDueNotWorse": float(n6089),
    "NumberOfTimes90DaysLate": float(n90),
    "MonthlyIncome": None if ingreso_desc else float(ingreso),
    "NumberOfOpenCreditLinesAndLoans": float(abiertas),
    "NumberOfDependents": None if dep_desc else float(dep),
}
res = score_client(art, cliente)
banda = risk_band(res["score"])

st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Puntaje", res["score"], help="Máximo posible con esta tabla: "
          f"{sum(max(art['bins'][f]['puntos']) for f in art['features'])}. Más puntos = menos riesgo.")
m2.metric("Probabilidad de impago", f"{res['pd']:.1%}",
          help="Probabilidad estimada por el modelo de caer en mora grave (90+ días) en 2 años.")
m3.metric("Banda de riesgo", f"{COLORES[banda]} {banda}")

st.subheader("¿Qué explica este puntaje?")
det = pd.DataFrame(res["detalle"])
det["Variable"] = det["variable"].map(NOMBRES)
det["Puntos perdidos"] = det["mejor_tramo"] - det["puntos"]
tabla = pd.DataFrame({
    "Variable": det["Variable"],
    "Valor": det["valor"].round(2),
    "Tramo": det["tramo"],
    "Impago histórico del tramo": (det["tasa_impago_tramo"] * 100).round(1).astype(str) + "%",
    "Puntos": det["puntos"],
    "Puntos perdidos": det["Puntos perdidos"],
})
st.dataframe(tabla, hide_index=True)
st.caption("«Puntos perdidos» = diferencia con el mejor tramo posible de esa variable. "
           "Las barras más altas son lo que más está bajando el puntaje del cliente.")
st.bar_chart(det.set_index("Variable")["Puntos perdidos"])

with st.expander("Tabla de puntajes completa"):
    filas = []
    for f in art["features"]:
        b = art["bins"][f]
        for t, p, r, n in zip(b["tramos"], b["puntos"], b["tasa_impago"], b["n"]):
            filas.append({"Variable": NOMBRES[f], "Tramo": t, "Clientes (train)": n,
                          "Impago": f"{r:.1%}", "Puntos": p})
    st.dataframe(pd.DataFrame(filas), hide_index=True)

with st.expander("Sobre el modelo"):
    s, m = art["scaling"], art["metrics"]
    st.markdown(
        f"- **Escala:** {s['base_score']} puntos = odds buenos/malos de {s['base_odds']}:1; "
        f"cada {s['pdo']} puntos duplican los odds.\n"
        f"- **AUC (test):** {m.get('auc_test', 'n/d')} | **KS (test):** {m.get('ks_test', 'n/d')}\n"
        "- **Bandas:** Bajo (>600), Medio (551-600), Alto (501-550), Muy alto (≤500).\n"
        "- **Limitaciones:** modelo didáctico entrenado con un dataset público y sin validación "
        "temporal. No debe usarse para decisiones reales de crédito."
    )
