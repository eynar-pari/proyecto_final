"""UI (puntos extra). Consume la API REAL desplegada en Kubernetes (Service NodePort),
no un proceso local.   streamlit run ui/app.py"""
import os

import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:30080")
MLFLOW_URL = os.getenv("MLFLOW_URL", "http://localhost:5000")
DATA_URL = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
BASE_CHURN = 0.265  # tasa de abandono del dataset de entrenamiento

PRESETS = {
    "En riesgo": dict(tenure=2, charges=95.0, total=190.0, contract="Month-to-month",
                      payment="Electronic check", internet="Fiber optic", support="No", paperless="Yes"),
    "Leal": dict(tenure=60, charges=45.0, total=2700.0, contract="Two year",
                 payment="Credit card (automatic)", internet="DSL", support="Yes", paperless="No"),
}
CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENTS = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
INTERNET = ["Fiber optic", "DSL", "No"]
SUPPORT = ["No", "Yes", "No internet service"]
YESNO = ["Yes", "No"]

st.set_page_config(page_title="Churn Radar", page_icon="📡", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 5rem; max-width: 1150px;}
      .hero {background: linear-gradient(120deg,#0f2742 0%,#1d4f8c 60%,#2b7bd1 100%);
             padding: 1.4rem 1.8rem; border-radius: 16px; color: #fff; margin-bottom: 1rem;}
      .hero h1 {margin: 0; font-size: 2.1rem; letter-spacing: .3px; color: #fff;}
      .hero p {margin: .25rem 0 0; opacity: .85; font-size: 1rem;}
      .chip {display:inline-block; background: rgba(255,255,255,.14); border-radius: 999px;
             padding: .15rem .75rem; margin: .5rem .4rem 0 0; font-size: .82rem;}
      .chip a {color:#bfe0ff; text-decoration: none;}
      .verdict {border-radius: 14px; padding: .9rem 1.2rem; font-size: 1.25rem; font-weight: 700;
                text-align: center; margin-top: -.4rem;}
      .v-bad {background:#fde8e8; color:#b42318; border:1px solid #f5b5b0;}
      .v-ok  {background:#e6f6ec; color:#1a7f45; border:1px solid #a9dfbf;}
      .footer {position: fixed; left: 0; right: 0; bottom: 0; background: #0f2742; color: #d6e4f5;
               text-align: center; padding: .55rem 1rem; font-size: .88rem; z-index: 999;}
      .footer b {color:#fff;}
      div[data-testid="stMetricValue"] {font-size: 1.1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=30, show_spinner=False)
def api_info():
    try:
        r = requests.get(f"{API_URL}/info", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


info = api_info()
model_txt = f"{info['model_name']} v{info['model_version']} (@{info['alias']})" if info else "API no disponible"

# ----------------------------- encabezado + resumen -----------------------------
st.markdown(
    f"""
    <div class="hero">
      <h1>📡 Churn Radar</h1>
      <p>Predice si un cliente de telecomunicaciones abandonará el servicio, consumiendo un modelo
         versionado en MLflow y servido por 3 réplicas en Kubernetes.</p>
      <span class="chip">🔌 API: <a href="{API_URL}/docs" target="_blank">{API_URL}</a></span>
      <span class="chip">🧠 Modelo: {model_txt}</span>
      <span class="chip">📊 Datos: <a href="{DATA_URL}" target="_blank">Telco Customer Churn (Kaggle)</a></span>
      <span class="chip">🧪 <a href="{MLFLOW_URL}" target="_blank">MLflow</a></span>
    </div>
    """,
    unsafe_allow_html=True,
)
with st.expander("ℹ️ Resumen del proyecto y de los datos", expanded=False):
    st.markdown(
        f"""
        - **Datos:** [Telco Customer Churn]({DATA_URL}) (muestra de IBM publicada en Kaggle): 7043 clientes,
          8 variables usadas (antigüedad, cargos, contrato, método de pago, internet, soporte técnico, factura
          electrónica) y una etiqueta *Churn* (26.5 % abandona).
        - **Modelo:** random forest entrenado con scikit-learn; 6 runs comparados en MLflow, 3 versiones en el
          Model Registry, y el servicio carga `models:/churn-classifier@production`.
        - **Servicio:** FastAPI en Docker, 3 réplicas en Kubernetes; cada respuesta indica el pod que atendió.
        - **Vigilancia:** pruebas automatizadas de *data drift* (KS y PSI) y *concept drift* (caída de F1 sostenida).
        """
    )

# ----------------------------- formulario -----------------------------
if "form" not in st.session_state:
    st.session_state.form = dict(PRESETS["En riesgo"])

left, right = st.columns([1.05, 1], gap="large")

with left:
    st.subheader("Datos del cliente")
    b1, b2, _ = st.columns([1, 1, 1.4])
    if b1.button("🔴 Ejemplo en riesgo", use_container_width=True):
        st.session_state.form = dict(PRESETS["En riesgo"])
    if b2.button("🟢 Ejemplo leal", use_container_width=True):
        st.session_state.form = dict(PRESETS["Leal"])
    f = st.session_state.form

    c1, c2 = st.columns(2)
    tenure = c1.number_input("Antigüedad (meses)", 0, 72, int(f["tenure"]), key=f"t{f}")
    charges = c2.number_input("Cargo mensual", 18.0, 150.0, float(f["charges"]), key=f"c{f}")
    total = c1.number_input("Cargo total acumulado", 0.0, 9000.0, float(f["total"]), key=f"tt{f}")
    contract = c2.selectbox("Contrato", CONTRACTS, CONTRACTS.index(f["contract"]), key=f"k{f}")
    internet = c1.selectbox("Internet", INTERNET, INTERNET.index(f["internet"]), key=f"i{f}")
    support = c2.selectbox("Soporte técnico", SUPPORT, SUPPORT.index(f["support"]), key=f"s{f}")
    payment = c1.selectbox("Método de pago", PAYMENTS, PAYMENTS.index(f["payment"]), key=f"p{f}")
    paperless = c2.selectbox("Factura electrónica", YESNO, YESNO.index(f["paperless"]), key=f"pl{f}")
    go_btn = st.button("🔮 Predecir", type="primary", use_container_width=True)

with right:
    st.subheader("Resultado")
    if go_btn:
        payload = {"instances": [{
            "tenure": int(tenure), "monthly_charges": charges, "total_charges": total, "contract": contract,
            "payment_method": payment, "internet_service": internet, "tech_support": support,
            "paperless_billing": paperless,
        }]}
        try:
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            r.raise_for_status()
            st.session_state.out = r.json()
        except requests.RequestException as e:
            st.session_state.out = None
            st.error(f"No se pudo consumir la API: {e}")

    out = st.session_state.get("out")
    if out:
        p = out["churn_probability"][0]
        risky = out["predictions"][0] == 1
        color = "#d92d20" if p >= 0.5 else ("#f79009" if p >= BASE_CHURN else "#12b76a")
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(p * 100, 1),
            number={"suffix": " %", "font": {"size": 46, "color": color}},
            delta={"reference": BASE_CHURN * 100, "valueformat": ".1f", "suffix": " pts vs promedio",
                   "increasing": {"color": "#d92d20"}, "decreasing": {"color": "#12b76a"}},
            title={"text": "Probabilidad de abandono", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": color, "thickness": 0.28},
                "steps": [{"range": [0, BASE_CHURN * 100], "color": "#e6f6ec"},
                          {"range": [BASE_CHURN * 100, 50], "color": "#fff4e0"},
                          {"range": [50, 100], "color": "#fde8e8"}],
                "threshold": {"line": {"color": "#101828", "width": 4}, "thickness": 0.8, "value": 50},
            },
        ))
        fig.update_layout(height=290, margin=dict(l=40, r=40, t=60, b=0), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        if risky:
            st.markdown('<div class="verdict v-bad">⚠️ Riesgo de abandono: SÍ</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="verdict v-ok">✅ Riesgo de abandono: NO</div>', unsafe_allow_html=True)
        st.caption("La línea negra marca el umbral de decisión (50 %). El promedio de la base de entrenamiento "
                   f"es {BASE_CHURN:.1%}.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Pod que respondió", out["pod"].replace("churn-api-", ""))
        m2.metric("Versión del modelo", f"v{out['model_version']}")
        m3.metric("Run de MLflow", out["run_id"][:8] + "…")
        with st.expander("Respuesta completa de la API"):
            st.json(out)
    else:
        st.info("Completa los datos (o elige un ejemplo) y pulsa **Predecir**. "
                "La petición viaja al Service de Kubernetes.")

# ----------------------------- footer -----------------------------
st.markdown(
    """
    <div class="footer">
      <b>Estudiantes:</b> Luis Marcelo Garay Choqueribe &nbsp;·&nbsp; Rolando Eynar Pari
      &nbsp;·&nbsp; Agustin Acebo
    </div>
    """,
    unsafe_allow_html=True,
)
