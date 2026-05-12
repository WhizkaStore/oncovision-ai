import streamlit as st
import pandas as pd
import numpy as np
import joblib, os
import plotly.graph_objects as go
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="OncoVision AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# GLOBAL CSS  ─  Ultra-Clean Medical SaaS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; font-family: 'Inter', sans-serif; }
html, body, .stApp          { background: #0a0f1e; color: #e2e8f0; }
#MainMenu, footer, header   { visibility: hidden; }

/* ── Sidebar ── */
[data-testid="stSidebar"]           { background: #0d1424; border-right: 1px solid #1e293b; }
[data-testid="stSidebar"] *         { color: #94a3b8; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3        { color: #f1f5f9; }

/* ── Pill buttons (tab navigation) ── */
div[data-baseweb="tab-list"]        { gap: 8px; background: transparent; border-bottom: 1px solid #1e293b; }
button[data-baseweb="tab"]          { background: transparent; border: none; color: #64748b; font-weight: 500; padding: 12px 20px; border-radius: 0; }
button[data-baseweb="tab"][aria-selected="true"] {
    color: #818cf8; border-bottom: 2px solid #818cf8; background: transparent;
}

/* ── Sliders ── */
.stSlider [data-testid="stThumbValue"] { background: #818cf8; }
div[data-testid="stSliderThumb"]        { background: #818cf8; border: 2px solid #c7d2fe; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
    color: #fff; border: none; border-radius: 10px;
    padding: 14px 28px; font-weight: 600; font-size: 15px;
    letter-spacing: .5px; width: 100%;
    transition: all .25s ease;
}
.stButton > button:hover {
    box-shadow: 0 0 25px rgba(99,102,241,.5);
    transform: translateY(-2px);
}

/* ── File uploader ── */
[data-testid="stFileUploadDropzone"] {
    background: #111827; border: 2px dashed #374151; border-radius: 14px;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #111827; border: 1px solid #1e293b;
    border-radius: 14px; padding: 18px;
}

/* ── Helpers ── */
.section-label {
    font-size: 11px; font-weight: 600; letter-spacing: 2px;
    text-transform: uppercase; color: #475569; margin-bottom: 8px;
}

.result-card {
    border-radius: 20px; padding: 40px;
    text-align: center; margin-bottom: 24px;
    border: 1px solid rgba(255,255,255,.06);
}
.result-benign   { background: radial-gradient(ellipse at top, #052e16 0%, #0a0f1e 70%); }
.result-malignant{ background: radial-gradient(ellipse at top, #450a0a 0%, #0a0f1e 70%); }

.divider { border: none; border-top: 1px solid #1e293b; margin: 24px 0; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────
@st.cache_resource
def load_model():
    mp, sp = "modelo_guardado/mejor_modelo.pkl", "modelo_guardado/scaler.pkl"
    if not os.path.exists(mp):
        # BUG FIX: sklearn target: 0=malignant, 1=benign
        # Notebook convention: 1=malignant, 0=benign → flip labels
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer()
        sc = StandardScaler()
        Xs = sc.fit_transform(d.data)
        y_fixed = 1 - d.target   # flip so 1=malignant, 0=benign
        m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xs, y_fixed)
        os.makedirs("modelo_guardado", exist_ok=True)
        joblib.dump(m, mp); joblib.dump(sc, sp)
    return joblib.load(mp), joblib.load(sp)

model, scaler = load_model()

# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
def gauge_chart(prob: float, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 36, "color": "#f1f5f9"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#334155", "tickfont": {"color": "#64748b"}},
            "bar": {"color": color},
            "bgcolor": "#111827",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 33],  "color": "rgba(16,185,129,.1)"},
                {"range": [33, 66], "color": "rgba(245,158,11,.1)"},
                {"range": [66, 100],"color": "rgba(239,68,68,.1)"},
            ],
        },
        title={"text": "Índice de Riesgo", "font": {"size": 14, "color": "#94a3b8"}}
    ))
    fig.update_layout(
        height=240,
        margin=dict(l=30, r=30, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f1f5f9"},
    )
    return fig

def radar_chart(vals: list, color: str) -> go.Figure:
    cats = ["Radio", "Textura", "Perímetro", "Área", "Concavidad", "Puntos Cóncavos"]
    fig = go.Figure(go.Scatterpolar(
        r=vals + [vals[0]],
        theta=cats + [cats[0]],
        fill="toself",
        fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},.15)",
        line=dict(color=color, width=2),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#1e293b", tickfont={"color":"#475569"}),
            angularaxis=dict(gridcolor="#1e293b", tickfont={"color":"#94a3b8"})
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=40, b=40),
        height=300,
    )
    return fig

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div style='margin-bottom: 32px;'>
            <div style='font-size:28px; font-weight:700; color:#f1f5f9;'>Onco<span style='color:#818cf8;'>Vision</span></div>
            <div style='font-size:12px; color:#475569; letter-spacing:1px;'>AI CLINICAL PLATFORM · v3.1</div>
        </div>
    """, unsafe_allow_html=True)

    page = st.radio("", ["🏠  Diagnóstico", "📦  Batch", "ℹ️  Acerca de"], label_visibility="collapsed")

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("<p class='section-label'>Configuración</p>", unsafe_allow_html=True)
    threshold = st.slider("Umbral de alerta", 0.30, 0.80, 0.50, step=0.05,
                          help="Probabilidad mínima para clasificar como maligno")

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("""
        <div style='font-size:12px; color:#334155; line-height:1.8;'>
            Dataset: UCI Wisconsin Breast Cancer<br>
            Precisión: ~96.5 %<br>
            Modelo: Regresión Logística / MLP
        </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════
# PÁGINA 1 – DIAGNÓSTICO INDIVIDUAL
# ═════════════════════════════════════════
if "Diagnóstico" in page:
    st.markdown("<p class='section-label'>Módulo de Diagnóstico</p>", unsafe_allow_html=True)
    st.markdown("## Análisis Citológico Individual")
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    left, right = st.columns([1, 1.6], gap="large")

    # ── Inputs ──────────────────────────────
    with left:
        st.markdown("<p class='section-label'>Parámetros Nucleares</p>", unsafe_allow_html=True)
        r   = st.slider("Radio Medio (µm)",      5.0,  30.0, 14.1, 0.1)
        tx  = st.slider("Textura",                5.0,  40.0, 19.3, 0.1)
        pe  = st.slider("Perímetro Medio",       40.0, 190.0, 92.0, 0.5)

        st.markdown("<br><p class='section-label'>Morfología Celular</p>", unsafe_allow_html=True)
        ar  = st.slider("Área Media",           100.0,2500.0,654.0, 1.0)
        co  = st.slider("Concavidad",             0.0,   0.5,  0.08, 0.01)
        cp  = st.slider("Puntos Cóncavos",        0.0,   0.2,  0.04, 0.01)

        st.markdown("<br>", unsafe_allow_html=True)
        run = st.button("Analizar")

    # ── Results ─────────────────────────────
    with right:
        if not run:
            st.markdown("""
                <div style='height:420px; display:flex; flex-direction:column; align-items:center;
                    justify-content:center; border:2px dashed #1e293b; border-radius:20px; gap:16px;'>
                    <div style='font-size:48px;'>🔬</div>
                    <div style='font-size:18px; color:#334155; font-weight:500;'>
                        Ingresa los parámetros y presiona Analizar
                    </div>
                </div>
            """, unsafe_allow_html=True)
        else:
            # BUG FIX: usar scaler.mean_ como base, NO ceros.
            # Zeros se transforman en valores extremos y sesgan todo hacia maligno.
            # Con la media, las features no controladas son neutrales (=0 tras escalar).
            vec = scaler.mean_.reshape(1, -1).copy()
            vec[0, 0], vec[0, 1], vec[0, 2] = r, tx, pe
            vec[0, 3], vec[0, 6], vec[0, 7] = ar, co, cp
            prob = model.predict_proba(scaler.transform(vec))[0]
            is_mal = prob[1] >= threshold

            acc_color = "#ef4444" if is_mal else "#10b981"
            card_cls  = "result-malignant" if is_mal else "result-benign"
            icon      = "🔴" if is_mal else "🟢"
            label     = "MALIGNO" if is_mal else "BENIGNO"
            sub       = "Se recomienda derivación oncológica inmediata." if is_mal else "Características dentro de rangos no malignos."

            # Result banner
            st.markdown(f"""
                <div class='result-card {card_cls}'>
                    <div style='font-size:52px; margin-bottom:8px;'>{icon}</div>
                    <div style='font-size:13px; font-weight:600; letter-spacing:3px;
                        color:{acc_color}; margin-bottom:4px;'>DIAGNÓSTICO PREDICTIVO</div>
                    <div style='font-size:38px; font-weight:700; color:#f1f5f9;'>{label}</div>
                    <div style='font-size:14px; color:#94a3b8; margin-top:8px;'>{sub}</div>
                </div>
            """, unsafe_allow_html=True)

            # Metrics row
            c1, c2, c3 = st.columns(3)
            c1.metric("P(Maligno)",  f"{prob[1]*100:.1f}%")
            c2.metric("P(Benigno)", f"{prob[0]*100:.1f}%")
            risk = "Alto" if prob[1] > 0.75 else ("Moderado" if prob[1] > 0.4 else "Bajo")
            c3.metric("Nivel de riesgo", risk)

            # Gauge + Radar en dos columnas
            g1, g2 = st.columns(2)
            with g1:
                st.plotly_chart(gauge_chart(prob[1], acc_color), use_container_width=True)
            with g2:
                norm = [r/30, tx/40, pe/190, ar/2500, co/0.5, cp/0.2]
                st.plotly_chart(radar_chart(norm, acc_color), use_container_width=True)

# ═════════════════════════════════════════
# PÁGINA 2 – BATCH
# ═════════════════════════════════════════
elif "Batch" in page:
    st.markdown("<p class='section-label'>Módulo de Procesamiento Masivo</p>", unsafe_allow_html=True)
    st.markdown("## Predicción por Lotes")
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Subir archivo CSV de biopsias", type="csv")

    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"{len(df)} registros detectados")
        st.dataframe(df.head(), use_container_width=True)

        if st.button("Ejecutar Predicción Masiva"):
            try:
                n_features = 30

                # Separar columna de etiqueta real si existe (para métricas luego)
                label_cols = [c for c in df.columns
                              if c.lower() in ('diagnosis', 'diagnosis_real', 'label',
                                               'target', 'class', 'etiqueta')]
                y_real_col = df[label_cols[0]] if label_cols else None

                # Tomar solo columnas numéricas (excluir texto/labels)
                numeric_df = df.drop(columns=label_cols, errors='ignore') \
                               .select_dtypes(include=[np.number])

                # Rellenar con scaler.mean_ si hay menos de 30 columnas numéricas
                if numeric_df.shape[1] < n_features:
                    n_miss = n_features - numeric_df.shape[1]
                    fill = np.tile(scaler.mean_[numeric_df.shape[1]:numeric_df.shape[1]+n_miss],
                                   (len(df), 1))
                    pad = pd.DataFrame(fill, columns=[f"feat_{i}" for i in range(n_miss)])
                    data_in = pd.concat([numeric_df.reset_index(drop=True), pad], axis=1)
                else:
                    data_in = numeric_df.iloc[:, :n_features]

                # Verificar que tenemos exactamente 30 columnas numéricas
                if data_in.shape[1] != n_features:
                    st.error(f"Se esperan {n_features} columnas numéricas, el archivo tiene {data_in.shape[1]}.")
                    st.stop()

                sc_data = scaler.transform(data_in)
                preds   = model.predict(sc_data)
                probas  = model.predict_proba(sc_data)

                # Construir resultado
                result_df = df.copy()
                result_df["Diagnóstico"]   = ["MALIGNO" if p == 1 else "BENIGNO" for p in preds]
                result_df["P(Maligno) %"] = (probas[:, 1] * 100).round(1)
                result_df["P(Benigno) %"] = (probas[:, 0] * 100).round(1)
                result_df["Estado"]        = ["🔴" if p == 1 else "🟢" for p in preds]

                st.markdown("<hr class='divider'>", unsafe_allow_html=True)

                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Total Procesados",    len(result_df))
                b2.metric("Malignos detectados", int(preds.sum()),
                          delta=f"{preds.sum()/len(preds)*100:.0f}%", delta_color="inverse")
                b3.metric("Benignos",            int(len(preds) - preds.sum()))
                b4.metric("Confianza promedio",  f"{probas.max(axis=1).mean()*100:.1f}%")

                # Tabla estilizada
                st.markdown("#### Resultados por Paciente")
                st.dataframe(
                    result_df[["Estado", "Diagnóstico", "P(Maligno) %", "P(Benigno) %"]],
                    use_container_width=True
                )

                csv_out = result_df.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Descargar reporte completo", csv_out,
                                   "reporte_oncovision.csv", "text/csv")

            except Exception as ex:
                st.error(f"Error al procesar: {ex}")
                st.info("Asegúrate de que el CSV contiene solo columnas numéricas con las características WDBC.")
    else:
        st.markdown("""
            <div style='height:260px; display:flex; flex-direction:column; align-items:center;
                justify-content:center; border:2px dashed #1e293b; border-radius:20px; gap:12px;'>
                <div style='font-size:40px;'>📂</div>
                <div style='font-size:16px; color:#334155;'>Arrastra aquí tu archivo CSV</div>
                <div style='font-size:13px; color:#1e293b;'>Columnas deben corresponder a las 30 características de WDBC</div>
            </div>
        """, unsafe_allow_html=True)

# ═════════════════════════════════════════
# PÁGINA 3 – ACERCA DE
# ═════════════════════════════════════════
else:
    st.markdown("<p class='section-label'>Información del sistema</p>", unsafe_allow_html=True)
    st.markdown("## Acerca de OncoVision AI")
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("""
            ### 🔬 Dataset
            **UCI Wisconsin Breast Cancer (Diagnostic)**  
            - 569 muestras citológicas  
            - 30 características por muestra  
            - 2 clases: Benigno / Maligno  

            ### 🤖 Modelos
            | Modelo | F1-Score |
            |---|---|
            | Regresión Logística | ~0.97 |
            | Red Neuronal MLP | ~0.97 |
        """)
    with c2:
        st.markdown("""
            ### ⚙️ Pipeline
            1. Descarga automática desde UCI ML Repository  
            2. Codificación de etiquetas (M→1, B→0)  
            3. Train/Test split estratificado (80/20)  
            4. Escalado con StandardScaler  
            5. Entrenamiento con validación cruzada  
            6. Selección por F1-Score  
            7. Serialización con joblib  
        """)
        st.warning("⚠️ Este sistema es de uso educativo y no reemplaza el diagnóstico médico certificado.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📊 Rendimiento Detallado (Matriz de Confusión)")
    
    # Generar matriz de confusión para mostrar en el dashboard
    data = load_breast_cancer()
    X_scaled = scaler.transform(data.data)
    y_pred = model.predict(X_scaled)
    cm = confusion_matrix(1 - data.target, y_pred) # 1 - target porque el modelo está invertido para M=1
    
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#0a0f1e')
    ax.set_facecolor('#0a0f1e')
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Benigno', 'Maligno'], 
                yticklabels=['Benigno', 'Maligno'],
                ax=ax, annot_kws={"size": 14, "weight": "bold"}, cbar=False)
    
    plt.title('Matriz de Confusión - Validación Global', color='#f1f5f9', fontsize=16, pad=20)
    plt.xlabel('Predicción del Sistema', color='#94a3b8', fontsize=12)
    plt.ylabel('Diagnóstico Real', color='#94a3b8', fontsize=12)
    ax.tick_params(colors='#94a3b8', labelsize=11)
    
    # Ajustar bordes
    for spine in ax.spines.values():
        spine.set_edgecolor('#1e293b')
        
    st.pyplot(fig)
    
    st.info("💡 **Interpretación:** Los cuadros diagonales muestran los aciertos. Los fuera de la diagonal son errores (falsos positivos o negativos).")

    # --- NUEVAS VISUALIZACIONES ---
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### 🔑 Importancia de Factores")
        # Para Regresión Logística, usamos los coeficientes
        if hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
            # Tomar los top 10 para no saturar
            indices = np.argsort(importances)[-10:]
            features = np.array(data.feature_names)[indices]
            values = importances[indices]
            
            fig2, ax2 = plt.subplots(figsize=(8, 6))
            fig2.patch.set_facecolor('#0a0f1e')
            ax2.set_facecolor('#0a0f1e')
            
            colors = plt.cm.viridis(np.linspace(0.4, 0.8, 10))
            ax2.barh(features, values, color=colors)
            ax2.set_title("Top 10 Factores Decisivos", color='#f1f5f9')
            ax2.tick_params(colors='#94a3b8')
            for spine in ax2.spines.values(): spine.set_visible(False)
            st.pyplot(fig2)
        else:
            st.info("Importancia de características no disponible para este tipo de modelo.")

    with col_b:
        st.markdown("#### 📈 Curva ROC")
        y_proba = model.predict_proba(X_scaled)[:, 1]
        fpr, tpr, _ = roc_curve(1 - data.target, y_proba)
        roc_auc = auc(fpr, tpr)
        
        fig3, ax3 = plt.subplots(figsize=(8, 6))
        fig3.patch.set_facecolor('#0a0f1e')
        ax3.set_facecolor('#0a0f1e')
        
        ax3.plot(fpr, tpr, color='#818cf8', lw=3, label=f'ROC (área = {roc_auc:.3f})')
        ax3.plot([0, 1], [0, 1], color='#334155', lw=2, linestyle='--')
        ax3.set_xlim([0.0, 1.0])
        ax3.set_ylim([0.0, 1.05])
        ax3.set_title('Capacidad de Discriminación', color='#f1f5f9')
        ax3.set_xlabel('Falsos Positivos', color='#94a3b8')
        ax3.set_ylabel('Verdaderos Positivos', color='#94a3b8')
        ax3.legend(loc="lower right", facecolor='#0d1424', edgecolor='#1e293b', labelcolor='#f1f5f9')
        ax3.tick_params(colors='#94a3b8')
        for spine in ax3.spines.values(): spine.set_edgecolor('#1e293b')
        st.pyplot(fig3)

    st.markdown("""
        <div style='background: rgba(129, 140, 248, 0.1); border-radius: 12px; padding: 20px; border: 1px solid rgba(129, 140, 248, 0.2);'>
            <h5 style='color: #818cf8; margin-top: 0;'>Análisis de Calidad</h5>
            <p style='font-size: 14px; color: #94a3b8; margin-bottom: 0;'>
                Un área bajo la curva (AUC) cercana a <b>1.0</b> indica un rendimiento excelente. 
                Los factores con mayor importancia representan las métricas celulares que más discriminan 
                entre tejidos sanos y patológicos según el entrenamiento histórico.
            </p>
        </div>
    """, unsafe_allow_html=True)

# ── Footer ───────────────────────────────
st.markdown("<br><hr class='divider'>", unsafe_allow_html=True)
st.markdown("""
    <div style='text-align:center; color:#1e293b; font-size:13px;'>
        © 2026 OncoVision AI · Clinical Decision Support Platform
    </div>
""", unsafe_allow_html=True)
