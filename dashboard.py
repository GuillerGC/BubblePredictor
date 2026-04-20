import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --- 1. CONFIGURACIÓN DE PÁGINA Y ESTILO ---
st.set_page_config(
    page_title="Bubble Intelligence | Meta-Labeling",
    page_icon="🫧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inyectamos CSS personalizado para imitar la limpieza de Stock Peers
st.markdown("""
<style>
    /* Ajuste de tipografía para las métricas */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem !important;
        font-weight: 700 !important;
    }
    /* Estilo para las tarjetas de recomendación */
    .recommendation-card {
        padding: 1.5rem;
        border-radius: 0.5rem;
        background-color: #1E1E1E;
        border-left: 5px solid;
        margin-bottom: 2rem;
    }
    .signal-strong { border-color: #FF4B4B; }
    .signal-weak { border-color: #FFA500; }
    .signal-none { border-color: #00CC96; }
</style>
""", unsafe_allow_html=True)

# --- 2. ENCABEZADO ---
st.title("📈 Bubble Intelligence Engine")
st.markdown("Sistema de Meta-Labeling basado en **Supremum ADF** y **JAX MLP**")
st.markdown("---")

# --- 3. BARRA LATERAL (CONTROLES) ---
with st.sidebar:
    st.header("⚙️ Parámetros de Análisis")
    ticker = st.text_input("Símbolo Financiero (Ticker)", value="NVDA").upper()
    dias = st.slider("Ventana de Análisis (Días)", min_value=30, max_value=252, value=90, step=10)
    
    st.markdown("<br>", unsafe_allow_html=True)
    analyze_btn = st.button("Ejecutar Modelo IA", type="primary", use_container_width=True)
    
    st.markdown("---")
    st.caption("ℹ️ El modelo requiere al menos 30 días de historia para calcular el estadístico SADF correctamente.")

# --- 4. LÓGICA PRINCIPAL ---
if analyze_btn:
    with st.spinner(f'Analizando estructura de mercado para {ticker}...'):
        try:
            # A. Descarga de datos
            df = yf.download(ticker, period=f"{dias}d", auto_adjust=True)
            
            if df is None or df.empty:
                st.error("⚠️ No se pudieron descargar datos para el ticker seleccionado.")
            elif len(df) < 30:
                st.error("⚠️ Datos insuficientes. El modelo SADF exige una ventana mínima de 30 días.")
            else:
                # B. Feature Engineering en tiempo real
                precios = df['Close'].to_numpy().tolist()
                
                # Cálculos exactos a como los entrenamos en Metaflow
                returns = np.log(np.array(precios)[1:] / np.array(precios)[:-1])
                volatilidad = float(pd.Series(returns).ewm(span=20).std().iloc[-1])
                momentum = float(pd.Series(precios).pct_change(5).iloc[-1])

                # C. Petición a la API local (FastAPI)
                payload = {
                    "prices": precios,
                    "volatility": volatilidad,
                    "momentum_frac": momentum
                }
                
                # Asegúrate de que el puerto coincida con donde corre api.py (8000 u 8001)
                response = requests.post("http://localhost:8000/predict", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Extracción de respuestas
                    sadf_val = data['primary_model']['sadf_statistic']
                    is_exp = data['primary_model']['is_explosive']
                    conf = data['secondary_model']['mlp_confidence_score']
                    rec = data['recommendation']
                    
                    # --- 5. RENDERIZADO DEL DASHBOARD ---
                    
                    # Fila 1: Tarjeta de Recomendación Principal
                    if "STRONG" in rec:
                        css_class, icon, color = "signal-strong", "🚨", "Red"
                    elif "WEAK" in rec:
                        css_class, icon, color = "signal-weak", "⚠️", "Orange"
                    else:
                        css_class, icon, color = "signal-none", "✅", "Green"
                        
                    st.markdown(f"""
                        <div class="recommendation-card {css_class}">
                            <h3 style="margin-top: 0; color: {color};">{icon} Veredicto del Modelo</h3>
                            <p style="font-size: 1.1rem; margin-bottom: 0;">{rec}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Fila 2: Métricas en columnas
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            label="Modelo Primario (SADF)", 
                            value=f"{sadf_val:.3f}", 
                            delta="Explosivo (Burbuja)" if is_exp else "Régimen Estable",
                            delta_color="inverse" if is_exp else "normal"
                        )
                    
                    with col2:
                        st.metric(
                            label="Filtro Secundario (MLP Confidence)", 
                            value=f"{conf * 100:.2f}%",
                            delta="Alta Fiabilidad" if conf > 0.6 else "Posible Falso Positivo",
                            delta_color="normal" if conf > 0.6 else "inverse"
                        )
                        
                    with col3:
                        st.metric(
                            label="Volatilidad Actual", 
                            value=f"{volatilidad * 100:.2f}%",
                            delta="Calculado vs EMA 20",
                            delta_color="off"
                        )
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Fila 3: Gráfico Interactivo Plotly
                    st.subheader(f"Evolución del Precio: {ticker}")
                    
                    fig = go.Figure(data=[go.Candlestick(
                        x=df.index,
                        open=df['Open'].to_numpy(),
                        high=df['High'].to_numpy(),
                        low=df['Low'].to_numpy(),
                        close=df['Close'].to_numpy(),
                        name="Precio"
                    )])
                    
                    # Estilo oscuro y limpio tipo Stock Peers
                    fig.update_layout(
                        template="plotly_dark",
                        margin=dict(l=0, r=0, t=30, b=0),
                        xaxis_rangeslider_visible=False,
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        yaxis_title="Precio (USD)",
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                else:
                    st.error(f"Error del servidor IA: {response.text}")
                    
        except requests.exceptions.ConnectionError:
            st.error("🚨 Conexión rechazada: Asegúrate de que tu `api.py` está corriendo en otra terminal en el puerto 8001.")
        except Exception as e:
            st.error(f"Ocurrió un error procesando los datos: {str(e)}")

# Estado vacío al inicio
if not analyze_btn:
    st.info("👈 Ingresa un Ticker en la barra lateral y haz clic en 'Ejecutar Modelo IA' para comenzar el análisis.")