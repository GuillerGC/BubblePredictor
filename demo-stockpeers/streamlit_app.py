# -*- coding: utf-8 -*-
import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import requests      
import numpy as np   
from datetime import timedelta

st.set_page_config(
    page_title="Bubble Intelligence | Backtesting Pro",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
)

st.title("📈 Bubble Intelligence: Máquina del Tiempo")
st.markdown("Valida la precisión de la IA comparando sus predicciones con la evolución real del mercado.")

# --- BARRA LATERAL ---
with st.sidebar:
    st.header("⚙️ Configuración")
    
    # Selector de Tickers
    STOCKS = ["AAPL", "MSFT", "GOOGL", "NVDA", "AMZN", "TSLA", "META", "XLF", "C", "GS", "BTC-USD"]
    tickers = st.multiselect("Selecciona Tickers (El primero es el principal)", 
                             options=STOCKS, default=["NVDA", "AAPL"])
    
    # Horizonte de Tiempo (Historia para la IA)
    horizon_map = {"3 Meses": "3mo", "6 Meses": "6mo", "1 Año": "1y", "2 Años": "2y"}
    horizon = st.selectbox("Ventana de Historia (IA)", list(horizon_map.keys()), index=2)

    st.divider()
    
    # MÁQUINA DEL TIEMPO
    st.header("🕰️ Modo Backtesting")
    backtest_mode = st.checkbox("Activar Máquina del Tiempo", value=True)
    
    if backtest_mode:
        # Por defecto: Crisis de 2008 (Sector Financiero) o burbuja tecnológica reciente
        default_date = pd.to_datetime("2007-10-01") 
        analysis_date = st.date_input("Fecha de Análisis (Hoy es...)", value=default_date)
        st.info("La IA solo verá datos ANTERIORES a esta fecha. El gráfico mostrará el 'futuro' para validar.")
    else:
        analysis_date = pd.to_datetime("today")

if not tickers:
    st.info("Selecciona al menos una acción para comenzar.")
    st.stop()

# --- MOTOR DE DATOS (HISTORIA + FUTURO) ---
@st.cache_resource(show_spinner=False)
def load_backtest_engine(tickers, period_str, end_point):
    # 1. Datos para la IA (El pasado relativo al punto elegido)
    tickers_obj = yf.Tickers(tickers)
    hist_data = tickers_obj.history(period=period_str, end=end_point)["Close"]
    
    if backtest_mode:
        # 2. Datos para el Usuario (El 'futuro' para validar)
        # Descargamos 180 días adicionales después de la fecha de análisis
        future_limit = end_point + timedelta(days=180)
        full_data = tickers_obj.history(start=hist_data.index[0], end=future_limit)["Close"]
        return hist_data, full_data
    else:
        return hist_data, hist_data

try:
    # Ejecutamos el motor
    ia_data, viz_data = load_backtest_engine(tickers, horizon_map[horizon], analysis_date)
except Exception as e:
    st.error(f"Error descargando datos: {e}")
    st.stop()

# --- VISUALIZACIÓN PROFESIONAL (PLOTLY) ---
target = tickers[0]
fig = go.Figure()

# Línea de Historia (Lo que la IA procesa)
fig.add_trace(go.Scatter(
    x=ia_data.index, y=ia_data[target],
    mode='lines', name='Historia (IA)',
    line=dict(color='#00CC96', width=3)
))

if backtest_mode:
    # Línea de Futuro (La Verdad Realizada)
    future_data = viz_data[target][viz_data.index > ia_data.index[-1]]
    fig.add_trace(go.Scatter(
        x=future_data.index, y=future_data,
        mode='lines', name='Realización Futura (Verdad)',
        line=dict(color='#636EFA', width=3, dash='dot')
    ))
    
    # Línea Vertical de "Hoy" en el simulador
    fig.add_vline(x=ia_data.index[-1], line_width=2, line_dash="dash", line_color="white")
    fig.add_annotation(x=ia_data.index[-1], y=ia_data[target].iloc[-1],
                text="Día del Análisis", showarrow=True, arrowhead=1)

fig.update_layout(
    title=f"Evolución Real de {target} (USD)",
    template="plotly_dark",
    xaxis_title="Fecha",
    yaxis_title="Precio Real ($)",
    hovermode="x unified",
    height=500
)

st.plotly_chart(fig, use_container_width=True)

# --- DIAGNÓSTICO DE IA (CONGELADO EN EL TIEMPO) ---
st.markdown("---")
st.subheader(f"🤖 Veredicto de la IA en {ia_data.index[-1].strftime('%d %b, %Y')}")

try:
    precios_lista = ia_data[target].dropna().values.tolist()
    
    if len(precios_lista) >= 30:
        # Feature Engineering
        returns = np.log(np.array(precios_lista)[1:] / np.array(precios_lista)[:-1])
        vol = float(pd.Series(returns).ewm(span=20).std().iloc[-1])
        mom = float(pd.Series(precios_lista).pct_change(5).iloc[-1])
        
        # Llamada a la API local (asegúrate de que esté corriendo)
        payload = {"prices": precios_lista, "volatility": vol, "momentum_frac": mom}
        response = requests.post("http://localhost:8000/predict", json=payload, timeout=10)
        
        if response.status_code == 200:
            res = response.json()
            sadf = res['primary_model']['sadf_statistic']
            is_exp = res['primary_model']['is_explosive']
            conf = res['secondary_model']['mlp_confidence_score']
            rec = res['recommendation']
            
            c1, c2, c3 = st.columns([1, 1, 2])
            c1.metric("Estadístico SADF", f"{sadf:.2f}", 
                      delta="EXPLOSIVO" if is_exp else "ESTABLE", delta_color="inverse" if is_exp else "normal")
            c2.metric("Confianza de Red", f"{conf*100:.1f}%", 
                      delta="ALTA" if conf > 0.6 else "BAJA")
            
            with c3:
                if "STRONG" in rec: st.error(f"🚨 **ALERTA ROJA:** {rec}")
                elif "WEAK" in rec: st.warning(f"⚠️ **AVISO:** {rec}")
                else: st.success(f"✅ **ZONA SEGURA:** {rec}")
        else:
            st.error("API no disponible. Inicia `python3 api.py` para ver el diagnóstico.")
except Exception as e:
    st.error(f"Error en diagnóstico: {e}")

# --- COMPARATIVA CON PARES (NORMALIZADO) ---
with st.expander("Ver Comparativa con Pares (Normalizado)"):
    norm = viz_data.div(viz_data.iloc[0])
    st.line_chart(norm)