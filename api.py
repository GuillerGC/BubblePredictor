from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import jax.numpy as jnp
import json
import uvicorn
import os

from model import SADFDetector, JAX_MLP

app = FastAPI(title="Bubble Intelligence API", version="1.0")

# --- 1. CARGA DE ARTEFACTOS (A PRUEBA DE BALAS) ---
print("Iniciando carga de modelo...")
if not os.path.exists("deploy_model.json"):
    print("ERROR: deploy_model.json no existe. Ejecuta main.py primero.")
    exit(1)

with open("deploy_model.json", "r") as f:
    artifacts = json.load(f)

# Convertimos EXPLÍCITAMENTE cada peso del MLP a un tensor de JAX
# Esto evita el error de "<class 'list'> at position 1"
mlp_params = {}
for key, value in artifacts["mlp_params"].items():
    mlp_params[key] = jnp.array(value)

# Convertimos la matriz del PCA y las medias
pca_components = jnp.array(artifacts["pca_components"])
train_means = artifacts["feature_stats"]["mean"]

print("Modelo cargado exitosamente en memoria JAX.")

# --- 2. ESQUEMA DE DATOS ---
class MarketData(BaseModel):
    prices: list[float]
    volatility: float
    momentum_frac: float

# --- 3. ENDPOINT ---
@app.post("/predict")
async def predict_bubble(req: MarketData):
    try:
        # A. Modelo Primario
        prices_jax = jnp.array(req.prices)
        sadf_stat = float(SADFDetector.get_adf_stat(prices_jax))
        is_bubble = sadf_stat > 1.2
        
        # B. Preparación PCA
        raw_features = jnp.array([req.volatility, req.momentum_frac, sadf_stat])
        mean_vec = jnp.array([train_means['volatility'], train_means['momentum_frac'], train_means['sadf_stat']])
        centered_features = raw_features - mean_vec
        
        # Ambas variables son jnp.array 100% garantizado
        pca_features = jnp.dot(centered_features, pca_components)
        
        # C. Inferencia MLP
        x_input = pca_features.reshape(1, -1)
        raw_pred = JAX_MLP.predict(mlp_params, x_input)
        confidence = float(raw_pred[0])
        
        # D. Lógica de Decisión
        if is_bubble and confidence > 0.6:
            action = "STRONG_SIGNAL: Riesgo alto de explosividad."
        elif is_bubble and confidence <= 0.6:
            action = "WEAK_SIGNAL: SADF activado, pero descartado por ruido."
        else:
            action = "NO_SIGNAL: Mercado estable."
            
        return {
            "status": "success",
            "primary_model": {
                "sadf_statistic": round(sadf_stat, 4),
                "is_explosive": is_bubble
            },
            "secondary_model": {
                "mlp_confidence_score": round(confidence, 4)
            },
            "recommendation": action
        }
    except Exception as e:
        # Devolvemos el error exacto a la interfaz web para depurar
        raise HTTPException(status_code=500, detail=f"Error interno JAX: {str(e)}")

if __name__ == "__main__":
    # Usamos el puerto 8001 por si el 8000 se quedó trabado antes
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)