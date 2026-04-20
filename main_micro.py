from metaflow import FlowSpec, step
import yfinance as yf
import pandas as pd
import numpy as np
import mlflow
import jax
import jax.numpy as jnp
from sklearn.model_selection import train_test_split
import json

# Importación de tus clases JAX 
from model import SADFDetector, JAX_AdaBoost

def apply_triple_barrier(prices, events, pt_sl, target_vol, vertical_barrier_days=20):
    labels = []
    for t_event in events:
        window = prices.loc[t_event:].iloc[:vertical_barrier_days]
        if len(window) < 2: continue
        start_price = window.iloc[0]
        vol = target_vol.loc[t_event]
        ub = start_price * (1 + pt_sl[0] * vol)
        lb = start_price * (1 - pt_sl[1] * vol)
        label = 0
        for t in window.index:
            price = window.loc[t]
            if price >= ub:
                label = 1
                break
            elif price <= lb:
                label = 0
                break
        labels.append({'time': t_event, 'target': label})
    return pd.DataFrame(labels).set_index('time')

class MicroBubblePipeline(FlowSpec):

    @step
    def start(self):
        """1. INGESTA: Descarga de datos"""
        print("Iniciando Pipeline MICRO (Swing Trading)...")
        self.tickers = [
            "AAPL", "MSFT", "GOOGL", "NVDA", "AMZN", "TSLA", "META", # Big Tech
            "XLF", "C", "GS", "JPM",                                 # Bancos (Baja volatilidad)
            "BTC-USD", "ETH-USD",                                    # Cripto (Extrema volatilidad)
            "XOM", "CVX",                                            # Energía
            "SPY", "QQQ"                                             # Índices del Mercado
        ]
        
        # Usamos datos desde 2018 para capturar múltiples ciclos cortos
        df = yf.download(self.tickers, start="2018-01-01", auto_adjust=True)
        self.raw_data = df['Close'].dropna(how='all').ffill()
        self.next(self.feature_engineering)

    @step
    def feature_engineering(self):
        """2. PROCESAMIENTO: Features y Labeling por cada Ticker"""
        print("Calculando Volatilidad, SADF y Etiquetas por Ticker...")
        dataset_list = []

        for ticker in self.tickers:
            precios = self.raw_data[ticker].dropna()
            if len(precios) < 100: 
                continue

            # A. Volatilidad y Momentum (Corto plazo: span=20)
            returns = np.log(precios / precios.shift(1)).dropna()
            vol = returns.ewm(span=20).std()
            mom = precios.pct_change(5)

            # B. SADF (Aproximación rápida a 90 días para micro-burbujas)
            media_90 = precios.rolling(window=90).mean()
            std_90 = precios.rolling(window=90).std()
            sadf_aprox = (precios - media_90) / std_90

            # Consolidar features de este ticker
            df_ticker = pd.DataFrame({
                'volatility': vol,
                'momentum_frac': mom,
                'sadf_stat': sadf_aprox
            }).dropna()

            # C. Meta-Labeling (Triple Barrera)
            # Señal primaria: SADF > 1.2 (Sensible para Swing Trading)
            primary_signals = (df_ticker['sadf_stat'] > 1.2).astype(int)
            events = primary_signals[primary_signals == 1].index

            if len(events) > 0:
                labels = apply_triple_barrier(precios, events, [2, 1], df_ticker['volatility'])
                # Unimos features con la etiqueta de éxito/fracaso
                df_final = df_ticker.join(labels, how='inner').dropna()
                dataset_list.append(df_final)

        # Apilamos todo en un súper-dataset
        self.meta_dataset = pd.concat(dataset_list, ignore_index=True) if dataset_list else pd.DataFrame()
        print(f"Dataset final creado con {len(self.meta_dataset)} ejemplos de micro-burbujas.")
        self.next(self.train_meta_model)

    @step
    def train_meta_model(self):
        """3. MODELO SECUNDARIO: AdaBoost en JAX"""
        import json
        
        if len(self.meta_dataset) > 5:
            print("Entrenando Ensamble AdaBoost sobre variables crudas...")
            X = jnp.array(self.meta_dataset[['volatility', 'momentum_frac', 'sadf_stat']].values)
            y = jnp.array(self.meta_dataset['target'].values)
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y
            )
            
            mlflow.set_experiment("Micro_Burbujas_AdaBoost")
            
            # Entrenamiento del algoritmo
            self.ada_params = JAX_AdaBoost.train(X_train, y_train, n_estimators=50, num_thresholds=100)
            
            # --- BLOQUE DE PERSISTENCIA (deploy_micro.json) ---
            print("Exportando artefactos de modelo Micro...")
            
            model_export = {
                "ada_params": {
                    "features": self.ada_params["features"].tolist(),
                    "thresholds": self.ada_params["thresholds"].tolist(),
                    "polarities": self.ada_params["polarities"].tolist(),
                    "alphas": self.ada_params["alphas"].tolist()
                },
                "feature_stats": {
                    "mean": self.meta_dataset[['volatility', 'momentum_frac', 'sadf_stat']].mean().to_dict(),
                    "std": self.meta_dataset[['volatility', 'momentum_frac', 'sadf_stat']].std().to_dict()
                },
                "metadata": {
                    "version": "1.0-Micro",
                    "n_samples": len(self.meta_dataset),
                    "model_type": "AdaBoost_JAX"
                }
            }
            
            with open("deploy_micro.json", "w") as f:
                json.dump(model_export, f, indent=4)
            
            print("Archivo 'deploy_micro.json' generado exitosamente.")
            
        else:
            print("No hay suficientes datos para exportar un modelo válido.")

        self.next(self.end)

    @step
    def end(self):
        """Fin"""
        print("Proceso Micro terminado.")

if __name__ == '__main__':
    MicroBubblePipeline()