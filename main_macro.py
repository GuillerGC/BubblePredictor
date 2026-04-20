from metaflow import FlowSpec, step
import yfinance as yf
import pandas as pd
import numpy as np
import mlflow
import jax
import jax.numpy as jnp
from sklearn.model_selection import train_test_split
import json

# Importación de tus clases personalizadas en JAX
from model import SADFDetector, JAX_PCA, JAX_MLP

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

class MacroBubblePipeline(FlowSpec):

    @step
    def start(self):
        """1. INGESTA: Descarga de datos MACRO"""
        print("Iniciando Pipeline MACRO (Inversión a Largo Plazo)...")
        # Universo de datos expandido para evitar Sesgo de Sector
        self.tickers = [
            "AAPL", "MSFT", "GOOGL", "NVDA", "AMZN", "TSLA", "META", # Big Tech
            "XLF", "C", "GS", "JPM",                                 # Bancos
            "BTC-USD", "ETH-USD",                                    # Cripto
            "XOM", "CVX",                                            # Energía
            "SPY", "QQQ"                                             # Índices
        ]
        
        # MACRO: 1999 para capturar Crisis DotCom (2000) y Subprime (2008)
        df = yf.download(self.tickers, start="1999-01-01", auto_adjust=True)
        self.raw_data = df['Close'].dropna(how='all').ffill()
        self.next(self.feature_engineering)

    @step
    def feature_engineering(self):
        """2. PROCESAMIENTO: Features y Labeling por Ticker (Sin Frankenstein)"""
        print("Calculando Volatilidad, SADF y Etiquetas por Ticker...")
        dataset_list = []

        for ticker in self.tickers:
            precios = self.raw_data[ticker].dropna()
            # Necesitamos al menos 252 días (1 año) para el análisis Macro
            if len(precios) < 252: 
                continue

            # A. Volatilidad y Momentum
            returns = np.log(precios / precios.shift(1)).dropna()
            vol = returns.ewm(span=20).std()
            mom = precios.pct_change(5)

            # B. Modelo Primario: SADF Real
            # Para no colapsar la memoria, calculamos SADF con un min_window de 100
            print(f"   -> Procesando raíces unitarias para {ticker}...")
            prices_array = jnp.array(precios.values)
            sadf_values = SADFDetector.compute_sadf(prices_array, min_window=100)
            
            # Alinear índices
            df_ticker = pd.DataFrame(index=precios.index)
            df_ticker['volatility'] = vol
            df_ticker['momentum_frac'] = mom
            
            # El SADF empieza después del min_window, alineamos los arrays
            start_idx = len(precios) - len(sadf_values)
            df_ticker['sadf_stat'] = np.nan
            df_ticker.iloc[start_idx:, df_ticker.columns.get_loc('sadf_stat')] = np.array(sadf_values)
            df_ticker = df_ticker.dropna()

            # C. Meta-Labeling (Triple Barrera)
            # MACRO: Umbral estricto en 1.8 para cazar colapsos históricos
            primary_signals = (df_ticker['sadf_stat'] > 1.8).astype(int)
            events = primary_signals[primary_signals == 1].index

            if len(events) > 0:
                labels = apply_triple_barrier(precios, events, [2, 1], df_ticker['volatility'])
                df_final = df_ticker.join(labels, how='inner').dropna()
                dataset_list.append(df_final)

        self.meta_dataset = pd.concat(dataset_list, ignore_index=True) if dataset_list else pd.DataFrame()
        print(f"Dataset MACRO final creado con {len(self.meta_dataset)} eventos de crisis.")
        self.next(self.compute_pca_step)

    @step
    def compute_pca_step(self):
        """3. PCA: Reducción de dimensiones (Vital para la Red Neuronal)"""
        if not self.meta_dataset.empty:
            X_raw = jnp.array(self.meta_dataset[['volatility', 'momentum_frac', 'sadf_stat']].values)
            self.X_pca, self.pca_components = JAX_PCA.compute_pca(X_raw, n_components=2)
            print("PCA completado.")
        else:
            print("Sin datos para PCA.")
            self.X_pca = jnp.array([])
            self.pca_components = jnp.array([])
        self.next(self.train_meta_model)

    @step
    def train_meta_model(self):
        """4. MODELO SECUNDARIO: Red Neuronal MLP en JAX"""
        if self.X_pca.size > 0 and len(self.meta_dataset) > 5:
            print("Entrenando JAX MLP sobre componentes de PCA...")
            X = self.X_pca
            y = jnp.array(self.meta_dataset['target'].values)
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y
            )
            
            mlflow.set_experiment("Macro_Burbujas_MLP")
            key = jax.random.PRNGKey(42)
            params = JAX_MLP.init_params(input_dim=X.shape[1], hidden_dim=12, key=key)
            
            # Entrenamiento (Más épocas porque tenemos muchos más datos)
            for i in range(15000):
                params = JAX_MLP.update(params, X_train, y_train, 0.01)
            
            self.final_weights = params
            
            # --- BLOQUE DE PERSISTENCIA (deploy_macro.json) ---
            print("Exportando artefactos de modelo MACRO...")
            
            model_export = {
                "mlp_params": jax.tree_util.tree_map(lambda x: x.tolist(), self.final_weights),
                "pca_components": self.pca_components.tolist(),
                "feature_stats": {
                    "mean": self.meta_dataset[['volatility', 'momentum_frac', 'sadf_stat']].mean().to_dict(),
                    "std": self.meta_dataset[['volatility', 'momentum_frac', 'sadf_stat']].std().to_dict()
                },
                "metadata": {
                    "version": "1.0-Macro",
                    "n_samples": len(self.meta_dataset),
                    "model_type": "MLP_JAX",
                    "threshold": 1.8
                }
            }
            
            with open("deploy_macro.json", "w") as f:
                json.dump(model_export, f, indent=4)
            
            print("Archivo 'deploy_macro.json' generado exitosamente.")
            
        else:
            print("No hay suficientes datos para exportar un modelo válido.")
            self.final_weights = None

        self.next(self.end)

    @step
    def end(self):
        """Fin"""
        print("🎉 Proceso MACRO terminado.")

if __name__ == '__main__':
    MacroBubblePipeline()