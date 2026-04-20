import jax
import jax.numpy as jnp
from functools import partial
from jax import grad, jit, vmap
# --- MODELOS DE CLASIFICACIÓN (META-LABELING) ---

class LinearClassifier:
    """Implementación de Clasificador Lineal"""
    @staticmethod
    def init_params(input_dim, key):
        w_key, b_key = jax.random.split(key)
        return {"w": jax.random.normal(w_key, (input_dim,)), "b": jax.random.normal(b_key, ())}

    @staticmethod
    def predict(params, x):
        return jnp.dot(x, params["w"]) + params["b"]

    @staticmethod
    def loss_fn(params, x, y):
        preds = LinearClassifier.predict(params, x)
        return 0.5 * jnp.mean((y - preds)**2)

    @staticmethod 
    @jit
    def update(params, x, y, lr):
        grads = grad(LinearClassifier.loss_fn)(params, x, y)
        return jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)

class LogisticClassifier:
    """Implementación de Clasificador Logístico"""
    @staticmethod
    def init_params(input_dim, key):
        w_key, b_key = jax.random.split(key)
        return {"w": jax.random.normal(w_key, (input_dim,)) * jnp.sqrt(2/input_dim), "b": jnp.zeros(())}

    @staticmethod
    def predict(params, x):
        h = jnp.dot(x, params["w"]) + params["b"]
        return jax.nn.sigmoid(h)

    @staticmethod
    def loss_fn(params, x, y):
        preds = LogisticClassifier.predict(params, x)
        epsilon = 1e-7
        return -jnp.mean(y * jnp.log(preds + epsilon) + (1 - y) * jnp.log(1 - preds + epsilon))

    @staticmethod
    @jit
    def update(params, x, y, lr):
        grads = grad(LogisticClassifier.loss_fn)(params, x, y)
        return jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)

# --- MODELO PRIMARIO: DETECCIÓN DE EXPLOSIVIDAD (SADF) ---
class SADFDetector:
    """Implementación del Supremum Augmented Dickey-Fuller en JAX"""
    
    @staticmethod
    @jit
    def solve_ols(y, x):
        xtx_inv = jnp.linalg.inv(jnp.dot(x.T, x))
        beta = jnp.dot(xtx_inv, jnp.dot(x.T, y))
        residuals = y - jnp.dot(x, beta)
        sigma2 = jnp.sum(residuals**2) / (x.shape[0] - x.shape[1])
        std_beta = jnp.sqrt(jnp.diag(sigma2 * xtx_inv))
        return beta, std_beta

    @staticmethod
    def get_adf_stat(y):
        y_diff = jnp.diff(y)
        y_lag = y[:-1]
        x = jnp.column_stack([y_lag, jnp.ones((y_diff.shape[0], 1))])
        beta, std_err = SADFDetector.solve_ols(y_diff, x)
        return beta[0] / std_err[0]

    @staticmethod
    def compute_sadf(series, min_window=20):
        n = len(series)
        sadf_stats = []
        for t in range(min_window, n):
            t_stat = SADFDetector.get_adf_stat(series[:t])
            sadf_stats.append(t_stat)
        return jnp.array(sadf_stats)



class JAX_MLP:
    """Perceptrón Multicapa con Regularización L2 para Meta-Labeling"""
    
    @staticmethod
    def init_params(input_dim, hidden_dim, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        return {
            "w1": jax.random.normal(k1, (input_dim, hidden_dim)) * jnp.sqrt(2/input_dim),
            "b1": jnp.zeros((hidden_dim,)),
            "w2": jax.random.normal(k2, (hidden_dim, 1)) * jnp.sqrt(2/hidden_dim),
            "b2": jnp.zeros((1,))
        }

    @staticmethod
    def predict(params, x):
        z1 = jnp.dot(x, params["w1"]) + params["b1"]
        a1 = jax.nn.relu(z1)
        logits = jnp.dot(a1, params["w2"]) + params["b2"]
        return jax.nn.sigmoid(logits).flatten()

    @staticmethod
    def loss_fn(params, x, y, l2_lambda=0.01):
        preds = JAX_MLP.predict(params, x)
        epsilon = 1e-7
        # Binary Cross-Entropy
        bce = -jnp.mean(y * jnp.log(preds + epsilon) + (1 - y) * jnp.log(1 - preds + epsilon))
        # Regularización L2 para evitar overfitting en eventos raros
        l2_penalty = l2_lambda * (jnp.sum(params["w1"]**2) + jnp.sum(params["w2"]**2))
        return bce + l2_penalty

    @staticmethod 
    @jit
    def update(params, x, y, lr):
        grads = grad(JAX_MLP.loss_fn)(params, x, y)
        return jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)  


class JAX_PCA:
    """Implementación de PCA usando Descomposición de Valores Singulares (SVD)"""
    
    @staticmethod
    @partial(jit, static_argnums=(1,)) 
    def compute_pca(x, n_components):
        # 1. Centrar los datos (Media 0)
        x_centered = x - jnp.mean(x, axis=0)
        
        # 2. Descomposición SVD: X = U * S * Vh
        u, s, vh = jnp.linalg.svd(x_centered, full_matrices=False)
        
        # 3. Proyectar sobre los componentes principales
        components = vh[:n_components].T
        x_pca = jnp.dot(x_centered, components)
        
        return x_pca, components

class JAX_AdaBoost:
    """
    AdaBoost con Decision Stumps optimizado para compilación JIT.
    Ideal para cazar micro-burbujas en horizontes de corto plazo.
    """
    
    @staticmethod
    @jit
    def _evaluate_stump(x_col, y, weights, thresholds):
        """
        Evalúa un vector de posibles cortes (thresholds) en paralelo para una sola variable.
        """
        # x_col: (N,) | y: (N,) en {-1, 1} | weights: (N,) | thresholds: (T,)
        
        # Generamos predicciones para todos los umbrales simultáneamente (Shape: T, N)
        pred_positive = jnp.where(x_col[None, :] >= thresholds[:, None], 1.0, -1.0)
        pred_negative = jnp.where(x_col[None, :] < thresholds[:, None], 1.0, -1.0)
        
        # Calculamos el error ponderado para ambas polaridades
        err_pos = jnp.sum(jnp.where(pred_positive != y[None, :], weights[None, :], 0.0), axis=1)
        err_neg = jnp.sum(jnp.where(pred_negative != y[None, :], weights[None, :], 0.0), axis=1)
        
        # Buscamos el índice del menor error
        best_idx_pos = jnp.argmin(err_pos)
        best_err_pos = err_pos[best_idx_pos]
        
        best_idx_neg = jnp.argmin(err_neg)
        best_err_neg = err_neg[best_idx_neg]
        
        # Elegimos la mejor polaridad (Mayor o Menor que el umbral)
        is_pos_better = best_err_pos < best_err_neg
        
        best_err = jnp.where(is_pos_better, best_err_pos, best_err_neg)
        best_thresh = jnp.where(is_pos_better, thresholds[best_idx_pos], thresholds[best_idx_neg])
        polarity = jnp.where(is_pos_better, 1.0, -1.0)
        
        return best_err, best_thresh, polarity

    @staticmethod
    def train(X, y, n_estimators=50, num_thresholds=100):
        """
        Bucle de entrenamiento clásico de AdaBoost. 
        Mantenemos el bucle en Python pero ejecutamos la búsqueda pesada en JAX.
        """
        # Convertimos las etiquetas {0, 1} internamente a {-1, 1} para la matemática de AdaBoost
        y_ada = jnp.where(y <= 0, -1.0, 1.0)
        N, D = X.shape
        weights = jnp.ones(N) / N
        
        # Pre-calcular el grid de búsqueda basado en los mínimos y máximos de los datos
        mins = jnp.min(X, axis=0)
        maxs = jnp.max(X, axis=0)
        
        features, thresholds, polarities, alphas = [], [], [], []
        
        for t in range(n_estimators):
            best_err = jnp.inf
            best_feat = -1
            best_thresh = 0.0
            best_pol = 1.0
            
            # Buscamos el mejor 'Stump' iterando por cada columna (Volatilidad, Momentum, SADF)
            for d in range(D):
                thresh_grid = jnp.linspace(mins[d], maxs[d], num_thresholds)
                err, thresh, pol = JAX_AdaBoost._evaluate_stump(X[:, d], y_ada, weights, thresh_grid)
                
                if err < best_err:
                    best_err = err
                    best_feat = d
                    best_thresh = thresh
                    best_pol = pol
            
            # Cálculo de la influencia del Stump (Alpha)
            epsilon = jnp.clip(best_err, 1e-10, 1 - 1e-10)
            alpha = 0.5 * jnp.log((1.0 - epsilon) / epsilon)
            
            # Actualizamos la distribución de pesos exponenciales
            preds = jnp.where(best_pol * (X[:, best_feat] - best_thresh) >= 0, 1.0, -1.0)
            weights = weights * jnp.exp(-alpha * y_ada * preds)
            weights = weights / jnp.sum(weights)
            
            # Guardamos los parámetros del comité
            features.append(best_feat)
            thresholds.append(best_thresh)
            polarities.append(best_pol)
            alphas.append(alpha)
            
        return {
            "features": jnp.array(features, dtype=jnp.int32),
            "thresholds": jnp.array(thresholds),
            "polarities": jnp.array(polarities),
            "alphas": jnp.array(alphas)
        }

    @staticmethod
    @jit
    def predict_proba(params, X):
        """
        Inferencia ultrarrápida utilizando 'vmap' para ejecutar todo el ensamble en paralelo.
        """
        features = params["features"]
        thresholds = params["thresholds"]
        polarities = params["polarities"]
        alphas = params["alphas"]
        
        def compute_stump(f, t, p, a):
            # Predicción discreta del stump multiplicada por su peso alpha
            pred = jnp.where(p * (X[:, f] - t) >= 0, 1.0, -1.0)
            return a * pred
            
        # Vectorizamos la evaluación de los 50 árboles al mismo tiempo
        stump_preds = vmap(compute_stump)(features, thresholds, polarities, alphas)
        
        # Sumatoria ponderada de los votos del ensamble: F(x)
        F_x = jnp.sum(stump_preds, axis=0)
        
        # Calibración de probabilidad (Platt Scaling)
        proba = jax.nn.sigmoid(2.0 * F_x)
        return proba