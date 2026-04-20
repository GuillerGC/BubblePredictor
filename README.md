# Proyecto StockPeers

Este proyecto contiene una API, un dashboard interactivo y modelos de Machine Learning gestionados con MLflow.

## Requisitos Previos

- **Python**: 3.12 (recomendado según el entorno actual)
- Entorno virtual para aislar las dependencias.

## Configuración del Entorno

1. **Crear el entorno virtual:**

   ```bash
   python -m venv venv_pro
   ```

2. **Activar el entorno virtual:**
   - **En Windows (PowerShell/CMD):**
     ```bash
     .\venv_pro\Scripts\activate
     ```
   - **En Linux / macOS / WSL:**
     ```bash
     source venv_pro/bin/activate
     ```

3. **Instalar dependencias:**
   Si dispones de un archivo `requirements.txt`, ejecuta:
   ```bash
   pip install -r requirements.txt
   ```
   _(Las dependencias principales utilizadas en el proyecto incluyen: `fastapi`, `uvicorn`, `streamlit`, `mlflow`, `metaflow`, `pandas`, etc.)_

## Ejecución del Proyecto

Al ser un proyecto desarrollado en Python, no es necesaria una fase de "compilación" estricta, pero sí requiere levantar cada uno de sus servicios:

### 1. Iniciar la API (FastAPI)

Para levantar el servidor backend:

```bash
uvicorn api:app --reload
```

La API estará disponible en `http://localhost:8000`. Puedes consultar la documentación interactiva en `http://localhost:8000/docs`.

### 2. Iniciar el Dashboard (Streamlit)

Para arrancar la interfaz visual:

```bash
streamlit run dashboard.py
```

El panel de control se abrirá en tu navegador (por defecto en `http://localhost:8501`).

### 3. Explorador de Modelos (MLflow)

Dado que el proyecto almacena el registro de entrenamiento en la carpeta `mlruns/`, puedes arrancar el servidor de MLflow UI para visualizar los modelos y parámetros:

```bash
mlflow ui
```

Accede a `http://localhost:5000` en tu explorador web.

### 4. Ejecutar Flujos de Modelado Secundarios

Puedes ejecutar tus scripts de datos y modelos directamente usando Python:

```bash
python main_macro.py
python main_micro.py
python model.py
```
