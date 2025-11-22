import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import io
import base64
import js
import sqlite3
from sqlalchemy import create_engine

# --- Variables Globales ---
df = None
model = None
X_col_name = "Variable X"
y_col_name = "Variable Y"

# --- Funciones de UI (Python-JS Bridge) ---
def show_status(message, type="info"):
    status_div = js.document.getElementById("status")
    status_div.innerHTML = f'<div class="status-message status-{type}">{message}</div>'
    # Auto-hide after 5 seconds
    js.setTimeout(lambda: status_div.setAttribute('style', 'display:none;'), 5000)
    js.setTimeout(lambda: status_div.setAttribute('style', 'display:block;'), 5100)

def update_scenario_headers(scenario):
    global X_col_name, y_col_name
    headers = {
        "temp": ("Tiempo (s)", "Temperatura (°C)"),
        "dist": ("Tiempo (s)", "Distancia (m)"),
        "energy": ("Masa (kg)", "Energía (J)"),
        "custom": ("Variable X (Independiente)", "Variable Y (Dependiente)")
    }
    X_col_name, y_col_name = headers.get(scenario, headers["custom"])
    js.document.getElementById("col-x-header").innerText = X_col_name
    js.document.getElementById("col-y-header").innerText = y_col_name

# --- Lógica Principal ---
def load_data_from_file(event):
    global df
    file_list = event.target.files
    if not file_list:
        return

    file = file_list[0]
    file_name = file.name.lower()
    content = file.bytes()

    try:
        if file_name.endswith('.csv'):
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        elif file_name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(io.BytesIO(content))
        elif file_name.endswith(('.db', '.sqlite')):
            conn = sqlite3.connect(':memory:')
            conn.executescript(content.decode('utf-8'))
            query = "SELECT name FROM sqlite_master WHERE type='table';"
            table_name = pd.read_sql_query(query, conn)['name'].iloc[0]
            df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
            conn.close()
        else:
            show_status("Formato de archivo no soportado.", "error")
            return
        
        if df.shape[1] < 2:
            show_status("El archivo debe tener al menos dos columnas.", "error")
            df = None
            return

        show_status(f"Archivo '{file.name}' cargado exitosamente con {len(df)} filas.", "success")
        df.columns = [X_col_name, y_col_name] + list(df.columns[2:])
        js.console.log(df.head())

    except Exception as e:
        show_status(f"Error al leer el archivo: {e}", "error")
        df = None

def load_data_from_manual_table():
    global df
    table = js.document.getElementById("manual-data-table")
    rows = table.querySelectorAll("tbody tr")
    data = []
    for row in rows:
        inputs = row.querySelectorAll("input")
        if len(inputs) == 2 and inputs[0].value and inputs[1].value:
            try:
                x_val = float(inputs[0].value)
                y_val = float(inputs[1].value)
                data.append({X_col_name: x_val, y_col_name: y_val})
            except ValueError:
                show_status("Por favor, ingresa solo valores numéricos.", "error")
                return None
    
    if not data:
        show_status("La tabla está vacía. Ingresa algunos datos.", "error")
        return None

    df = pd.DataFrame(data)
    show_status(f"Datos manuales cargados: {len(df)} filas.", "success")
    return df

def train_model(*args):
    global df, model
    
    source = js.document.querySelector('input[name="data-source"]:checked').value
    
    if source == "file":
        if df is None:
            show_status("Por favor, primero sube un archivo en la pestaña 'Datos de Entrenamiento'.", "error")
            return
    else: # manual
        if load_data_from_manual_table() is None:
            return

    X = df[[X_col_name]]
    y = df[y_col_name]

    model = LinearRegression()
    model.fit(X, y)

    m = model.coef_[0]
    b = model.intercept_
    r2 = model.score(X, y)

    js.document.getElementById("model-equation").innerText = f"Ecuación: {y_col_name} = {m:.4f} * ({X_col_name}) + {b:.4f}"
    js.document.getElementById("model-r2").innerText = f"Coeficiente de Determinación (R²): {r2:.4f}"
    
    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, color='blue', label='Datos Reales')
    plt.plot(X, model.predict(X), color='red', linewidth=2, label='Línea de Regresión')
    plt.title(f'Regresión Lineal: {y_col_name} vs. {X_col_name}')
    plt.xlabel(X_col_name)
    plt.ylabel(y_col_name)
    plt.legend()
    plt.grid(True)

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()

    plot_div = js.document.getElementById("plot")
    plot_div.innerHTML = f'<img src="data:image/png;base64,{img_base64}" alt="Gráfico de Regresión">'
    
    show_status("Modelo entrenado y visualizado con éxito.", "success")

def predict_value(*args):
    global model
    if model is None:
        show_status("Primero entrena un modelo en la pestaña 'Entrenar y Visualizar'.", "error")
        return

    input_val_str = js.document.getElementById("prediction-x-input").value
    if not input_val_str:
        show_status("Por favor, ingresa un valor para X.", "error")
        return
    
    try:
        input_val = float(input_val_str)
        prediction = model.predict([[input_val]])[0]
        result_div = js.document.getElementById("prediction-result")
        result_div.innerHTML = f'Predicción: Para {X_col_name} = {input_val}, el valor de {y_col_name} es aproximadamente <span style="color: var(--success-color);">{prediction:.4f}</span>'
    except ValueError:
        show_status("El valor ingresado no es un número válido.", "error")

# --- Conexión de Eventos y Inicialización ---
def setup_events():
    js.document.getElementById("file-input").addEventListener("change", load_data_from_file)
    js.document.getElementById("scenario-select").addEventListener("change", lambda e: update_scenario_headers(e.target.value))
    
    # Inicializar tabla manual con algunos datos de ejemplo
    update_scenario_headers("temp") # Escenario por defecto
    example_data = [
        (0, 20), (1, 21.5), (2, 23.1), (3, 24.8), (4, 26.5), (5, 28.2), (6, 30.0)
    ]
    for x, y in example_data:
        js.addTableRow(x, y)

# Ejecutar la configuración cuando PyScript esté listo
setup_events()