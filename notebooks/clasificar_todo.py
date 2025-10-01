# ==============================================================
# Script profesional para clasificar peticiones HTTP usando
# XGBoost con umbral optimizado y generar CSV con resultados
# ==============================================================

import pandas as pd
import re
import joblib
import warnings
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------
# Ignorar warnings innecesarios para mayor claridad
# --------------------------------------------------------------
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ==============================================================
# 1️⃣ Función para leer archivos de peticiones HTTP
# ==============================================================
def read_requests(file_path, label):
    """
    Lee un archivo .txt con peticiones HTTP.
    label: 0 = normal, 1 = ataque
    """
    with open(file_path, "r", encoding="latin-1") as f:
        requests = f.read().split("\n\n")
    return [(req.strip(), label) for req in requests if req.strip()]

# ==============================================================
# 2️⃣ Función para extraer features usadas por el modelo
# ============================================================== 
def extract_features(request):
    """
    Extrae las 7 features exactas usadas por el modelo profesional:
    - length: longitud de la petición
    - params: número de parámetros (& y =)
    - special_chars: caracteres especiales peligrosos
    - sql_keywords: palabras clave SQL
    - xss_patterns: patrones típicos de XSS
    - path_traversal: patrones de path traversal
    - method: 1 si POST, 0 si GET
    """
    length = len(request)
    params = request.count("&") + request.count("=")
    special_chars = len(re.findall(r"[\'\"<>;]", request))
    sql_keywords = len(re.findall(r"(DROP|SELECT|UNION|INSERT|DELETE|UPDATE|ALTER|CREATE|TRUNCATE)", request, re.IGNORECASE))
    xss_patterns = len(re.findall(r"(<script>|onerror|javascript:)", request, re.IGNORECASE))
    path_traversal = len(re.findall(r"\.\./|\.\.\\", request))
    method = 1 if request.startswith("POST") else 0
    return [length, params, special_chars, sql_keywords, xss_patterns, path_traversal, method]

# ==============================================================
# 3️⃣ Cargar modelo profesional (XGBoost + umbral optimizado)
# ============================================================== 
modelo_final = joblib.load("modelo_ids.pkl")
clf = modelo_final["modelo"]
best_threshold = float(modelo_final["threshold"])
print(f"✅ Modelo cargado correctamente con umbral optimizado = {best_threshold}")

# ==============================================================
# 4️⃣ Leer archivos de test
# ==============================================================
normal_file = "../dataset/normalTrafficTest.txt"
attack_file = "../dataset/anomalousTrafficTest.txt"

normal_data = read_requests(normal_file, 0)
attack_data = read_requests(attack_file, 1)

# Combinar todos los datos en un DataFrame
all_data = normal_data + attack_data
df = pd.DataFrame(all_data, columns=["request","label_real"])
print(f"Total peticiones a clasificar: {len(df)}")

# ==============================================================
# 5️⃣ Clasificación de todas las peticiones
# ============================================================== 
predictions = []
for req in tqdm(df["request"], desc="Clasificando peticiones"):
    features = extract_features(req)
    df_features = pd.DataFrame([features], columns=[
        "length", "params", "special_chars", "sql_keywords", 
        "xss_patterns", "path_traversal", "method"
    ])
    # Obtener probabilidad de ataque
    prob = clf.predict_proba(df_features)[:,1][0]
    # Aplicar umbral optimizado
    pred = 1 if prob >= best_threshold else 0
    predictions.append(pred)

# Guardar predicciones en el DataFrame
df["prediction"] = predictions
df["prediction_label"] = df["prediction"].apply(lambda x: "Ataque" if x==1 else "Normal")

# ==============================================================
# 6️⃣ Guardar CSV final
# ============================================================== 
csv_file = "todas_peticiones_clasificadas.csv"
df.to_csv(csv_file, index=False, encoding="utf-8")
print(f"✅ Archivo generado: {csv_file}")

# ==============================================================
# 7️⃣ Métricas de desempeño
# ==============================================================
print("\n📊 Reporte de clasificación:")
print(classification_report(df["label_real"], df["prediction"], target_names=["Normal","Ataque"]))

# Matriz de confusión
cm = confusion_matrix(df["label_real"], df["prediction"])
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal","Ataque"], yticklabels=["Normal","Ataque"])
plt.xlabel("Predicción")
plt.ylabel("Verdadero")
plt.title("Matriz de Confusión")
plt.show()

# ==============================================================
# 8️⃣ Función profesional para predecir nuevas peticiones
# ============================================================== 
def predict_request(request):
    """
    Retorna 'Ataque' o 'Normal' usando el modelo profesional con umbral optimizado
    """
    features = extract_features(request)
    df_features = pd.DataFrame([features], columns=[
        "length", "params", "special_chars", "sql_keywords", 
        "xss_patterns", "path_traversal", "method"
    ])
    prob = clf.predict_proba(df_features)[:,1][0]
    return "Ataque" if prob >= best_threshold else "Normal"

# ==============================================================
# 9️⃣ Prueba rápida
# ============================================================== 
sample_requests = [
    "GET /tienda1/publico/anadir.jsp?id=2&nombre=Jamón HTTP/1.1",
    "GET /tienda1/publico/anadir.jsp?id=2&nombre=Jam%F3n+Ib%E9rico&precio=85&cantidad=%27%3B+DROP+TABLE+usuarios%3B+SELECT+*+FROM+datos+WHERE+nombre+LIKE+%27%25&B1=A%F1adir+al+carrito HTTP/1.1",
    "POST /tienda1/publico/comentarios.jsp HTTP/1.1\nUser-Agent: Mozilla/5.0\nContent-Length: 50\n\nmensaje=<script>alert('XSS')</script>&usuario=admin"
]

for req in sample_requests:
    result = predict_request(req)
    print(f"Petición:\n{req}\nPredicción: {result}\n{'-'*60}")
