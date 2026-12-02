"""Entrena el modelo del taller y lo guarda en modelo.pkl.

Ejecutar:  python entrenar_modelo.py
Genera:    modelo.pkl  (el modelo ya entrenado, listo para cargar sin reentrenar)
"""

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

RUTA_MODELO = "modelo.pkl"

# 1. Datos del taller
datos = {
    "habitantes": [1, 2, 3, 4, 5, 6, 7, 8],
    "consumo": [5, 9, 13, 16, 21, 24, 29, 32],
}
df = pd.DataFrame(datos)
x = df[["habitantes"]]
y = df["consumo"]

# 2. Entrenar
modelo = LinearRegression()
modelo.fit(x, y)
y_predicho = modelo.predict(x)

# 3. Guardar el modelo y todo lo necesario para la API en un solo archivo .pkl
paquete = {
    "modelo": modelo,
    "datos": df,
    "pendiente": float(modelo.coef_[0]),
    "intercepto": float(modelo.intercept_),
    "r2": float(modelo.score(x, y)),
    "mae": float(mean_absolute_error(y, y_predicho)),
    "origen": "entrenado",
}
joblib.dump(paquete, RUTA_MODELO)
print(f"Modelo guardado en {RUTA_MODELO}")

# 4. Comprobar que el archivo se puede cargar y predice igual
cargado = joblib.load(RUTA_MODELO)
prueba = pd.DataFrame({"habitantes": [10]})
print("Pendiente:", cargado["pendiente"])
print("Intercepto:", cargado["intercepto"])
print("R2:", cargado["r2"])
print("Prediccion con 10 habitantes:", cargado["modelo"].predict(prueba)[0])
