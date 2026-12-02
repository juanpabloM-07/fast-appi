# API Consumo de Agua (Machine Learning)

API con FastAPI que expone el modelo de regresión lineal del taller:
predice el consumo mensual de agua según el número de habitantes.

## Instalar y ejecutar
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
Documentación interactiva: http://127.0.0.1:8000/docs

## Endpoints
| Método | Ruta | Descripción |
|---|---|---|
| GET | `/modelo` | Pendiente, intercepto, R² y error absoluto medio |
| GET | `/datos` | Datos con los que se entrenó |
| POST | `/predecir` | Body: `{"habitantes": 10}` |
| GET | `/predecir/{habitantes}` | Atajo, ej. `/predecir/10` |
| POST | `/entrenar` | Reentrena con `{"habitantes": [...], "consumo": [...]}` |
| POST | `/reiniciar` | Vuelve a los datos del taller |

## Ejemplo
```bash
curl -X POST http://127.0.0.1:8000/predecir -H "Content-Type: application/json" -d '{"habitantes": 10}'
# {"habitantes":10,"consumo_predicho":40.04}
```

## Pruebas
```bash
pip install -r requirements-dev.txt && pytest
```

## Despliegue en Render
1. Sube esta carpeta a un repositorio de GitHub.
2. En https://dashboard.render.com: **New +** → **Blueprint** (usa `render.yaml`) o **Web Service**.
3. Si usas Web Service: Build `pip install -r requirements.txt`, Start `uvicorn main:app --host 0.0.0.0 --port $PORT`.
4. Al terminar, abre `https://TU-SERVICIO.onrender.com/docs` (Swagger).

## Persistencia del modelo con joblib
- Al entrenar (al iniciar, en `/entrenar` o en `/reiniciar`) el modelo se guarda en `modelo.joblib`.
- Al iniciar el servidor, si el archivo existe se **carga** en vez de reentrenar; `GET /modelo` muestra el campo `origen` (`entrenado` o `cargado desde joblib`).
- Si el archivo está dañado, se reentrena con los datos del taller.
- Ruta configurable con la variable de entorno `RUTA_MODELO`.
- En Render (plan gratis) el disco es temporal: el archivo se pierde al reiniciar o redesplegar y se vuelve a generar con los datos del taller.
