import importlib
import os
import tempfile

# El modelo de las pruebas se guarda en una carpeta temporal, no en el proyecto
os.environ["RUTA_MODELO"] = os.path.join(tempfile.mkdtemp(), "modelo_test.joblib")

from fastapi.testclient import TestClient

import main
from main import app

client = TestClient(app)


def test_modelo_coincide_con_taller():
    r = client.get("/modelo").json()
    assert round(r["pendiente"], 4) == 3.8929
    assert round(r["intercepto"], 4) == 1.1071
    assert r["r2"] > 0.99


def test_prediccion_10_habitantes():
    r = client.post("/predecir", json={"habitantes": 10})
    assert r.status_code == 200
    assert abs(r.json()["consumo_predicho"] - 40.04) < 0.01


def test_prediccion_get():
    assert client.get("/predecir/10").json()["consumo_predicho"] == 40.04


def test_validacion():
    assert client.post("/predecir", json={"habitantes": 0}).status_code == 422
    assert client.post("/predecir", json={"habitantes": "abc"}).status_code == 422


def test_reentrenar_y_reiniciar():
    r = client.post("/entrenar", json={"habitantes": [1, 2, 3], "consumo": [10, 20, 30]})
    assert r.status_code == 200
    assert client.post("/predecir", json={"habitantes": 4}).json()["consumo_predicho"] == 40.0
    assert client.post("/entrenar", json={"habitantes": [1, 1, 1], "consumo": [1, 2, 3]}).status_code == 422
    client.post("/reiniciar")
    assert client.get("/predecir/10").json()["consumo_predicho"] == 40.04


def test_joblib_persistencia():
    """Entrena, simula un reinicio del servidor y verifica que el modelo se cargó del archivo."""
    client.post("/entrenar", json={"habitantes": [1, 2, 3], "consumo": [10, 20, 30]})
    assert os.path.exists(os.environ["RUTA_MODELO"])

    recargado = importlib.reload(main)  # equivale a reiniciar el servidor
    c2 = TestClient(recargado.app)
    assert c2.get("/modelo").json()["origen"] == "cargado desde joblib"
    assert c2.post("/predecir", json={"habitantes": 4}).json()["consumo_predicho"] == 40.0

    # archivo dañado: debe reentrenar con los datos del taller sin romperse
    with open(os.environ["RUTA_MODELO"], "wb") as f:
        f.write(b"basura")
    recargado = importlib.reload(main)
    c3 = TestClient(recargado.app)
    assert c3.get("/predecir/10").json()["consumo_predicho"] == 40.04


def test_script_genera_pkl(tmp_path):
    import subprocess, sys
    r = subprocess.run([sys.executable, "-I", os.path.abspath("entrenar_modelo.py")],
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "modelo.pkl").exists()
    assert "40.03" in r.stdout
