import json
import shutil
import tempfile
from pathlib import Path

import mlflow
import mlflow.artifacts
import mlflow.sklearn
import numpy as np
import pandas as pd

from modelo import EJEMPLO

RUTA_SELECCION = Path("seleccion.json")
DESTINO = Path("artifacts/modelo_seleccionado")


def leer_seleccion():
    return json.loads(RUTA_SELECCION.read_text())


def carga_modelo():
    """Carga el modelo descargado y comprueba que es el seleccionado."""
    seleccion = leer_seleccion()
    ruta_copia = DESTINO / "seleccion.json"
    if not ruta_copia.exists():
        raise RuntimeError(f"No hay modelo descargado en {DESTINO}. Ejecuta primero este script como principal.")
    copia = json.loads(ruta_copia.read_text())

    if copia["run_id"] != seleccion["run_id"]:
        raise RuntimeError(f"El modelo descargado no coincide con el seleccionado: {copia['run_id']} vs {seleccion['run_id']}")

    modelo = mlflow.sklearn.load_model(str(DESTINO))
    control = float(modelo.predict(pd.DataFrame([EJEMPLO]))[0])

    if not np.isclose(control, seleccion["prediccion_control"], rtol=1e-9, atol=1e-9):
        raise RuntimeError(f"La predicción de control no coincide: {control} vs {seleccion['prediccion_control']}")
    return modelo, seleccion


if __name__ == "__main__":
    seleccion = leer_seleccion()
    if not DESTINO.exists():
        mlflow.set_tracking_uri("http://127.0.0.1:5000")
        with tempfile.TemporaryDirectory() as tmp:
            origen = mlflow.artifacts.download_artifacts(artifact_uri=seleccion["model_uri"], dst_path=tmp)
            shutil.copytree(origen, DESTINO, dirs_exist_ok=True)
        (DESTINO / "seleccion.json").write_text(json.dumps(seleccion, indent=4))

    modelo, seleccion = carga_modelo()
    print(modelo.predict(pd.DataFrame([EJEMPLO])), seleccion["run_id"])