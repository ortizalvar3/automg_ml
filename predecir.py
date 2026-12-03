import json
import shutil
from pathlib import Path

import mlflow.artifacts
import mlflow.sklearn
import numpy as np
import pandas as pd

from modelo import EJEMPLO


def cargar_modelo():
    destino = Path("artifacts/modelo_seleccionado")
    seleccion = json.loads(Path("seleccion.json").read_text())
    copia = json.loads((destino / "seleccion.json").read_text())
    if copia["run_id"] != seleccion["run_id"]:
        raise RuntimeError("La exportación corresponde a otra selección")
    modelo = mlflow.sklearn.load_model(str(destino))
    control = float(modelo.predict(pd.DataFrame([EJEMPLO]))[0])
    if not np.isclose(control, seleccion["prediccion_control"], rtol=1e-9, atol=1e-9):
        raise RuntimeError("La predicción de control no coincide")
    return modelo, seleccion


if __name__ == "__main__":
    seleccion = json.loads(Path("seleccion.json").read_text())
    destino = Path("artifacts/modelo_seleccionado")
    if not destino.exists():
        mlflow.set_tracking_uri("http://127.0.0.1:5000")
        origen = mlflow.artifacts.download_artifacts(
            artifact_uri=seleccion["model_uri"], dst_path="artifacts"
        )
        shutil.copytree(origen, destino)
    if not (destino / "seleccion.json").exists():
        (destino / "seleccion.json").write_text(json.dumps(seleccion))
    modelo, seleccion = cargar_modelo()
    print(modelo.predict(pd.DataFrame([EJEMPLO])), seleccion["run_id"])
