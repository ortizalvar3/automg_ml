from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fastapi.testclient import TestClient

from api import app
from auditar import contexto, guardar
from modelo import ENTRADAS, EJEMPLO

ORIGENES = {"usa": 0, "europe": 1, "japan": 2}


def consultar_api(vehiculos):
    respuestas = []
    with TestClient(app) as cliente:
        for vehiculo in vehiculos:
            respuesta = cliente.post("/predict", json=vehiculo)
            respuesta.raise_for_status()
            respuestas.append(respuesta.json())
    return respuestas


def codificar(tabla):
    # SHAP requiere una matriz numérica; no se cambia el modelo.
    copia = tabla[ENTRADAS].copy()
    copia["origin"] = copia.origin.map(ORIGENES)
    return copia.to_numpy(dtype=float)


def predecir_shap(modelo, matriz):
    # Restauramos los nombres y categorías antes de usar el pipeline.
    tabla = pd.DataFrame(matriz, columns=ENTRADAS)
    tabla["origin"] = tabla.origin.map({v: k for k, v in ORIGENES.items()})
    if tabla.origin.isna().any():
        raise ValueError("Código de origen desconocido")
    return modelo.predict(tabla)


def calcular_shap(modelo, desarrollo, vehiculos, respuestas):
    fondo = desarrollo.sample(24, random_state=42)
    matriz = codificar(pd.DataFrame(vehiculos))
    pred = np.array([r["prediction_mpg"] for r in respuestas])
    # partial fija el modelo: SHAP solo tendrá que pasar la matriz.
    predictor = partial(predecir_shap, modelo)
    np.testing.assert_allclose(predictor(matriz), pred)
    explicador = shap.PermutationExplainer(
        predictor, codificar(fondo), feature_names=ENTRADAS, seed=42
    )
    valores = explicador(matriz, max_evals=75)
    # Una suma por coche: base + siete contribuciones = respuesta API.
    np.testing.assert_allclose(
        valores.base_values + valores.values.sum(axis=1), pred
    )
    return valores


def graficar(valores, vehiculos):
    for i, nombre in enumerate(["control", "peso3000"]):
        # En el gráfico mostramos origin como texto, no su código.
        local = shap.Explanation(
            values=valores.values[i], base_values=valores.base_values[i],
            data=pd.DataFrame(vehiculos)[ENTRADAS].iloc[i].to_numpy(dtype=object),
            feature_names=ENTRADAS,
        )
        shap.plots.waterfall(local, max_display=7, show=False)
        plt.savefig(f"reports/s17_shap_{nombre}.png", bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    modelo, seleccion, desarrollo, _ = contexto()
    vehiculos = [dict(EJEMPLO), {**EJEMPLO, "weight": 3000.0}]
    respuestas = consultar_api(vehiculos)
    assert all(r["model_run_id"] == seleccion["run_id"] for r in respuestas)
    valores = calcular_shap(modelo, desarrollo, vehiculos, respuestas)
    guardar("shap", seleccion, {
        "entradas": vehiculos, "respuestas": respuestas,
        "base_mpg": valores.base_values.tolist(),
        "variables": ENTRADAS, "shap_mpg": valores.values.tolist(),
    })
    graficar(valores, vehiculos)
    print(respuestas)
