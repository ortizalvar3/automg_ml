import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from modelo import ENTRADAS, SEED, URL_AUTOS
from predecir import cargar_modelo


def contexto():
    # seleccion identifica el run y el CSV; modelo es el pipeline ajustado.
    modelo, seleccion = cargar_modelo()
    ruta = Path("artifacts/datos_s17.csv")
    # La primera lectura usa la URL; las siguientes reutilizan sus bytes.
    if ruta.exists():
        contenido = ruta.read_bytes()
    else:
        with urlopen(URL_AUTOS, timeout=30) as respuesta:
            contenido = respuesta.read()
    # Verificamos también la caché: no aceptamos un CSV diferente.
    if hashlib.sha256(contenido).hexdigest() != seleccion["datos_sha256"]:
        raise RuntimeError("Los datos no coinciden con la selección")
    if not ruta.exists():
        ruta.write_bytes(contenido)
    datos = pd.read_csv(io.BytesIO(contenido))
    # Misma semilla y reparto originales: el test sigue fuera del ajuste.
    desarrollo, test = train_test_split(
        datos, test_size=0.20, random_state=seleccion["parametros"].get("seed", SEED)
    )
    return modelo, seleccion, desarrollo, test


def guardar(nombre, seleccion, resultado):
    # Cada informe identifica el modelo y los datos que lo produjeron.
    informe = {"run_id": seleccion["run_id"],
               "datos_sha256": seleccion["datos_sha256"], **resultado}
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/s17_{nombre}.json").write_text(
        json.dumps(informe, indent=2, allow_nan=False), encoding="utf-8"
    )


def evaluar(modelo, seleccion, test):
    # ENTRADAS excluye mpg; pred y test.mpg conservan el orden de las filas.
    pred = modelo.predict(test[ENTRADAS])  # Solo inferencia, sin fit.
    filas = test.assign(error_abs=abs(pred - test.mpg))
    # n indica cuántos coches sustentan el MAE de cada origen.
    grupos = filas.groupby("origin").agg(
        n=("mpg", "size"), mae_mpg=("error_abs", "mean")
    )
    metricas = {
        "mae_mpg": float(mean_absolute_error(test.mpg, pred)),
        "rmse_mpg": float(root_mean_squared_error(test.mpg, pred)),
        "r2": float(r2_score(test.mpg, pred)),
    }
    guardar("evaluacion", seleccion, {
        "n_test": len(test), **metricas,
        "grupos": grupos.to_dict(),
    })
    print(pd.Series(metricas).round(3))
    print(grupos.round(3))


def importancia_global(modelo, seleccion, test):
    # -MAE: la importancia positiva equivale al aumento del error.
    importancias = permutation_importance(
        modelo, test[ENTRADAS], test.mpg,
        scoring="neg_mean_absolute_error", n_repeats=8,
        random_state=42, n_jobs=1,
    )
    # Un resultado por entrada; std resume la variación de ocho barajados.
    tabla = pd.DataFrame({"media": importancias.importances_mean,
                          "std": importancias.importances_std}, index=ENTRADAS)
    tabla = tabla.sort_values("media")
    guardar("permutacion", seleccion, tabla.to_dict())
    print(tabla.round(3))  # Orden ascendente; en el gráfico, mayor arriba.
    # La tabla ordenada mantiene alineadas medias y desviaciones.
    tabla.plot.barh(y="media", xerr="std", legend=False, figsize=(7, 4))
    plt.xlabel("Aumento del MAE (mpg)")
    plt.tight_layout()
    plt.savefig("reports/s17_permutacion_global.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    modelo, seleccion, desarrollo, test = contexto()
    evaluar(modelo, seleccion, test)
    importancia_global(modelo, seleccion, test)
