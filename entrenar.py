import argparse
import io 
from urllib.request import urlopen
import hashlib
import json
from pathlib import Path 
import subprocess

import numpy as np 
import pandas as pd 
from sklearn.model_selection import KFold, cross_val_score, train_test_split
import mlflow
import mlflow.sklearn

from modelo import SEED, ENTRADAS, EJEMPLO,URL_AUTOS, construir_pipeline

def entrenar(nombre,vecinos):
    with urlopen(URL_AUTOS) as respuesta:
        contenido = respuesta.read()
    digest = hashlib.sha256(contenido).hexdigest()
    datos = pd.read_csv(io.BytesIO(contenido))

    desarrollo, _ = train_test_split(datos, test_size=0.2, random_state=SEED)
    X, y = desarrollo[ENTRADAS], desarrollo.mpg

    folds = list(KFold(n_splits=3, shuffle=True, random_state=SEED).split(X))
    pipeline =  construir_pipeline(nombre, vecinos)

    maes = -cross_val_score(pipeline, X, y, cv=folds, scoring="neg_mean_absolute_error", n_jobs=1, error_score="raise")
    pipeline.fit(X, y)

    ejemplo = pd.DataFrame([EJEMPLO])
    for columna in ejemplo.columns.difference(["origin"]):
        ejemplo[columna] = ejemplo[columna].astype(float)


    return pipeline, maes, digest, ejemplo

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", type=str, default="knn", choices=["dummy", "knn"])
    parser.add_argument("--vecinos", type=int, default=5, help="Número de vecinos para KNN (solo si nombre es 'knn').")
    args = parser.parse_args()

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Sesion 16: Auto MPG")

    with mlflow.start_run() as run:
        pipeline, maes, digest, ejemplo = entrenar(args.modelo, args.vecinos)
        parametros = {"modelo": args.modelo, "vecinos": args.vecinos if args.modelo == "knn" else None}
        if args.modelo == "knn":
            parametros["vecinos"] = args.vecinos
        mlflow.log_params(parametros)
        mlflow.log_metric("mae_cv", float(maes.mean()),"std_cv", float(maes.std()))

        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        mlflow.set_tag("git_commit", commit, "datos_sha256", digest)
        mlflow.log_dict({"mae_for_fold": maes.tolist()}, "cv.json")

        info = mlflow.sklearn.log_model(
            pipeline, name = "pipeline", code_path=["modelo.py"], input_example=ejemplo,pip_requirements="[requirements.txt]"
            )

        candidato = {
            "run_id": run.info.run_id,
            "model_url": info.model_uri,
            "parametros": parametros,
            "mae_cv": float(maes.mean()),
            "datos_sha256": digest,
            "git_commit": commit,
            "prediccion_control": float(pipeline.predict(ejemplo)[0])
        }

    Path("artifacts").mkdir(exist_ok=True)
    ruta = Path("artifacts") / f"{args.modelo}_{args.vecinos}.json"
    ruta.write_text(json.dumps(candidato, indent=2))
    print("Candidato:", ruta)


    print({"modelo": args.modelo, "vecinos": args.vecinos if args.modelo == "knn" else None, "mae_cv": float(maes.mean()), "desviacion": float(maes.std())})

