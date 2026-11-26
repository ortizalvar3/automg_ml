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

    pipeline, maes, digest, ejemplo = entrenar(args.modelo, args.vecinos)

    print({"modelo": args.modelo, "vecinos": args.vecinos if args.modelo == "knn" else None, "mae_cv": float(maes.mean()), "desviacion": float(maes.std())})

