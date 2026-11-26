import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Fijamos el azar de las particiones para repetir la comparación.
SEED = 42
ENTRADAS = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin"]
NUMERICAS = ["cylinders", "displacement", "horsepower", "weight_kg", "acceleration", "model_year"]

EJEMPLO = {"cylinders": 4, "displacement": 140.0, "horsepower": 90.0,
           "weight": 2500.0, "acceleration": 16.0, "model_year": 78, "origin": "usa"}

# La revisión de la URL fija la misma copia de los datos.
URL_AUTOS = "https://raw.githubusercontent.com/mwaskom/seaborn-data/71e2436a092d714350de0fc409ca8a8714e7e78f/mpg.csv"

def preparar_autos(tabla):
    tabla = tabla[ENTRADAS].copy()
    tabla.horsepower = pd.to_numeric(tabla.horsepower, errors="coerce")
    tabla.horsepower[tabla.horsepower <= 0] = np.nan
    tabla.origin = tabla.origin.str.strip().str.lower()
    tabla["weight_kg"] = tabla.weight * 0.45359237
    return tabla

def construir_pipeline(modelo="knn", vecinos=5):
    numericas = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
    ])
    categoricas = Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent")),
        # Una categoría nueva no debe impedir la predicción; se codifica con ceros.
        ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columnas = ColumnTransformer([
        ("numericas", numericas, NUMERICAS),
        ("categoricas", categoricas, ["origin"]),
    ], remainder="drop")

    if modelo == "dummy":
        estimador = DummyRegressor(strategy="median")
    else:
        estimador = KNeighborsRegressor(n_neighbors=vecinos)
    return Pipeline([
        ("preparar", FunctionTransformer(preparar_autos, validate=False)),
        ("columnas", columnas),
        ("modelo", estimador),
    ])