from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from modelo import ENTRADAS
from predecir import carga_modelo


class Vehiculo(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    cylinders: int = Field(..., ge=1, le=16)
    displacement: float = Field(..., gt=0)
    horsepower: float | None = Field(default=None, gt=0)
    weight: float = Field(..., gt=0, description="Peso en libras")
    acceleration: float = Field(..., gt=0, le=40)
    model_year: int = Field(..., ge=70, le=82)
    origin: Literal["usa", "europe", "japan"]


class Prediccion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    prediccion_mpg: float = Field(..., gt=0, description="Millas por galón predichas")
    model_run_id: str
    unit: Literal["mpg"] = "mpg"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.modelo, app.state.seleccion = carga_modelo()
    yield


app = FastAPI(title="Auto MPG", lifespan=lifespan)


@app.get("/")
def inicio():
    return {"servicio": "Auto MPG", "documentacion": "/docs"}


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_run_id": request.app.state.seleccion["run_id"]}


@app.post("/predict", response_model=Prediccion)
def predict(vehiculo: Vehiculo, request: Request):
    entrada = pd.DataFrame([vehiculo.model_dump()])
    entrada["horsepower"] = entrada["horsepower"].astype(float)  # None -> NaN
    entrada = entrada[ENTRADAS]
    resultado = request.app.state.modelo.predict(entrada)[0]
    return Prediccion(
        prediccion_mpg=float(resultado),
        model_run_id=request.app.state.seleccion["run_id"],
    )