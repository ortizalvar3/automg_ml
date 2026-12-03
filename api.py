from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
import pandas as pd

from predecir import cargar_modelo


class Vehiculo(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    cylinders: int = Field(ge=1, le=16)
    displacement: float = Field(gt=0)
    horsepower: float | None = Field(default=None, gt=0)
    weight: float = Field(gt=0, description="Peso en libras")
    acceleration: float = Field(gt=0)
    model_year: int = Field(ge=70, le=82)
    origin: Literal["usa", "europe", "japan"]


class Prediccion(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    prediction_mpg: float = Field(gt=0)
    model_run_id: str
    unit: Literal["mpg"] = "mpg"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.modelo, app.state.seleccion = cargar_modelo()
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
    resultado = float(request.app.state.modelo.predict(entrada)[0])
    return Prediccion(prediction_mpg=resultado,
                      model_run_id=request.app.state.seleccion["run_id"])
