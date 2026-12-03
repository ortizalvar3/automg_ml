import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import app
from modelo import EJEMPLO


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_prediccion(client):
    seleccion = json.loads(Path("seleccion.json").read_text())
    respuesta = client.post("/predict", json=EJEMPLO)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["unit"] == "mpg"
    assert cuerpo["model_run_id"] == seleccion["run_id"]
    assert cuerpo["prediction_mpg"] == pytest.approx(seleccion["prediccion_control"])


@pytest.mark.parametrize("cambio", [{"weight": 0.0}, {"mpg": 30.0}])
def test_entrada_invalida(client, cambio):
    respuesta = client.post("/predict", json={**EJEMPLO, **cambio})
    assert respuesta.status_code == 422


def test_potencia_ausente(client):
    respuesta = client.post("/predict", json={**EJEMPLO, "horsepower": None})
    assert respuesta.status_code == 200
    assert respuesta.json()["prediction_mpg"] > 0
