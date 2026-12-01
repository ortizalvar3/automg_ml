import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import app, EJEMPLO

@pytest.fixture(SCOPE="module")
def client():
    with TestClient(app) as c:
        yield 

def test_predict(client):
    seleccion = json.loads(Path("seleccion.json").read_text())
    respuesta = client.post("/predict", json=EJEMPLO)

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["unit"] == "mpg"
    assert cuerpo["model_run_id"] == seleccion["run_id"]
    assert cuerpo["prediccion_mpg"] == pytest.approx(seleccion["prediccion_control"]
                                                     )

@pytest.mark.parametrize("cambio",[{"weight": 0}, {"mpg":30}])
def test_entrada_invalida(client, cambio):
    respuesta = client.post("/predict", json={**EJEMPLO, **cambio})
    
    assert respuesta.status_code == 422
