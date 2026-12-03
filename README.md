# automg_ml
## Servicio de predicción

Entorno: source .venv/bin/activate
API: python -m uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1
Contrato: /docs. Pruebas: python -m pytest -q tests
Entradas: libras, hp o null y año abreviado; salida en mpg.
Modelo: artifacts/modelo_seleccionado; identidad en seleccion.json.
