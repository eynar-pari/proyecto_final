# Trabajo Final
- Rolando Eynar Pari Cahuna
- Luis Marcelo Garay Choqueribe
-

# MLOps churn: MLflow + Docker + Kubernetes + drift

Modelo de churn (dataset publico **Telco Customer Churn**, clasificacion tabular) con trazabilidad en MLflow,
servicio FastAPI contenerizado, despliegue con 3 replicas en Kubernetes, pruebas de data/concept drift y una UI (extra).
Decisiones y trazabilidad: [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md) · Reparto: [docs/REPARTO.md](docs/REPARTO.md).

## 0. Requisitos (instalar una sola vez)

| Herramienta | Version probada | Nota |
|---|---|---|
| Python | 3.9 (sirve 3.9 a 3.11) | `python --version` |
| Docker Desktop | 28.x | con **Kubernetes activado**: Settings > Kubernetes > *Enable Kubernetes* |
| kubectl | 1.32 | viene con Docker Desktop |
| Git Bash (Windows) o cualquier bash (Linux/macOS) | — | los comandos de abajo son bash |
| Puertos libres | — | **5000** (MLflow), **8501** (UI), **30080** (API en k8s) |

Comprobar antes de empezar:
```bash
docker version                      # cliente y servidor responden
kubectl config use-context docker-desktop
kubectl get nodes                   # un nodo en estado Ready
```

> En todos los comandos, `PY` es el Python del entorno virtual:
> Windows (Git Bash): `PY=./.venv/Scripts/python` · Linux/macOS: `PY=./.venv/bin/python`.
> En Windows agrega `PYTHONUTF8=1` delante de los comandos de Python (ya incluido abajo; en Linux/macOS es inofensivo).

## 1. Instalacion (una sola vez)

```bash
git clone https://github.com/eynar-pari/proyecto_final.git && cd proyecto_final

python -m venv .venv
PY=./.venv/Scripts/python                 # en Linux/macOS: PY=./.venv/bin/python
$PY -m pip install --upgrade pip
$PY -m pip install --only-binary=:all: -r requirements.txt
```

## 2. Arranque paso a paso (en este orden)

El orden importa: **MLflow debe estar arriba antes de crear los pods**
(los pods descargan el modelo de `models:/churn-classifier@production` desde `host.docker.internal:5000`).

**Paso 1 — Servidor MLflow** (terminal 1; dejarla abierta)
```bash
bash scripts/start_mlflow.sh
```
Esperar a ver `Serving on http://0.0.0.0:5000`. UI: http://localhost:5000

**Paso 2 — Entrenar y registrar el modelo (OPCIONAL)** (terminal 2, en la carpeta del proyecto)

> **Opcional solo si el repositorio ya trae `mlflow.db` y `mlartifacts/`** (con ellos MLflow arranca con los 6 runs,
> las 3 versiones y el alias `production` ya registrados, y este paso se salta). Si esos dos elementos no estan
> (por ejemplo, estan en `.gitignore` y no se incluyeron), **este paso es obligatorio**: sin modelo registrado
> los pods no arrancan.

```bash
PY=./.venv/Scripts/python
until curl -s localhost:5000/health >/dev/null; do sleep 2; done      # espera a MLflow
PYTHONUTF8=1 $PY -m src.train
```
Resultado: 6 runs en el experimento `churn-classification`, 3 versiones de `churn-classifier` y los alias
`production` (v1) y `challenger` (v2). Imprime al final `churn-classifier@production -> v1 (run <id>, f1=...)`.
Los datos son `data/Telco-Customer-Churn.csv` (split 80/20 estratificado, semilla 42: 5634 train / 1409 test).
Sirve para mostrar el entrenamiento en vivo en la defensa.

> Ejecutarlo sobre una base que ya tiene runs agrega runs/versiones duplicados; para repetir desde cero, detener
> MLflow y borrar `mlflow.db` y `mlartifacts/`. Los `run_id` cambian en cada entrenamiento: actualizar la tabla
> "Modelo desplegado" de `docs/ARQUITECTURA.md` y el informe.

**Paso 3 — Construir la imagen y desplegar en Kubernetes**
```bash
docker build -t churn-api:1.0 serving
kubectl apply -f k8s/
kubectl rollout status deploy/churn-api --timeout=180s
kubectl get pods                                   # 3 pods en 1/1 Running
```
(Si cambias `serving/` despues: volver a hacer `docker build` y `kubectl rollout restart deploy/churn-api`.)

**Paso 4 — Probar la API**
```bash
curl -s localhost:30080/health
curl -s -X POST http://localhost:30080/predict -H "Content-Type: application/json" -d '{"instances":[
  {"tenure":2,"monthly_charges":95,"total_charges":190,"contract":"Month-to-month","payment_method":"Electronic check","internet_service":"Fiber optic","tech_support":"No","paperless_billing":"Yes"},
  {"tenure":60,"monthly_charges":45,"total_charges":2700,"contract":"Two year","payment_method":"Credit card (automatic)","internet_service":"DSL","tech_support":"Yes","paperless_billing":"No"}]}'
```
Esperado: `"predictions":[1,0]` y `"churn_probability":[~0.78,~0.03]`, mas `pod`, `model_version` y `run_id`.
Repetir el `curl` varias veces: el campo `pod` cambia (balanceo). Documentacion interactiva: http://localhost:30080/docs

**Paso 5 — UI** (terminal 3; extra)
```bash
PYTHONUTF8=1 ./.venv/Scripts/python -m streamlit run ui/app.py
```
Abre http://localhost:8501. Botones "Ejemplo en riesgo" / "Ejemplo leal" y **Predecir**. Consume el Service de
Kubernetes (`API_URL`, por defecto `http://localhost:30080`), no un proceso local.

## 3. Demostraciones y pruebas

```bash
bash scripts/demo_k8s.sh                           # replicas, balanceo, autorreparacion y escalado -> evidencia/k8s_demos.txt
PYTHONUTF8=1 $PY -m pytest                         # 37 tests de data drift y concept drift (no necesitan MLflow)
PYTHONUTF8=1 $PY -m drift.run_drift_demo           # tablas + grafica en evidencia/ (necesita MLflow con el modelo registrado)
```
Mostrar en la defensa: http://localhost:5000 (runs ordenados por `f1`, *Compare*, *Models* > `churn-classifier`),
http://localhost:30080/docs y http://localhost:8501.

## 4. Apagar y volver a encender

```bash
kubectl scale deploy/churn-api --replicas=0        # (opcional) detener los pods
# detener MLflow y la UI con Ctrl+C en sus terminales
```
Para reanudar: paso 1 (MLflow; `mlflow.db` y `mlartifacts/` se conservan, **no** reentrenar) y luego
`kubectl scale deploy/churn-api --replicas=3` (o `kubectl rollout restart deploy/churn-api` si los pods quedaron en error).

## 5. Problemas frecuentes

| Sintoma | Causa y solucion |
|---|---|
| Pods en `CrashLoopBackOff` | MLflow apagado o sin modelo registrado. Levantar MLflow (paso 1), confirmar que existe `production` (paso 2) y `kubectl rollout restart deploy/churn-api`. `kubectl logs deploy/churn-api` muestra la causa. |
| `ImagePullBackOff` / `ErrImageNeverPull` | La imagen no existe en el Docker del cluster: repetir `docker build -t churn-api:1.0 serving`. Con minikube/kind hay que cargarla (`minikube image load churn-api:1.0` / `kind load docker-image churn-api:1.0`) y ajustar `host.docker.internal` en `k8s/deployment.yaml`. |
| `curl localhost:30080` no responde | Kubernetes de Docker Desktop apagado, o contexto distinto: `kubectl config use-context docker-desktop`. |
| `Connection refused` al entrenar | MLflow aun no arranco: esperar `curl localhost:5000/health`. |
| Puerto 5000 / 8501 / 30080 ocupado | Cerrar el proceso que lo usa (`netstat -ano \| grep :5000`) o cambiar el puerto. |
| UI: "No se pudo consumir la API" | Pods no Ready (`kubectl get pods`) o `API_URL` incorrecta. |

## Estructura
`data/` CSV publico · `src/` datos y entrenamiento · `serving/` API + Dockerfile · `k8s/` manifiestos · `drift/` detectores y simulacion ·
`tests/` pruebas · `ui/` extra (Streamlit) · `evidencia/` salidas reales · `scripts/` utilidades · `docs/` arquitectura, reparto e informe.

## Notas de entorno
- `cryptography==41.0.7` esta fijado porque versiones mas nuevas fallan al cargar su DLL con Python 3.9.0 en Windows;
  la imagen Docker usa Python 3.11 y sus propias dependencias (`serving/requirements.txt`).
- `src/data.py` fija los dtypes (`int64`/`float64`) para que la signature del modelo en MLflow coincida con el JSON que recibe la API.
- Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn (copia incluida en `data/`).
