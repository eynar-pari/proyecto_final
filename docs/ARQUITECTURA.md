# Arquitectura y decisiones

```mermaid
flowchart LR
  T[src/train.py] -->|6 runs, params, metricas, modelo| M[(MLflow Tracking + Registry<br/>sqlite + artefactos)]
  M -->|alias production -> v1| R[Model Registry churn-classifier]
  subgraph K8s[Kubernetes - 3 replicas]
    P1[pod] & P2[pod] & P3[pod]
  end
  R -->|models:/churn-classifier@production al arrancar| K8s
  S[Service NodePort 30080] --> K8s
  U[Streamlit UI / curl] --> S
```

## Modelo desplegado (trazabilidad)
| Dato | Valor |
|---|---|
| Modelo registrado | `churn-classifier` |
| Versiones | v1 random forest 200 arboles, prof. 8 (F1 0.5812), v2 gradient boosting 200 est. (F1 0.5790), v3 logreg C=0.1 (F1 0.5752) |
| Alias `production` | **v1** (`challenger` = v2) |
| Run de origen de v1 | `c4fff487bfc24c08bc9c94fe84e2426c` (experimento `churn-classification`) |

v1 no es la ultima version (v3), a proposito: demuestra que el servicio consume el alias y no `latest`.
Cada respuesta de `/predict` incluye `pod`, `model_version` y `run_id`.
**Si se reentrena desde cero estos ids cambian; actualizar esta tabla.**

## Decisiones
- **Dataset publico: Telco Customer Churn** (IBM, Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn). 7043 clientes, 8 variables usadas (3 numericas, 5 categoricas), 26.5 % de churn. CSV versionado en `data/` para reproducibilidad. 11 filas con `TotalCharges` en blanco (tenure 0) se imputan con 0. Split 80/20 estratificado, semilla 42 (5634 train / 1409 test).
- **Derivas simuladas**: la regla real de abandono es desconocida, asi que el data drift se inyecta alterando entradas (`inject_data_drift`) y el concept drift invirtiendo la etiqueta de una fraccion creciente de clientes con contrato mensual (`sample_batch(concept=c)`).
- **Seleccion**: F1 sobre test. Los 3 mejores modelos (0.581 / 0.579 / 0.575) estan empatados dentro del ruido (1409 registros); se elige v1 por ser la mejor medida. El F1 es modesto (~0.58) porque la clase positiva es 26 % y el umbral es 0.5; el ejercicio evalua la ingenieria, no la exactitud.
- **Pipeline completo en el modelo**: preprocesado + estimador en un artefacto; la API recibe datos crudos.
- **MLflow con `--artifacts-destination`**: los pods descargan el modelo por HTTP, sin montar rutas del host.
- **NodePort 30080** en lugar de LoadBalancer: en Docker Desktop el LoadBalancer quedo en `<pending>`.
- **`preStop: sleep 8`**: sin el, al reducir replicas 3 de 20 peticiones fallaron (pods en Terminating aun recibian trafico). Con el, 20/20.

## Drift
**Data drift** — KS (numericas) con p < 0.01/3 (Bonferroni) y PSI > 0.2 (categoricas); chi-cuadrado solo informativo. Verificado: 30 lotes de 500 clientes del mismo origen sin falsas alarmas; el lote con deriva marca exactamente las 5 variables alteradas (`tenure`, `monthly_charges`, `total_charges`, `contract`, `internet_service`).

**Concept drift** — baseline F1 = 0.581. Criterio de reentrenamiento: caida > 0.10 durante 3 lotes consecutivos. Calibrado con 40 lotes estables de 400 clientes: std = 0.035, peor lote ~0.08 bajo el baseline (0.10 = ~2.9 sigma; los 3 lotes seguidos hacen la falsa alarma muy improbable). En la simulacion la alarma salta en el lote 11 (deriva desde el lote 8); grafica en `evidencia/concept_drift.png`. Los tests confirman ademas que con concepto cambiado el data drift sigue en verde: las entradas no delatan este fallo.

**Retraso de etiquetas (propuesta, no implementada)**: mientras llega la etiqueta real —en churn, semanas o meses— no se puede medir F1. Opciones: (1) vigilar proxies sin etiqueta: data drift y distribucion de las predicciones/probabilidades; (2) evaluar sobre la cohorte antigua cuyas etiquetas ya maduraron, aceptando que el diagnostico llega con retraso; (3) pedir etiquetas por muestreo a una fraccion de casos; (4) mantener al modelo challenger (v2) en sombra para comparar cuando lleguen. La alarma por F1 es entonces un indicador rezagado, y el data drift un aviso temprano pero no concluyente.

## Limitaciones conocidas
- Las derivas se simulan sobre un dataset estatico; la metrica de concept drift usa etiquetas disponibles al instante.
- MLflow corre en el host sin autenticacion; adecuado para el ejercicio, no para produccion.
- El clúster es de un solo nodo, asi que "alta disponibilidad" se demuestra a nivel de pod, no de nodo.

## Cumplimiento de la consigna
| Requisito | Estado | Donde |
|---|---|---|
| Dataset >= 1000 filas y >= 4 variables | Cumple (publico, 7043 x 8 usadas) | `src/data.py`, `data/` |
| Entrenamiento reproducible, >= 5 runs | Cumple (6 runs, semilla 42, split 80/20) | `src/train.py` |
| MLflow: tracking + Registry, > 1 version, alias explicito | Cumple (v1-v3, `production`=v1, `challenger`=v2) | `mlflow.db` |
| Trazabilidad version/run en este documento | Cumple | tabla "Modelo desplegado" |
| Dockerfile propio, dependencias fijadas (incl. MLflow) | Cumple | `serving/` |
| >= 3 replicas, balanceo, autorreparacion, escalado con evidencia | Cumple | `evidencia/k8s_demos.txt` |
| Data drift (prueba por tipo, umbral justificado, rojo/verde) | Cumple | `drift/`, `tests/` |
| Concept drift (grafica, criterio de reentrenamiento, retraso de etiquetas) | Cumple | `evidencia/concept_drift.png` |
| Extra: UI contra el Service de k8s | Cumple | `ui/app.py` |
| Tabla de reparto por integrante | **PENDIENTE** (nombres reales) | `docs/REPARTO.md` |
| Repositorio Git con historial de commits | **PENDIENTE** (la carpeta no es un repo) | — |
| Capturas de la UI de MLflow (runs, comparacion, Registry) | **PENDIENTE** | `evidencia/` |

## Guion para mostrar la UI de MLflow en la defensa
1. `bash scripts/start_mlflow.sh` y abrir http://localhost:5000 (el servidor debe estar arriba tambien para que los pods arranquen).
2. Experimento `churn-classification`: cada run es una combinacion modelo + hiperparametros; ordenar por `f1` descendente.
3. Seleccionar los 6 runs y pulsar *Compare*: justifica v1 (mejor F1) frente a v2 (empate tecnico, mas regularizada).
4. *Models* > `churn-classifier`: v1 con alias `production` es la version que sirven los pods (`/info` devuelve su `run_id`).

> `mlflow.db` y `mlartifacts/` estan en `.gitignore`: incluirlos en el .zip de entrega (o reentrenar) para que la UI muestre los runs.
