#!/usr/bin/env bash
# Las 4 demostraciones de la seccion 5.2. Salida -> evidencia/k8s_demos.txt
cd "$(dirname "$0")/.."
URL=${URL:-http://localhost:30080}
BODY='{"instances":[{"tenure":2,"monthly_charges":95,"total_charges":190,"contract":"Month-to-month","payment_method":"Electronic check","internet_service":"Fiber optic","tech_support":"No","paperless_billing":"Yes"}]}'
hit() { curl -s -X POST "$URL/predict" -H 'Content-Type: application/json' -d "$BODY"; echo; }
{
echo "=== 1. Replicas Running simultaneamente ==="
kubectl get pods -l app=churn-api -o wide

echo; echo "=== 2. Balanceo de carga: 12 peticiones sucesivas, pod que responde ==="
for i in $(seq 1 12); do hit | sed -E 's/.*"pod":"([^"]+)".*"model_version":"([^"]+)".*/pod=\1 model_version=\2/'; done | sort | uniq -c
echo "(ejemplo de respuesta completa)"; hit

echo; echo "=== 3. Autorreparacion: eliminar un pod mientras se envia trafico ==="
VICTIM=$(kubectl get pods -l app=churn-api -o jsonpath='{.items[0].metadata.name}')
echo "Eliminando $VICTIM"
kubectl delete pod "$VICTIM" --wait=false
OK=0; FAIL=0
for i in $(seq 1 30); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/predict" -H 'Content-Type: application/json' -d "$BODY")
  if [ "$code" = 200 ]; then OK=$((OK+1)); else FAIL=$((FAIL+1)); fi; sleep 0.5
done
echo "Durante la recuperacion: respuestas 200=$OK, fallidas=$FAIL"
kubectl rollout status deploy/churn-api --timeout=120s
kubectl get pods -l app=churn-api

echo; echo "=== 4. Escalado: 3 -> 5 -> 2 replicas ==="
for n in 5 2; do
  kubectl scale deploy/churn-api --replicas=$n
  kubectl rollout status deploy/churn-api --timeout=180s
  kubectl get pods -l app=churn-api --no-headers | awk '{print $1, $3}'
  echo "-- pods distintos que respondieron a 20 peticiones:"
  for i in $(seq 1 20); do hit | sed -E 's/.*"pod":"([^"]+)".*/\1/'; done | sort | uniq -c
done
kubectl scale deploy/churn-api --replicas=3 && kubectl rollout status deploy/churn-api --timeout=180s
} 2>&1 | tee evidencia/k8s_demos.txt
