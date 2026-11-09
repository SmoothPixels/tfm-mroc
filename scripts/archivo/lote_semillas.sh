#!/usr/bin/env bash
# Replicas: semillas 1 y 2 de los tres agentes con el perfil sb3 y el mismo
# presupuesto (2M). La semilla 0 ya existe (modelos/ppo_sb3_<escenario>).
# Motivo: la ablacion mostro varianza real entre semillas (VERIFICACION.md 8);
# con una realizacion por agente la matriz no permite conclusiones
# (REFERENCIAS_PROTOCOLO.md 4, "Limitacion declarada").
cd "$(dirname "$0")/../.."
PASOS=2000000
for SEMILLA in 1 2; do
  for ESC in sin_turbulencia generico_light mroc_severo; do
    N="ppo_sb3_${ESC}_s${SEMILLA}"
    if [ -f "modelos/$N/modelo.zip" ]; then echo "=== $N ya existe, se omite ==="; continue; fi
    echo "=== $(date '+%H:%M:%S') inicio $N ==="
    PYTHONUNBUFFERED=1 .venv/bin/python -m mroc.entrenar_ppo --escenario "$ESC" --pasos $PASOS \
      --perfil sb3 --semilla $SEMILLA --nombre "$N" \
      2>&1 | grep -viE "frozen site|gym.logger|^  gym|UserWarning|warnings.warn"
    echo "=== $(date '+%H:%M:%S') fin $N (exit ${PIPESTATUS[0]}) ==="
  done
done
echo "=== LOTE SEMILLAS COMPLETO $(date '+%H:%M:%S') ==="
