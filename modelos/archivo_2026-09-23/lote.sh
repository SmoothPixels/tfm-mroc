#!/usr/bin/env bash
# Entrena los tres agentes en secuencia con presupuesto identico.
# Decision del 17 sep 2026; fuentes en REFERENCIAS_PROTOCOLO.md.
cd "$(dirname "$0")/../.."
PASOS=2000000
for ESC in sin_turbulencia generico_light mroc_severo; do
  echo "=== $(date '+%H:%M:%S') inicio ppo_$ESC ==="
  .venv/bin/python -m mroc.entrenar_ppo --escenario "$ESC" --pasos $PASOS \
    2>&1 | grep -viE "frozen site|gym.logger|^  gym|UserWarning|warnings.warn"
  echo "=== $(date '+%H:%M:%S') fin ppo_$ESC (exit ${PIPESTATUS[0]}) ==="
done
echo "=== LOTE COMPLETO $(date '+%H:%M:%S') ==="
