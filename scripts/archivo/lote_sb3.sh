#!/usr/bin/env bash
# Lote con el perfil sb3 (desviacion declarada del paper; REFERENCIAS_PROTOCOLO.md 1,
# VERIFICACION.md 8). El agente sin_turbulencia ya existe como
# modelos/prueba_sb3_sin_turbulencia; aqui van los otros dos con el mismo presupuesto.
cd "$(dirname "$0")/../.."
PASOS=2000000
for ESC in generico_light mroc_severo; do
  echo "=== $(date '+%H:%M:%S') inicio ppo_sb3_$ESC ==="
  PYTHONUNBUFFERED=1 .venv/bin/python -m mroc.entrenar_ppo --escenario "$ESC" --pasos $PASOS \
    --perfil sb3 --nombre "ppo_sb3_$ESC" \
    2>&1 | grep -viE "frozen site|gym.logger|^  gym|UserWarning|warnings.warn"
  echo "=== $(date '+%H:%M:%S') fin ppo_sb3_$ESC (exit ${PIPESTATUS[0]}) ==="
done
echo "=== LOTE SB3 COMPLETO $(date '+%H:%M:%S') ==="
