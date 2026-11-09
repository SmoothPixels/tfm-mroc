#!/usr/bin/env bash
# Evalua cada replica (semillas 1 y 2 de los tres agentes) sobre los 7
# escenarios x 100 casos del test set del paper en cuanto su entrenamiento
# termina, en paralelo al entrenamiento de la siguiente. Idempotente: omite
# las que ya tienen CSV. Protocolo: mroc/evaluar.py (Bohn et al. IV.D).
cd "$(dirname "$0")/../.."
ESC="sin_turbulencia generico_light generico_moderate mroc_tipico mroc_severo mroc_extremo control_densidad"
MARCAS=modelos/.eval_en_curso; mkdir -p "$MARCAS"
hechos=0
while [ "$hechos" -lt 6 ]; do
  hechos=0
  for SEED in 1 2; do for E in sin_turbulencia generico_light mroc_severo; do
    N="ppo_sb3_${E}_s${SEED}"
    if [ -f "datos/eval_${N}_resumen.csv" ]; then hechos=$((hechos+1))
    elif [ -f "modelos/$N/modelo.zip" ] && [ -f "modelos/$N/vecnormalize.pkl" ] && [ ! -f "$MARCAS/$N" ]; then
      touch "$MARCAS/$N"; echo "$(date '+%H:%M') evaluando $N"
      ( .venv/bin/python -m mroc.evaluar --controlador ppo --modelo "modelos/$N" --escenarios $ESC --salida datos/ \
          > "modelos/$N/evaluacion.log" 2>&1; echo "$(date '+%H:%M') fin evaluacion $N (exit $?)"; rm -f "$MARCAS/$N" ) &
    fi
  done; done
  [ "$hechos" -lt 6 ] && sleep 60
done
wait
echo "=== EVAL_SEMILLAS FIN $(date '+%H:%M') ==="
