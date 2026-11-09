#!/usr/bin/env bash
# Evalua cada agente del estudio del curriculo en cuanto termina su
# entrenamiento (7 escenarios x 100 casos, protocolo IV.D). Idempotente.
cd "$(dirname "$0")/../.."
ESC="sin_turbulencia generico_light generico_moderate mroc_tipico mroc_severo mroc_extremo control_densidad"
MARCAS=modelos/.eval_en_curso; mkdir -p "$MARCAS"
hechos=0
while [ "$hechos" -lt 9 ]; do
  hechos=0
  for S in 0 1 2; do for E in sin_turbulencia generico_light mroc_severo; do
    N="ppo_sb3_prog_${E}_s${S}"
    if [ -f "datos/eval_${N}_resumen.csv" ]; then hechos=$((hechos+1))
    elif [ -f "modelos/$N/modelo.zip" ] && [ -f "modelos/$N/vecnormalize.pkl" ] && [ ! -f "$MARCAS/$N" ]; then
      touch "$MARCAS/$N"; echo "$(date '+%H:%M') evaluando $N"
      ( .venv/bin/python -m mroc.evaluar --controlador ppo --modelo "modelos/$N" --escenarios $ESC --salida datos/ \
          > "modelos/$N/evaluacion.log" 2>&1; echo "$(date '+%H:%M') fin evaluacion $N (exit $?)"; rm -f "$MARCAS/$N" ) &
    fi
  done; done
  [ "$hechos" -lt 9 ] && sleep 60
done
wait
echo "=== EVAL_CURRICULO FIN $(date '+%H:%M') ==="
