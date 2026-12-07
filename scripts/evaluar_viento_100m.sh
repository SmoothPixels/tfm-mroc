#!/usr/bin/env bash
# Analisis de sensibilidad anadido el 6 dic 2026 (VERIFICACION.md 49):
# el PID y los 60 agentes ya entrenados, evaluados en los
# tres escenarios del MROC con el viento medio a 100 m (scenarios_100m/).
# Solo evaluacion; mismo protocolo y semillas que mroc.evaluar. Salida en
# datos/viento_100m/.
set -u
cd "$(dirname "$0")/.." || exit 1
ESC="mroc_tipico_100m mroc_severo_100m mroc_extremo_100m"
OUT=datos/viento_100m
mkdir -p "$OUT/logs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "commit $(git rev-parse HEAD)" > "$OUT/logs/commit.txt"
{ echo pid; ls -d modelos/ppo_*_s*/ | xargs -n1 basename; } | \
  xargs -P "${PARALELO:-24}" -I{} sh -c '
    N={}; [ -f "'"$OUT"'/eval_${N}_resumen.csv" ] && exit 0
    if [ "$N" = pid ]; then A="--controlador pid"; else A="--controlador ppo --modelo modelos/$N"; fi
    .venv/bin/python -m mroc.evaluar $A --escenarios '"$ESC"' \
      --directorio-escenarios scenarios_100m --salida '"$OUT"' > "'"$OUT"'/logs/$N.log" 2>&1
    echo "$(date +%T) $N exit $?"'
