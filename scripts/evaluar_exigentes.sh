#!/usr/bin/env bash
# Evaluacion descriptiva con referencias exigentes, anadida el 6 dic 2026
# (VERIFICACION.md 50; casos de mroc/casos_exigentes.py), en los
# escenarios sin_turbulencia y mroc_severo.
# Solo evaluacion; mismo protocolo y semillas que mroc.evaluar. Salida en
# datos/exigentes/.
set -u
cd "$(dirname "$0")/.." || exit 1
ESC="sin_turbulencia mroc_severo"
OUT=datos/exigentes
mkdir -p "$OUT/logs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "commit $(git rev-parse HEAD)" > "$OUT/logs/commit.txt"
{ echo pid; ls -d modelos/ppo_*_s*/ | xargs -n1 basename; } | \
  xargs -P "${PARALELO:-24}" -I{} sh -c '
    N={}; [ -f "'"$OUT"'/eval_${N}_resumen.csv" ] && exit 0
    if [ "$N" = pid ]; then A="--controlador pid"; else A="--controlador ppo --modelo modelos/$N"; fi
    .venv/bin/python -m mroc.evaluar $A --escenarios '"$ESC"' \
      --test-set datos/test_set_exigente.npy --salida '"$OUT"' > "'"$OUT"'/logs/$N.log" 2>&1
    echo "$(date +%T) $N exit $?"'
