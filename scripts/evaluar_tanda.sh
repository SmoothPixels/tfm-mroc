#!/usr/bin/env bash
# Evaluacion de una tanda (VERIFICACION.md 21). Uso:
#
#     scripts/evaluar_tanda.sh 0 1 2
#     PARALELO=16 scripts/evaluar_tanda.sh 3
#
# Evalua el PID (una sola vez) y los agentes de las semillas indicadas en los 8
# escenarios, sobre los 100 casos de [C-test], con mroc/evaluar.py. Un proceso
# por agente y un hilo por proceso. Idempotente: se salta los controladores que
# ya tienen datos/eval_<nombre>_resumen.csv.
#
# Todo va dentro de main: bash lee la funcion entera antes de ejecutarla, asi
# que editar este archivo mientras corre no cambia lo que hace.
set -u

evaluar() {  # nombre (PID o carpeta de modelos/)
  local N=$1
  if [ -f "datos/eval_${N}_resumen.csv" ]; then
    echo "=== $N ya evaluado, se omite ==="
    return
  fi
  echo "=== $(date '+%F %T') evaluando $N ==="
  local log="modelos/$N/evaluacion.log" rc
  [ "$N" = pid ] && log="modelos/evaluar_pid.log"
  # La primera linea del log es el commit con que se evalua.
  if [ "$N" = pid ]; then
    { echo "commit $(git rev-parse HEAD)"
      .venv/bin/python -m mroc.evaluar --controlador pid --escenarios $ESCENARIOS \
        --salida datos/; } > "$log" 2>&1
  else
    { echo "commit $(git rev-parse HEAD)"
      .venv/bin/python -m mroc.evaluar --controlador ppo --modelo "modelos/$N" \
        --escenarios $ESCENARIOS --salida datos/; } > "$log" 2>&1
  fi
  rc=$?  # el de mroc.evaluar; hasta el 25 sep 2026 se imprimia el de date
  echo "=== $(date '+%F %T') fin $N (exit $rc) ==="
}

main() {
  cd "$(dirname "$0")/.." || exit 1
  [ $# -ge 1 ] || { echo "uso: $0 SEMILLA [SEMILLA ...]"; exit 1; }

  # Las mismas salvaguardas que el lote, porque la evaluacion empieza horas
  # despues que el entrenamiento (25 sep 2026, VERIFICACION.md
  # 37): git, archivos congelados sin cambios sin commit y, si ya empezo la
  # tanda 1, iguales a los de su commit; y un solo lote a la vez.
  if ! git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    echo "No hay repositorio git: no se puede ligar la evaluacion a su commit; se aborta."
    exit 1
  fi
  local CONGELADOS
  CONGELADOS=$(grep -vE '^[[:space:]]*(#|$)' config/congelados.txt)
  # shellcheck disable=SC2086  # una ruta por palabra
  if [ -n "$(git status --porcelain --untracked-files=no -- $CONGELADOS)" ]; then
    echo "Hay cambios sin commit en archivos congelados (config/congelados.txt); se aborta."
    # shellcheck disable=SC2086
    git status --short --untracked-files=no -- $CONGELADOS
    exit 1
  fi
  # shellcheck disable=SC2086
  if [ -f modelos/COMMIT_ENTRENAMIENTO ] \
     && ! git diff --quiet "$(cat modelos/COMMIT_ENTRENAMIENTO)" HEAD -- $CONGELADOS; then
    echo "Algun archivo congelado cambio desde la primera tanda ($(cat modelos/COMMIT_ENTRENAMIENTO)); se aborta."
    exit 1
  fi
  mkdir -p modelos
  exec 9> modelos/.lote.lock
  if ! flock -n 9; then
    echo "Ya hay un lote en marcha (modelos/.lote.lock); se aborta."
    exit 1
  fi
  echo "Evaluacion con el commit $(git rev-parse --short HEAD)"

  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  # 24 procesos a la vez, cada uno de un hilo: operativo (los 24 nucleos del
  # i9-13900); el resultado de cada evaluacion no depende de este numero.
  PARALELO=${PARALELO:-24}
  ESCENARIOS="sin_turbulencia generico_light generico_moderate generico_severe mroc_tipico mroc_severo mroc_extremo control_densidad"

  evaluar pid &
  for semilla in "$@"; do
    for prefijo in ppo ppo_prog; do
      for dominio in sin_turbulencia generico_light mroc_severo; do
        N="${prefijo}_${dominio}_s${semilla}"
        if [ -f "modelos/$N/FALLO" ]; then
          echo "=== $N tiene un fallo declarado: no se evalua; el analisis lo cuenta con 0 % ==="
          continue
        fi
        if [ ! -f "modelos/$N/modelo.zip" ]; then
          echo "=== $N no esta entrenado, se omite ==="
          continue
        fi
        while [ "$(jobs -rp | wc -l)" -ge "$PARALELO" ]; do wait -n; done
        evaluar "$N" &
      done
    done
  done
  wait
  echo "=== EVALUACION DE LA TANDA COMPLETA (semillas $*) $(date '+%F %T') ==="
}

main "$@"
exit $?
