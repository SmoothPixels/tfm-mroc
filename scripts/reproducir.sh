#!/usr/bin/env bash
# Reproduce el TFM de principio a fin desde un clon recien hecho. Cada paso,
# y como hacerlo a mano, en REPRODUCIR.md.
#
#     scripts/reproducir.sh              # entorno, datos y verificacion
#     scripts/reproducir.sh --entrenar   # ademas los 60 agentes, su evaluacion y el analisis
#
# Con --entrenar son unas 24 h de entrenamiento mas la evaluacion; conviene
# desacoplarlo de la terminal:
#
#     mkdir -p modelos && setsid nohup scripts/reproducir.sh --entrenar > modelos/reproducir.log 2>&1 &
#
#   1. Entorno: setup.sh (venv con Python 3.14 y requirements.lock.txt, que
#      termina con scripts/comprobar_entorno.py).
#   2. datos/MROC.csv: se descarga de IEM si no esta y se compara con
#      datos/MROC.csv.sha256.
#   3. Analisis de los METAR, densidad del aire y escenarios. Sus salidas
#      estan versionadas: git diff comprueba que salen identicas.
#   4. python -m tests.verificar --csv datos/MROC.csv.
#   5. Con --entrenar: las cuatro tandas de scripts/tanda.sh (semillas 0-2,
#      3-5, 6-8 y 9; entrenamiento y evaluacion) y mroc.analisis_resultados
#      con las 10 semillas (plan registrado, REFERENCIAS_PROTOCOLO.md 9).
#
# Todo va dentro de main: bash lee la funcion entera antes de ejecutarla, asi
# que editar este archivo mientras corre no cambia lo que hace.
set -euo pipefail

main() {
  cd "$(dirname "$0")/.."

  ENTRENAR=0
  case "${1:-}" in
    "") ;;
    --entrenar) ENTRENAR=1 ;;
    *) echo "uso: $0 [--entrenar]"; exit 1 ;;
  esac
  PY=.venv/bin/python

  echo "=== 1. Entorno $(date '+%F %T') ==="
  ./setup.sh

  echo "=== 2. METAR del MROC (IEM) $(date '+%F %T') ==="
  [ -f datos/MROC.csv ] || "$PY" -m mroc.metar_mroc --salida datos/
  (cd datos && sha256sum -c MROC.csv.sha256)

  echo "=== 3. Analisis de los METAR, densidad y escenarios $(date '+%F %T') ==="
  "$PY" -m mroc.analisis_mroc --csv datos/MROC.csv --salida datos/
  "$PY" -m mroc.densidad_mroc --csv datos/MROC.csv --salida datos/
  "$PY" -m mroc.escenarios --salida scenarios/ --celda-control
  if ! git diff --exit-code --stat -- datos scenarios; then
    echo "ERROR: los archivos regenerados no coinciden con los versionados (diferencias arriba)."
    exit 1
  fi
  echo ">> Salidas identicas a las versionadas"

  echo "=== 4. Verificacion $(date '+%F %T') ==="
  "$PY" -m tests.verificar --csv datos/MROC.csv

  if [ "$ENTRENAR" = 1 ]; then
    for semillas in "0 1 2" "3 4 5" "6 7 8" "9"; do
      echo "=== 5. Tanda de las semillas $semillas $(date '+%F %T') ==="
      # shellcheck disable=SC2086  # una palabra por semilla
      scripts/tanda.sh $semillas
    done
    echo "=== 6. Analisis estadistico $(date '+%F %T') ==="
    "$PY" -m mroc.analisis_resultados --datos datos/ --salida datos/
  fi

  echo "=== FIN $(date '+%F %T') ==="
}

main "$@"
exit $?
