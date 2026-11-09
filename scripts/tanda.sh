#!/usr/bin/env bash
# Tanda completa: entrenamiento y despues evaluacion de las semillas indicadas
# (VERIFICACION.md 21). Se lanza desacoplada de la terminal, para que siga si
# se cierra la sesion:
#
#     mkdir -p modelos && setsid nohup scripts/tanda.sh 0 1 2 > modelos/tanda_s0-2.log 2>&1 &
#
# El progreso se consulta con `python -m mroc.progreso`.
#
# Todo va dentro de main: bash lee la funcion entera antes de ejecutarla, asi
# que editar este archivo mientras corre no cambia lo que hace.
set -u

main() {
  cd "$(dirname "$0")/.." || exit 1
  [ $# -ge 1 ] || { echo "uso: $0 SEMILLA [SEMILLA ...]"; exit 1; }
  scripts/lote_reentrenamiento.sh "$@" || exit 1
  scripts/evaluar_tanda.sh "$@"
  echo "=== TANDA COMPLETA (semillas $*) $(date '+%F %T') ==="
}

main "$@"
exit $?
