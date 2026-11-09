#!/usr/bin/env bash
# Reentrenamiento por tandas segun el plan registrado (REFERENCIAS_PROTOCOLO.md
# 9; VERIFICACION.md 21). Uso:
#
#     scripts/lote_reentrenamiento.sh 0 1 2          # semillas de la tanda
#     PARALELO=8 scripts/lote_reentrenamiento.sh 3   # cuantos agentes a la vez
#
# Entrena los 6 tipos de agente (3 dominios x 2 reglas de curriculo) de cada
# semilla indicada: perfil paper (REFERENCIAS_PROTOCOLO.md 1, prueba 1.d) y 5M
# pasos (seccion 4). Nombres: ppo_<dominio>_s<semilla> (regla paper) y
# ppo_prog_<dominio>_s<semilla> (regla progresiva).
#
# Salvaguardas, sobre los archivos de config/congelados.txt (entrenamiento,
# escenarios, configuracion del entorno, evaluacion, conjunto de prueba, lock
# y los scripts de la tanda):
#   1. No arranca sin git, si el entorno no coincide con el lock
#      (scripts/comprobar_entorno.py, que tambien comprueba el parche del
#      simulador) ni si algun archivo congelado tiene cambios sin commit: cada
#      modelo guarda en protocolo.json el commit con el que se entreno. El resto
#      del repositorio (la memoria, la documentacion) se puede editar mientras
#      se entrena.
#   2. La primera tanda escribe su commit en modelos/COMMIT_ENTRENAMIENTO; las
#      siguientes no arrancan si algun archivo congelado cambio desde entonces,
#      para que todas las semillas se entrenen y se evaluen igual.
#   3. Idempotente: se salta los agentes con modelo.zip, que solo se guarda al
#      terminar, despues de comprobar que su protocolo.json es el del plan
#      (pasos, perfil, regla y configuracion del entorno); si no lo es, no
#      arranca. Un agente cortado desde fuera (apagon, reinicio, kill del lote)
#      se mueve con su log a modelos/incompletos/ y se entrena de nuevo desde
#      cero: como el entrenamiento es determinista, sale el mismo agente bit a
#      bit.
#   4. Fallos (REFERENCIAS_PROTOCOLO.md 9, plan 11): si entrenar_ppo.py termina
#      con error, se reintenta una vez desde cero. Si vuelve a fallar, se
#      escribe modelos/<nombre>/FALLO y no se reintenta mas; el analisis lo
#      cuenta con 0 % de exito. Los intentos fallidos se cuentan en
#      modelos/intentos/<nombre>, asi que un corte entre dos intentos no da uno
#      de mas. Un agente que termina pero aprende mal no es un fallo: es un
#      resultado.
#   5. Una sola tanda a la vez (modelos/.lote.lock). Si el lote recibe INT o
#      TERM, termina tambien todos sus procesos.
#
# Todo va dentro de main: bash lee la funcion entera antes de ejecutarla, asi
# que editar este archivo mientras corre no cambia lo que hace.
set -u

lanzar() {  # dominio regla semilla
  local dominio=$1 regla=$2 semilla=$3 prefijo=ppo
  [ "$regla" = progresivo ] && prefijo=ppo_prog
  local N="${prefijo}_${dominio}_s${semilla}"
  if [ -f "modelos/$N/modelo.zip" ]; then
    echo "=== $N ya existe, se omite ==="
    return
  fi
  if [ -f "modelos/$N/FALLO" ]; then
    echo "=== $N tiene un fallo declarado (modelos/$N/FALLO), se omite ==="
    return
  fi
  local fallidos rc=0 destino
  fallidos=$(cat "modelos/intentos/$N" 2>/dev/null || echo 0)
  while [ "$fallidos" -lt 2 ]; do
    if [ -d "modelos/$N" ]; then
      mkdir -p modelos/incompletos
      destino="modelos/incompletos/${N}_$(date +%Y%m%d_%H%M%S)"
      mv "modelos/$N" "$destino"
      [ -f "modelos/entrenar_$N.log" ] && mv "modelos/entrenar_$N.log" "$destino/entrenar.log"
    fi
    echo "=== $(date '+%F %T') inicio $N (intento $((fallidos + 1))) ==="
    PYTHONUNBUFFERED=1 .venv/bin/python -m mroc.entrenar_ppo --escenario "$dominio" \
      --pasos "$PASOS" --perfil paper --curriculo "$regla" --semilla "$semilla" --nombre "$N" \
      > "modelos/entrenar_$N.log" 2>&1
    rc=$?
    echo "=== $(date '+%F %T') fin $N (exit $rc) ==="
    if [ "$rc" -eq 0 ] && [ -f "modelos/$N/modelo.zip" ]; then
      rm -f "modelos/intentos/$N"
      return
    fi
    fallidos=$((fallidos + 1))
    mkdir -p modelos/intentos
    echo "$fallidos" > "modelos/intentos/$N"
    cp "modelos/entrenar_$N.log" "modelos/entrenar_${N}_intento${fallidos}.log"
  done
  mkdir -p "modelos/$N"
  {
    echo "Fallo declarado el $(date '+%F %T'): dos intentos terminaron con error (ultimo exit $rc)"
    echo "Plan 11 de REFERENCIAS_PROTOCOLO.md 9: cuenta con 0 % de exito. Final del log:"
    tail -n 20 "modelos/entrenar_${N}_intento2.log" 2>/dev/null
  } > "modelos/$N/FALLO"
  echo "=== $(date '+%F %T') $N: FALLO DECLARADO (modelos/$N/FALLO) ==="
}

del_plan() {  # nombre regla: su protocolo.json es el del plan actual
  .venv/bin/python - "$1" "$2" "$PASOS" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

nombre, regla, pasos = sys.argv[1], sys.argv[2], int(sys.argv[3])
p = json.loads(Path("modelos", nombre, "protocolo.json").read_text())
config = hashlib.sha256(Path("config/fixed_wing_config.json").read_bytes()).hexdigest()
ok = (p.get("pasos_totales") == pasos and p.get("perfil_hiperparametros") == "paper"
      and p.get("curriculo", {}).get("regla") == regla
      and p.get("configuracion_entorno", {}).get("sha256") == config)
sys.exit(0 if ok else 1)
PY
}

main() {
  cd "$(dirname "$0")/.." || exit 1
  [ $# -ge 1 ] || { echo "uso: $0 SEMILLA [SEMILLA ...]"; exit 1; }

  if ! git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    echo "No hay repositorio git: sin el no se puede ligar cada agente a su commit; se aborta."
    exit 1
  fi
  if ! .venv/bin/python scripts/comprobar_entorno.py > /dev/null 2>&1; then
    echo "El entorno no coincide con requirements.lock.txt; se aborta:"
    .venv/bin/python scripts/comprobar_entorno.py | grep -A2 FALLA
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

  mkdir -p modelos
  exec 9> modelos/.lote.lock
  if ! flock -n 9; then
    echo "Ya hay una tanda en marcha (modelos/.lote.lock); se aborta."
    exit 1
  fi
  trap 'trap - INT TERM; echo "=== $(date "+%F %T") lote interrumpido ==="; kill 0' INT TERM

  local REF=modelos/COMMIT_ENTRENAMIENTO
  if [ -f "$REF" ]; then
    # shellcheck disable=SC2086
    if ! git diff --quiet "$(cat "$REF")" HEAD -- $CONGELADOS; then
      echo "Algun archivo congelado cambio desde la primera tanda ($(cat "$REF")); se aborta."
      # shellcheck disable=SC2086
      git diff --stat "$(cat "$REF")" HEAD -- $CONGELADOS
      exit 1
    fi
  else
    git rev-parse HEAD > "$REF"
  fi
  echo "Commit: $(git rev-parse --short HEAD) (archivos congelados de $(cut -c1-7 "$REF"))"

  # Un hilo por proceso en las bibliotecas numericas: con decenas de procesos
  # a la vez, los hilos extra solo compiten entre si. entrenar_ppo.py ya fija
  # torch a 1 hilo.
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  # 5M, el default de [C-train], para que las dos reglas del curriculo lo
  # terminen de recorrer (REFERENCIAS_PROTOCOLO.md 4, decision del 24 sep 2026;
  # hasta ese dia, 2M).
  PASOS=5000000
  # 9 a la vez: medido con scripts/medir_paralelo.sh (VERIFICACION.md 21), 6
  # dan 3.107 pasos/s en total, 9 dan 3.387, 12 dan 3.519 y 16 dan 3.555. Una
  # tanda de 18 agentes son dos oleadas iguales de 9 y tarda lo mismo que con 12.
  PARALELO=${PARALELO:-9}

  local semilla regla dominio prefijo N
  # Antes de lanzar nada: los agentes ya terminados tienen que ser del plan.
  for semilla in "$@"; do
    for regla in paper progresivo; do
      for dominio in sin_turbulencia generico_light mroc_severo; do
        prefijo=ppo
        [ "$regla" = progresivo ] && prefijo=ppo_prog
        N="${prefijo}_${dominio}_s${semilla}"
        if [ -f "modelos/$N/modelo.zip" ] && ! del_plan "$N" "$regla"; then
          echo "modelos/$N tiene un modelo que no es del plan actual (pasos, perfil, regla o"
          echo "configuracion distintos); moverlo a otra carpeta antes de lanzar. Se aborta."
          exit 1
        fi
      done
    done
  done

  for semilla in "$@"; do
    for regla in paper progresivo; do
      for dominio in sin_turbulencia generico_light mroc_severo; do
        while [ "$(jobs -rp | wc -l)" -ge "$PARALELO" ]; do wait -n; done
        lanzar "$dominio" "$regla" "$semilla" &
      done
    done
  done
  wait
  echo "=== ENTRENAMIENTO DE LA TANDA COMPLETO (semillas $*) $(date '+%F %T') ==="
}

main "$@"
exit $?
