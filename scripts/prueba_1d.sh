#!/usr/bin/env bash
# Prueba de los hiperparametros del paper con la observacion corregida
# (VERIFICACION.md 34). Diseno y criterio registrados en REFERENCIAS_PROTOCOLO.md
# 1 antes de lanzarla. Se lanza desacoplada de la terminal:
#
#     mkdir -p modelos/prueba_1d && setsid nohup scripts/prueba_1d.sh > modelos/prueba_1d/prueba.log 2>&1 &
#
# Cuatro agentes a la vez: perfil paper y perfil sb3, sin_turbulencia, regla
# del curriculo del paper, 5M pasos, semillas 0 y 1. Nombres
# ppo_<perfil>_sin_turbulencia_s<semilla>, en modelos/prueba_1d/ y no en
# modelos/: los dos sb3 se llamarian igual que dos agentes de la tanda 1, que
# los daria por hechos, y la prueba no entra en el analisis. Al terminar,
# scripts/decidir_prueba_1d.py aplica el criterio registrado y lo escribe en
# modelos/prueba_1d/DECISION.txt. Avance:
#
#     python -m mroc.progreso --modelos modelos/prueba_1d
#
# Salvaguardas de scripts/lote_reentrenamiento.sh (git, entorno del lock,
# archivos congelados sin cambios, un solo lote a la vez con
# modelos/.lote.lock, agente cortado desde cero y fallos del plan 11) y una
# mas: no arranca si la tanda 1 ya empezo (modelos/COMMIT_ENTRENAMIENTO).
#
# PASOS y SALIDA solo se cambian para probar el script; decidir_prueba_1d.py
# no acepta agentes de otro presupuesto salvo que se le pida con --pasos.
#
# Todo va dentro de main: bash lee la funcion entera antes de ejecutarla, asi
# que editar este archivo mientras corre no cambia lo que hace.
set -u

lanzar() {  # perfil semilla
  local perfil=$1 semilla=$2
  local N="ppo_${perfil}_sin_turbulencia_s${semilla}"
  if [ -f "$SALIDA/$N/modelo.zip" ]; then
    echo "=== $N ya existe, se omite ==="
    return
  fi
  if [ -f "$SALIDA/$N/FALLO" ]; then
    echo "=== $N tiene un fallo declarado ($SALIDA/$N/FALLO), se omite ==="
    return
  fi
  local fallidos rc=0 destino
  fallidos=$(cat "$SALIDA/intentos/$N" 2>/dev/null || echo 0)
  while [ "$fallidos" -lt 2 ]; do
    if [ -d "$SALIDA/$N" ]; then
      mkdir -p "$SALIDA/incompletos"
      destino="$SALIDA/incompletos/${N}_$(date +%Y%m%d_%H%M%S)"
      mv "$SALIDA/$N" "$destino"
      [ -f "$SALIDA/entrenar_$N.log" ] && mv "$SALIDA/entrenar_$N.log" "$destino/entrenar.log"
    fi
    echo "=== $(date '+%F %T') inicio $N (intento $((fallidos + 1))) ==="
    PYTHONUNBUFFERED=1 .venv/bin/python -m mroc.entrenar_ppo --escenario sin_turbulencia \
      --pasos "$PASOS" --perfil "$perfil" --curriculo paper --semilla "$semilla" --nombre "$N" \
      --salida "$SALIDA" > "$SALIDA/entrenar_$N.log" 2>&1
    rc=$?
    echo "=== $(date '+%F %T') fin $N (exit $rc) ==="
    if [ "$rc" -eq 0 ] && [ -f "$SALIDA/$N/modelo.zip" ]; then
      rm -f "$SALIDA/intentos/$N"
      return
    fi
    fallidos=$((fallidos + 1))
    mkdir -p "$SALIDA/intentos"
    echo "$fallidos" > "$SALIDA/intentos/$N"
    cp "$SALIDA/entrenar_$N.log" "$SALIDA/entrenar_${N}_intento${fallidos}.log"
  done
  mkdir -p "$SALIDA/$N"
  {
    echo "Fallo declarado el $(date '+%F %T'): dos intentos terminaron con error (ultimo exit $rc)"
    echo "Plan 11 de REFERENCIAS_PROTOCOLO.md 9. Final del log:"
    tail -n 20 "$SALIDA/entrenar_${N}_intento2.log" 2>/dev/null
  } > "$SALIDA/$N/FALLO"
  echo "=== $(date '+%F %T') $N: FALLO DECLARADO ($SALIDA/$N/FALLO) ==="
}

main() {
  cd "$(dirname "$0")/.." || exit 1

  if ! git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    echo "No hay repositorio git: sin el no se puede ligar cada agente a su commit; se aborta."
    exit 1
  fi
  if ! .venv/bin/python scripts/comprobar_entorno.py > /dev/null 2>&1; then
    echo "El entorno no coincide con requirements.lock.txt; se aborta:"
    .venv/bin/python scripts/comprobar_entorno.py | grep -A2 FALLA
    exit 1
  fi
  if [ -f modelos/COMMIT_ENTRENAMIENTO ]; then
    echo "La tanda 1 ya empezo (modelos/COMMIT_ENTRENAMIENTO): la prueba 1.d va antes; se aborta."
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
    echo "Ya hay un lote en marcha (modelos/.lote.lock); se aborta."
    exit 1
  fi
  trap 'trap - INT TERM; echo "=== $(date "+%F %T") prueba interrumpida ==="; kill 0' INT TERM

  # Un hilo por proceso en las bibliotecas numericas, como en el lote;
  # entrenar_ppo.py ya fija torch a 1 hilo.
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  # 5M, el presupuesto de los 60 agentes (REFERENCIAS_PROTOCOLO.md 4).
  PASOS=${PASOS:-5000000}
  SALIDA=${SALIDA:-modelos/prueba_1d}
  mkdir -p "$SALIDA"
  echo "Commit: $(git rev-parse --short HEAD); $PASOS pasos por agente; en $SALIDA"

  local perfil semilla
  for semilla in 0 1; do
    for perfil in paper sb3; do
      lanzar "$perfil" "$semilla" &
    done
  done
  wait
  echo "=== $(date '+%F %T') entrenamiento de la prueba 1.d completo ==="
  .venv/bin/python scripts/decidir_prueba_1d.py --modelos "$SALIDA" --pasos "$PASOS" \
    | tee "$SALIDA/DECISION.txt"
}

main "$@"
exit $?
