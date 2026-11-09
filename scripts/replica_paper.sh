#!/usr/bin/env bash
# Replica exacta de la evaluacion de los autores de Bohn et al. (2019): el PID
# y los seis generalistas en sus cuatro conjuntos de prueba, con el Dryden
# original y con el corregido, y con el bucle de [C-eval] y el correcto.
# Protocolo: mroc/replica_paper.py. Analisis: mroc/analisis_replica.py.
# VERIFICACION.md seccion 16. Usa los agentes de la matriz archivada
# (modelos/archivo_2026-09-23/), con los que se hizo datos/replica/; los del
# reentrenamiento tienen los mismos nombres y no deben sobrescribirla.
cd "$(dirname "$0")/.." || exit 1
SAL=datos/replica
mkdir -p "$SAL/logs"
PY=.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # inferencia de una MLP pequena: un hilo por proceso
AGENTES="ppo_sb3_sin_turbulencia ppo_sb3_sin_turbulencia_s1 ppo_sb3_sin_turbulencia_s2
         ppo_sb3_prog_sin_turbulencia_s0 ppo_sb3_prog_sin_turbulencia_s1 ppo_sb3_prog_sin_turbulencia_s2"
for VAR in "original c_eval" "corregido c_eval" "original correcto"; do
  set -- $VAR
  $PY -m mroc.replica_paper --controlador pid --dryden "$1" --bucle "$2" --salida "$SAL" \
      > "$SAL/logs/pid_$1_$2.log" 2>&1 &
  for A in $AGENTES; do
    $PY -m mroc.replica_paper --controlador ppo --modelo "modelos/archivo_2026-09-23/$A" --dryden "$1" --bucle "$2" \
        --salida "$SAL" > "$SAL/logs/${A}_$1_$2.log" 2>&1 &
  done
done
wait
echo "=== REPLICA FIN $(date '+%H:%M') ==="
$PY -m mroc.analisis_replica --replica "$SAL" 2>/dev/null
