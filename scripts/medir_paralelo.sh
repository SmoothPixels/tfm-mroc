#!/usr/bin/env bash
# Mide cuantos entrenamientos simultaneos dan mas velocidad total en esta
# maquina (VERIFICACION.md 21). Uso:
#
#     scripts/medir_paralelo.sh 6 9 12 16      # valores de PARALELO a probar
#
# Para cada valor lanza a la vez ese numero de entrenamientos cortos (60.000
# pasos, mezcla de los tres dominios, semillas 900 en adelante) en una carpeta
# temporal que se borra al final, y da los pasos por segundo sumados. Usa las
# mismas variables de entorno que scripts/lote_reentrenamiento.sh. El arranque
# de cada proceso (unos segundos) pesa igual en todos los valores.
set -u
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PASOS=60000
DOMINIOS=(sin_turbulencia generico_light mroc_severo)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

for K in "$@"; do
  inicio=$(date +%s.%N)
  for ((i = 0; i < K; i++)); do
    dominio=${DOMINIOS[$((i % 3))]}
    .venv/bin/python -m mroc.entrenar_ppo --escenario "$dominio" --pasos $PASOS \
      --perfil paper --semilla $((900 + i)) --nombre "medida_${K}_$i" --salida "$TMP" \
      > "$TMP/log_${K}_$i.txt" 2>&1 &
  done
  wait
  fin=$(date +%s.%N)
  total=$(grep -h -o 'Total [0-9,]* pasos' "$TMP"/log_"${K}"_*.txt | tr -dc '0-9\n' \
    | awk '{s += $1} END {print s}')
  awk -v k="$K" -v t="$total" -v a="$inicio" -v b="$fin" 'BEGIN {
    printf "PARALELO=%-3s %9d pasos en %6.1f s -> %6.0f pasos/s en total\n", k, t, b - a, t / (b - a) }'
done
