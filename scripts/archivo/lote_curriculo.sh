#!/usr/bin/env bash
# Estudio del curriculo: los tres agentes x tres semillas con la regla
# "progresivo" (+0.25 por ajuste) en vez de min(2*exito, 1) de [C-train].
# Perfil sb3, 2M pasos, identico a la matriz principal salvo la regla.
# Decision del 18 sep 2026 (VERIFICACION.md 10-11). Dos oleadas en
# paralelo: 6 procesos (~27 nucleos) y luego 3. Idempotente.
cd "$(dirname "$0")/../.."
PASOS=2000000
lanzar() {  # escenario semilla
  local N="ppo_sb3_prog_$1_s$2"
  if [ -f "modelos/$N/modelo.zip" ]; then echo "=== $N ya existe, se omite ==="; return; fi
  echo "=== $(date '+%H:%M:%S') inicio $N ==="
  PYTHONUNBUFFERED=1 .venv/bin/python -m mroc.entrenar_ppo --escenario "$1" --pasos $PASOS \
    --perfil sb3 --curriculo progresivo --semilla "$2" --nombre "$N" \
    > "modelos/entrenar_$N.log" 2>&1
  echo "=== $(date '+%H:%M:%S') fin $N (exit $?) ==="
}
for S in 0 1; do for E in sin_turbulencia generico_light mroc_severo; do lanzar $E $S & done; done; wait
for E in sin_turbulencia generico_light mroc_severo; do lanzar $E 2 & done; wait
echo "=== LOTE CURRICULO COMPLETO $(date '+%H:%M:%S') ==="
