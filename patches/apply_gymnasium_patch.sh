#!/usr/bin/env bash
# Adapta gym-fixed-wing (2019, OpenAI Gym clasico) a Gymnasium.
#
# Solo tres sustituciones en los imports. Las diferencias de API (firma de
# reset, tupla de step) no se tocan aqui: se resuelven por herencia en
# mroc/env.py, y el codigo original queda igual salvo esos imports.
#
set -euo pipefail

TARGET="fixed-wing-gym/gym_fixed_wing/fixed_wing.py"

if [ ! -f "$TARGET" ]; then
  echo "ERROR: no existe $TARGET. Cloná el repo primero."
  exit 1
fi

if grep -q "import gymnasium as gym" "$TARGET"; then
  echo ">> Parche ya aplicado, nada que hacer."
  exit 0
fi

cp "$TARGET" "${TARGET}.orig"

# 1) El modulo importa el paquete `gym`, que ya no instalamos.
sed -i 's/^import gym$/import gymnasium as gym/' "$TARGET"
sed -i 's/^from gym\.utils import seeding$/from gymnasium.utils import seeding/' "$TARGET"

# 2) gym.GoalEnv no existe en Gymnasium. La clase FixedWingAircraftGoal no se
#    usa en este trabajo, pero su definicion revienta el import del modulo.
sed -i 's/gym\.GoalEnv/object/' "$TARGET"

echo ">> Parche aplicado. Original conservado en ${TARGET}.orig"
echo ">> Diff:"
diff -u "${TARGET}.orig" "$TARGET" || true
