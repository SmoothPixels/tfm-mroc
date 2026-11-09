#!/usr/bin/env bash
# Instala en un Python el entorno exacto del experimento, requirements.lock.txt,
# y comprueba que queda identico. Lo usa setup.sh; REPRODUCIR.md da los mismos
# pasos para hacerlos a mano:
#
#     PYTHON=.venv/bin/python scripts/instalar_lock.sh
#
#   1. pip 26.2.1, el del .venv en que se verifico el trabajo (pip --version,
#      24 sep 2026). pip freeze no se lista a si mismo: el lock no lo recoge.
#   2. torch desde el indice de CPU de PyTorch: el lock fija 2.14.0+cpu, que
#      no esta en PyPI. Desde PyPI, SB3 arrastraria la pila CUDA, que este
#      proyecto no usa porque el entrenamiento va en CPU (VERIFICACION.md 21).
#   3. El resto del lock desde PyPI con --no-deps: se instala lo que dice el
#      lock y nada mas, sin que pip resuelva versiones por su cuenta.
#   4. fixed-wing-gym (no esta en PyPI): clon en el commit que registra el
#      lock (877e4ba, 27 abr 2020, el ultimo de ese repo), parche de
#      Gymnasium e instalacion editable sin dependencias. La linea -e del lock
#      no vale para esto: instalaria el repo sin el parche y, con sus
#      dependencias, el gym clasico, que rompe gymnasium. Si el repo original
#      desaparece, hay un fork completo (mismo commit, autoria e historial de
#      Eivind Bøhn) en https://github.com/SmoothPixels/fixed-wing-gym: clonarlo
#      a mano en fixed-wing-gym/ antes de correr este script.
#   5. scripts/comprobar_entorno.py: Python, pip, cada paquete del lock en su
#      version y ninguno mas, fixed-wing-gym con el parche exacto y las
#      bibliotecas del sistema. Si algo no coincide, el script falla. Hasta el
#      24 sep 2026 se comparaba pip freeze con el lock linea a linea, lo que
#      fallaba con el fork de respaldo (otra URL en la linea -e).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python}
LOCK=requirements.lock.txt
PIP_VERSION=26.2.1
INDICE_TORCH_CPU=https://download.pytorch.org/whl/cpu

"$PY" -m pip install "pip==$PIP_VERSION"

"$PY" -m pip install --no-deps --index-url "$INDICE_TORCH_CPU" "$(grep '^torch==' "$LOCK")"

resto=$(mktemp)
trap 'rm -f "$resto"' EXIT
grep -vE '^(-e |torch==)' "$LOCK" > "$resto"
"$PY" -m pip install --no-deps -r "$resto"

linea=$(grep '^-e git+' "$LOCK")   # -e git+URL@COMMIT#egg=gym_fixed_wing
url=${linea#-e git+}
url=${url%@*}
commit=${linea##*@}
commit=${commit%%#*}
[ -d fixed-wing-gym ] || git clone "$url" fixed-wing-gym
git -C fixed-wing-gym checkout --quiet "$commit"
bash patches/apply_gymnasium_patch.sh
"$PY" -m pip install --no-deps -e ./fixed-wing-gym

"$PY" scripts/comprobar_entorno.py
