#!/usr/bin/env bash
# Montaje del entorno sin conda, usando solo venv de la biblioteca estandar.
# Instala el entorno exacto del experimento, requirements.lock.txt, con el que
# se entrena, se evalua y pasa tests.verificar (scripts/instalar_lock.sh).
#
# Requisito previo: Python 3.14 (verificado con 3.14.7). El lock es para 3.14;
# numpy 2.5.3 y scipy 1.18.1 exigen al menos 3.12 (Requires-Python de sus
# metadatos). Las bibliotecas del sistema que hacen falta las comprueba
# scripts/comprobar_entorno.py al final (lista en REPRODUCIR.md).
#   Arch : sudo pacman -S python
#   Otra : instalar Python 3.14 y exportar PYTHON_BIN con su ruta.
#
# Los mismos pasos, a mano, en REPRODUCIR.md.
#
# Hasta el 24 sep 2026 este script instalaba requirements.txt con Python 3.11
# y terminaba con `pip freeze > requirements.lock.txt`, que sobrescribia el
# lock con lo que hubiera instalado. Ahora el lock solo se lee.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3.14}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: no se encontro $PYTHON_BIN."
  echo "Instala Python 3.14 o exporta PYTHON_BIN con su ruta."
  exit 1
fi

VERSION=$("$PYTHON_BIN" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
case "$VERSION" in
  3.14.*) ;;
  *) echo "ERROR: $PYTHON_BIN es Python $VERSION; requirements.lock.txt es para 3.14."
     exit 1 ;;
esac
[ "$VERSION" = 3.14.7 ] || echo ">> AVISO: Python $VERSION; el trabajo se verifico con 3.14.7."
echo ">> Version del interprete: $VERSION"

"$PYTHON_BIN" -m venv .venv
PYTHON=.venv/bin/python scripts/instalar_lock.sh

echo
echo ">> Listo. Activar con: source .venv/bin/activate"
echo ">> Verificar con:      python -m tests.verificar"
