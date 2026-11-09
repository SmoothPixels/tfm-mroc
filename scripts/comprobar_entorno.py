"""
Comprueba que el Python con que se ejecuta tiene el entorno exacto del
experimento. Uso, con el venv activo (tambien lo llama scripts/instalar_lock.sh
al terminar):

    python scripts/comprobar_entorno.py

  1. Python 3.14 (el trabajo se verifico con 3.14.7; otra 3.14.x da un aviso).
  2. pip 26.2.1, el del .venv en que se verifico el trabajo.
  3. Los paquetes de requirements.lock.txt, cada uno en su version, y ningun
     otro (torch en su version de CPU, 2.14.0+cpu).
  4. fixed-wing-gym instalado en modo editable desde ./fixed-wing-gym, en el
     commit que registra el lock, con el parche de Gymnasium y sin ningun otro
     cambio (patches/apply_gymnasium_patch.sh). Vale el repo original o el
     fork de respaldo, que tiene el mismo commit.
  5. pip check: solo faltan future, gym y pyglet, que gym-fixed-wing declara y
     no se instalan a proposito (el gym clasico rompe gymnasium).
  6. Las bibliotecas del sistema que enlazan los binarios del lock y no vienen
     dentro de los wheels (readelf -d sobre site-packages, 24 sep 2026). Sin
     las de opencv, SubprocVecEnv no arranca (VERIFICACION.md 23).

Solo usa la biblioteca estandar: informa aunque falten paquetes. Sale con 1 si
algo no coincide.
"""

import ctypes
import importlib.metadata as md
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

RAIZ = Path(__file__).resolve().parents[1]
LOCK = RAIZ / "requirements.lock.txt"
FIXED_WING_GYM = RAIZ / "fixed-wing-gym"
ARCHIVO_PARCHEADO = "gym_fixed_wing/fixed_wing.py"
PYTHON = (3, 14, 7)
PIP = "26.2.1"
FALTAN_A_PROPOSITO = {"future", "gym", "pyglet"}

# Biblioteca del sistema: (paquete de Arch, paquete de Debian 13), consultados
# con pacman -Qo y dpkg -S el 24 sep 2026. Las del nucleo de glibc (libc, libm,
# libdl, libpthread, librt) no se listan. Las ocho ultimas son de opencv-python.
BIBLIOTECAS = {
    "libgcc_s.so.1": ("libgcc", "libgcc-s1"),
    "libstdc++.so.6": ("libstdc++", "libstdc++6"),
    "libz.so.1": ("zlib", "zlib1g"),
    "libGL.so.1": ("libglvnd", "libgl1"),
    "libglib-2.0.so.0": ("glib2", "libglib2.0-0t64"),
    "libgthread-2.0.so.0": ("glib2", "libglib2.0-0t64"),
    "libSM.so.6": ("libsm", "libsm6"),
    "libICE.so.6": ("libice", "libice6"),
    "libX11.so.6": ("libx11", "libx11-6"),
    "libXext.so.6": ("libxext", "libxext6"),
    "libxcb.so.1": ("libxcb", "libxcb1"),
}

RESULTADOS = []


def check(nombre, condicion, detalle=""):
    """Registra e imprime una comprobacion, como tests/verificar.py."""
    RESULTADOS.append((nombre, bool(condicion)))
    print(f"[{'PASA' if condicion else 'FALLA'}] {nombre}" + (f"\n         {detalle}" if detalle else ""))


def normalizar(nombre):
    """Nombre de distribucion normalizado (PEP 503): Werkzeug y werkzeug son el mismo."""
    return re.sub(r"[-_.]+", "-", nombre).lower()


def leer_lock():
    """
    Devuelve ({nombre: version} de las lineas nombre==version del lock,
    {url, commit, nombre} de su linea -e git+URL@COMMIT#egg=NOMBRE).
    """
    fijados, editable = {}, None
    for linea in LOCK.read_text().splitlines():
        m = re.fullmatch(r"-e git\+(?P<url>.+)@(?P<commit>[0-9a-f]{40})#egg=(?P<nombre>.+)", linea)
        if m:
            editable = m.groupdict()
        elif "==" in linea:
            nombre, version = linea.split("==")
            fijados[normalizar(nombre)] = version
    return fijados, editable


def git(*args):
    """Ejecuta git dentro de fixed-wing-gym/ y devuelve su salida."""
    return subprocess.run(["git", "-C", str(FIXED_WING_GYM), *args],
                          capture_output=True, text=True, check=True).stdout


def parchear(texto):
    """Las tres sustituciones de patches/apply_gymnasium_patch.sh, linea a linea como sed."""
    lineas = []
    for linea in texto.split("\n"):
        if linea == "import gym":
            linea = "import gymnasium as gym"
        elif linea == "from gym.utils import seeding":
            linea = "from gymnasium.utils import seeding"
        lineas.append(linea.replace("gym.GoalEnv", "object", 1))
    return "\n".join(lineas)


def comprobar_python_y_pip():
    """Version del interprete y de pip."""
    v = sys.version_info[:3]
    texto = ".".join(map(str, v))
    check("Python 3.14", v[:2] == PYTHON[:2], f"{texto} en {sys.executable}")
    if v[:2] == PYTHON[:2] and v != PYTHON:
        print(f"         AVISO: el trabajo se verifico con {'.'.join(map(str, PYTHON))}")
    try:
        pip = md.version("pip")
    except md.PackageNotFoundError:
        pip = None
    check(f"pip {PIP}", pip == PIP, f"instalado: {pip}")


def comprobar_paquetes(fijados, editable):
    """Paquetes instalados frente al lock: ni faltan, ni sobran, ni cambian de version."""
    instalados = {normalizar(d.metadata["Name"]): d.version for d in md.distributions()}
    instalados.pop("pip", None)   # pip freeze no se lista a si mismo: el lock no lo recoge
    esperados = set(fijados) | {normalizar(editable["nombre"])}

    faltan = sorted(esperados - set(instalados))
    sobran = sorted(f"{n}=={instalados[n]}" for n in set(instalados) - esperados)
    distintos = sorted(f"{n} {instalados[n]} (lock: {v})" for n, v in fijados.items()
                       if n in instalados and instalados[n] != v)
    check(f"Los {len(esperados)} paquetes de requirements.lock.txt estan instalados",
          not faltan, f"faltan: {', '.join(faltan)}" if faltan else "")
    check("Cada paquete en la version del lock", not distintos, "; ".join(distintos))
    check("No hay paquetes fuera del lock", not sobran, ", ".join(sobran))
    check("torch es la version de CPU (2.14.0+cpu, indice de PyTorch)",
          instalados.get("torch") == fijados["torch"] == "2.14.0+cpu",
          f"instalado: {instalados.get('torch')}")


def comprobar_fixed_wing_gym(editable):
    """Instalacion editable, commit del lock y parche de Gymnasium exacto."""
    nombre = normalizar(editable["nombre"])
    try:
        direct = json.loads(md.distribution(nombre).read_text("direct_url.json") or "{}")
    except md.PackageNotFoundError:
        direct = {}
    origen = Path(unquote(urlparse(direct.get("url", "")).path))
    check("gym-fixed-wing instalado en modo editable desde ./fixed-wing-gym",
          direct.get("dir_info", {}).get("editable", False)
          and origen.resolve() == FIXED_WING_GYM.resolve(),
          f"origen: {direct.get('url')}")

    if not (FIXED_WING_GYM / ".git").exists():
        check("fixed-wing-gym/ es un clon de git", False, f"no existe {FIXED_WING_GYM}/.git")
        return
    commit = git("rev-parse", "HEAD").strip()
    remoto = git("remote", "get-url", "origin").strip()
    check(f"fixed-wing-gym en el commit del lock ({editable['commit'][:7]})",
          commit == editable["commit"], f"HEAD {commit}, origin {remoto}")

    cambios = git("status", "--porcelain", "--untracked-files=no").splitlines()
    check(f"En fixed-wing-gym solo cambia {ARCHIVO_PARCHEADO}",
          cambios == [f" M {ARCHIVO_PARCHEADO}"], "; ".join(cambios) or "ningun cambio: falta el parche")
    original = git("show", f"HEAD:{ARCHIVO_PARCHEADO}")
    actual = (FIXED_WING_GYM / ARCHIVO_PARCHEADO).read_text()
    check("fixed_wing.py es el original con las tres sustituciones del parche de Gymnasium",
          actual == parchear(original))


def comprobar_pip_check():
    """pip check solo echa de menos las dependencias de gym-fixed-wing que se omiten a proposito."""
    r = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    lineas = r.stdout.strip().splitlines()
    patron = re.compile(r"gym-fixed-wing 0\.1\.0 requires (\S+), which is not installed\.")
    omitidas = {m.group(1) for linea in lineas if (m := patron.fullmatch(linea))}
    check("pip check: solo faltan future, gym y pyglet de gym-fixed-wing (omitidos a proposito)",
          len(lineas) == len(FALTAN_A_PROPOSITO) and omitidas == FALTAN_A_PROPOSITO,
          "\n         ".join(lineas))


def comprobar_bibliotecas():
    """Bibliotecas del sistema que cargan los binarios de los wheels."""
    faltan = []
    for lib in BIBLIOTECAS:
        try:
            ctypes.CDLL(lib)
        except OSError:
            faltan.append(lib)
    arch = sorted({BIBLIOTECAS[b][0] for b in faltan})
    debian = sorted({BIBLIOTECAS[b][1] for b in faltan})
    check(f"Las {len(BIBLIOTECAS)} bibliotecas del sistema que piden los wheels estan instaladas",
          not faltan,
          f"faltan: {', '.join(faltan)}\n         Arch: sudo pacman -S {' '.join(arch)}"
          f"\n         Debian/Ubuntu: sudo apt install {' '.join(debian)}" if faltan else "")


def main():
    """Ejecuta las comprobaciones y sale con 1 si alguna falla."""
    fijados, editable = leer_lock()
    comprobar_python_y_pip()
    comprobar_paquetes(fijados, editable)
    comprobar_fixed_wing_gym(editable)
    comprobar_pip_check()
    comprobar_bibliotecas()

    fallos = [n for n, ok in RESULTADOS if not ok]
    print(f"\n{len(RESULTADOS) - len(fallos)}/{len(RESULTADOS)} comprobaciones del entorno pasan")
    if fallos:
        print("FALLAN:", *fallos, sep="\n  - ")
        sys.exit(1)
    print(f"Entorno identico a {LOCK.name}.")


if __name__ == "__main__":
    main()
