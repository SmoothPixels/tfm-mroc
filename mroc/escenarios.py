"""
Generacion de los escenarios de la matriz comparativa.

    python -m mroc.escenarios --salida scenarios/     # escribe los JSON
    python -m mroc.escenarios --listar                # los muestra

Cada escenario es un archivo de configuracion. Lo que
distingue una celda de la matriz de otra es:

  - `w20_knots`: la intensidad de la turbulencia de Dryden, derivada de la
    estadistica METAR del MROC (ver mroc/dryden_mroc.py y datos/percentiles.csv)
  - `rho`: la densidad del aire, corregida para la elevacion y las
    temperaturas del MROC (ver mroc/densidad_mroc.py y datos/densidad.csv)
  - `viento_medio_mps`: componente medio del viento, como en Bøhn et al.
    (2019) IV.D. Modulo fijo (wind_magnitude_min == wind_magnitude_max),
    horizontal y con direccion aleatoria en cada reset. PyFly (Wind.reset,
    lineas 678-684 de la v0.1.2) anadia una componente descendente; la anula
    MROCFixedWingEnv._viento_medio_horizontal (VERIFICACION.md 18).

Los escenarios genericos conservan `rho = 1.225` a proposito: reproducen las
condiciones del paper original de Bøhn et al. (2019), que simula al nivel del
mar. La comparacion generico/MROC cambia entonces dos cosas a la vez, viento
y densidad. Si se quiere aislar el
efecto de cada una hace falta una celda extra con `rho` del MROC y viento
generico; se genera con `--celda-control`.
"""

import argparse
import json
from pathlib import Path

from .dryden_mroc import ESCENARIOS

# Densidad al nivel del mar de la atmosfera estandar (U.S. Standard
# Atmosphere, 1976, tabla I, p. 52: rho0 = 1.225 kg/m3), la que trae
# pyfly_config.json.
RHO_ESTANDAR = 1.225

# Densidad media a la altura nominal de vuelo sobre el MROC, calculada sobre
# 129.291 reportes de la ventana 2012-2025. Ver datos/densidad.csv.
# La media mensual va de 1.0470 (abril) a 1.0523 (octubre), un 0.5 % (la
# imprime `python -m mroc.densidad_mroc`; no se guarda en datos/densidad.csv),
# asi que basta un unico valor y no hace falta una densidad por
# escenario. Elevacion 929 m (AIP
# de Centroamerica, AD 2.2 MROC). Hasta el 23 sep 2026 valia 1.0511, calculado
# con la elevacion provisional de 921 m; se mantuvo para no invalidar los
# agentes ya entrenados y se corrige al reentrenar. Del 23 al 24 sep 2026
# valio 1.0501, con 53 reportes de QNH imposible dentro de la media; sin
# ellos, 1.0502 (mroc/densidad_mroc.py, QNH_MIN_HPA; FORMULARIO.md D19).
RHO_MROC = 1.0502


def construir(celda_control=False):
    """Devuelve el diccionario de escenarios listos para escribir."""
    salida = {
        # Dominio de entrenamiento del paper original. Bohn et al. (2019)
        # seccion IV.C: "No wind or turbulence forces are enabled during
        # training of the controller." Densidad estandar, como en el paper.
        # Ver REFERENCIAS_PROTOCOLO.md seccion 3.
        "sin_turbulencia": {
            "nombre": "sin_turbulencia",
            "descripcion": ("sin viento ni turbulencia; dominio de "
                            "entrenamiento de Bohn et al. (2019) IV.C"),
            "w20_knots": None,
            "viento_medio_mps": 0.0,
            "sim_config_kw": {"turbulence": False, "rho": RHO_ESTANDAR,
                              "wind_magnitude_min": 0.0,
                              "wind_magnitude_max": 0.0},
            "notas": "Solo tiene sentido como dominio de entrenamiento y "
                     "como celda de control sin perturbacion.",
        },
    }
    for nombre, esc in ESCENARIOS.items():
        es_mroc = nombre.startswith("mroc")
        viento = esc["viento_medio_mps"]
        salida[nombre] = {
            "nombre": nombre,
            "descripcion": esc["descripcion"],
            "w20_knots": esc["w20_knots"],
            "viento_medio_mps": viento,
            "sim_config_kw": {
                "turbulence": True,
                "rho": RHO_MROC if es_mroc else RHO_ESTANDAR,
                "wind_magnitude_min": viento,
                "wind_magnitude_max": viento,
            },
            "notas": (
                "Densidad del MROC (elevacion 929 m, temperaturas del Valle "
                "Central)." if es_mroc else
                "Densidad estandar al nivel del mar, como el paper original."
            ),
        }

    if celda_control:
        # Aisla el efecto de la densidad: viento generico, densidad del MROC.
        salida["control_densidad"] = {
            "nombre": "control_densidad",
            "descripcion": ("viento del preset light del paper pero densidad "
                            "del MROC; aisla el efecto de la densidad"),
            "w20_knots": ESCENARIOS["generico_light"]["w20_knots"],
            "viento_medio_mps": ESCENARIOS["generico_light"]["viento_medio_mps"],
            "sim_config_kw": {
                "turbulence": True, "rho": RHO_MROC,
                "wind_magnitude_min": ESCENARIOS["generico_light"]["viento_medio_mps"],
                "wind_magnitude_max": ESCENARIOS["generico_light"]["viento_medio_mps"],
            },
            "notas": "Celda de control, no forma parte de la matriz de dominios de entrenamiento.",
        }

    return salida


def escribir(destino, celda_control=False):
    """Escribe cada escenario de construir() en <destino>/<nombre>.json; devuelve las rutas."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    escritos = []
    for nombre, esc in construir(celda_control).items():
        ruta = destino / f"{nombre}.json"
        ruta.write_text(json.dumps(esc, indent=2, ensure_ascii=False) + "\n")
        escritos.append(ruta)
    return escritos


def cargar(nombre, directorio="scenarios"):
    """Lee un escenario generado."""
    ruta = Path(directorio) / f"{nombre}.json"
    if not ruta.exists():
        disponibles = sorted(p.stem for p in Path(directorio).glob("*.json"))
        # Sin expresiones multilinea dentro del f-string: Python < 3.12 no las
        # admite (SyntaxError bajo 3.11, detectado en la imagen de Docker).
        lista = disponibles or "ninguno, corre python -m mroc.escenarios"
        raise FileNotFoundError(f"No existe {ruta}. Disponibles: {lista}")
    return json.loads(ruta.read_text())


def crear_env(nombre, config_path, directorio="scenarios", **kwargs):
    """
    Construye el entorno correspondiente a un escenario.

    :param nombre: clave del escenario, p. ej. "mroc_severo"
    :param config_path: fixed_wing_config.json del wrapper de gym
    """
    from .env import MROCFixedWingEnv

    esc = cargar(nombre, directorio)
    sim_kw = dict(esc["sim_config_kw"])
    sim_kw.update(kwargs.pop("sim_config_kw", {}))
    return MROCFixedWingEnv(config_path, w20_knots=esc["w20_knots"],
                            sim_config_kw=sim_kw, **kwargs)


def main():
    """Linea de comandos: escribe los escenarios en --salida o, con --listar, los muestra."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, default=Path("scenarios"))
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--celda-control", action="store_true",
                    help="anade la celda que aisla el efecto de la densidad")
    args = ap.parse_args()

    if args.listar:
        for nombre, esc in construir(args.celda_control).items():
            w20 = esc["w20_knots"]
            w20_txt = f"{w20:5.1f} kt" if w20 is not None else "   --   "
            print(f"{nombre:20s} W_20={w20_txt}  "
                  f"viento={esc['viento_medio_mps']:5.2f} m/s  "
                  f"rho={esc['sim_config_kw']['rho']:.4f}  "
                  f"{esc['descripcion']}")
        return

    escritos = escribir(args.salida, args.celda_control)
    print(f"{len(escritos)} escenarios escritos en {args.salida}/:")
    for r in escritos:
        print("  ", r)


if __name__ == "__main__":
    main()
