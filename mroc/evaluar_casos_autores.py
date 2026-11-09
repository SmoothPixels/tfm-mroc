"""
Evaluacion descriptiva con los casos con viento de los autores
(REFERENCIAS_PROTOCOLO.md 9, punto 15; VERIFICACION.md 39 y 40).

    python -m mroc.evaluar_casos_autores --controlador pid --salida datos/casos_autores/
    python -m mroc.evaluar_casos_autores --controlador ppo --modelo modelos/ppo_mroc_severo_s0 \
        --salida datos/casos_autores/

Evalua un controlador sobre los 100 casos de light, moderate y severe de
[C-test-cond] tal como los publicaron los autores (estado inicial, objetivo,
viento medio y ruido de Dryden de cada caso), con la combinacion AAAA de
VERIFICACION.md 39: mroc/replica_paper.py con --dryden corregido y --bucle
correcto (W_20 del preset, velocidad nominal de 25 m/s, rho 1.225). `none` no
se evalua: sus casos son los de [C-test] y, sin viento ni turbulencia, el
resultado es el de sin_turbulencia en la evaluacion principal.

Escribe en --salida eval_<nombre>_casos.csv (una fila por condicion y caso,
con alfa y beta al arrancar y si quedan fuera de la Tabla I de [P]) y
eval_<nombre>_resumen.csv (formato Tabla III). Solo descriptivo: no entra en
F1-F4 (mroc/analisis_casos_autores.py hace la tabla).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .diagnostico_pid import _v_aire
from .evaluar import resumen_tabla_iii
from .replica_paper import cargar_conjunto, evaluar_pid, evaluar_ppo

CONDICIONES = ("light", "moderate", "severe")

# [P] Tabla I: alfa y beta iniciales en ±26 grados; el entrenamiento recorre
# ±25.4 y ±26 (VERIFICACION.md 24).
LIMITE_TABLA_I_GRADOS = 26.0


def angulos_iniciales(caso):
    """
    Alfa y beta al arrancar, en grados, de la velocidad del caso respecto al
    aire (v - R_bv w): son los que calcula el simulador al reiniciar, no los
    escritos en el estado, que no cuadran con sus velocidades
    (VERIFICACION.md 39).
    """
    u, v, w = _v_aire(caso["state"])
    va = float(np.sqrt(u * u + v * v + w * w))
    return float(np.degrees(np.arctan2(w, u))), float(np.degrees(np.arcsin(v / va)))


def evaluar(controlador, carpeta_modelo=None, n_casos=None):
    """Filas por condicion y caso de un controlador ("pid" o "ppo")."""
    filas = []
    for cond in CONDICIONES:
        casos = cargar_conjunto(cond)[:n_casos]
        if controlador == "pid":
            f = evaluar_pid(cond, "corregido", "correcto", casos)
        else:
            f = evaluar_ppo(cond, "corregido", "correcto", casos, carpeta_modelo)
        for fila in f:
            alfa, beta = angulos_iniciales(casos[fila["caso"]])
            fila.update(condicion=cond, alfa0_deg=alfa, beta0_deg=beta,
                        fuera_tabla_I=max(abs(alfa), abs(beta)) > LIMITE_TABLA_I_GRADOS)
        filas.extend(sorted(f, key=lambda x: x["caso"]))
        print(f"  {controlador:4s} {cond:9s} exito(todos)={100 * np.mean([x['success_all'] for x in f]):5.1f}%"
              f"  n={len(f)}")
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controlador", choices=["pid", "ppo"], required=True)
    ap.add_argument("--modelo", help="carpeta modelos/<nombre> si --controlador ppo")
    ap.add_argument("--salida", type=Path, default=Path("datos/casos_autores"))
    ap.add_argument("--n-casos", type=int, default=None, help="limitar casos (solo para pruebas rapidas)")
    args = ap.parse_args()
    if args.controlador == "ppo" and not args.modelo:
        ap.error("--modelo es obligatorio con --controlador ppo")

    nombre = "pid" if args.controlador == "pid" else Path(args.modelo).name
    df = pd.DataFrame(evaluar(args.controlador, args.modelo, args.n_casos))
    df.insert(0, "controlador", "PID" if args.controlador == "pid" else nombre)
    args.salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida / f"eval_{nombre}_casos.csv", index=False)
    res = resumen_tabla_iii(df.rename(columns={"condicion": "escenario"})).rename(columns={"escenario": "condicion"})
    res.to_csv(args.salida / f"eval_{nombre}_resumen.csv", index=False)


if __name__ == "__main__":
    main()
