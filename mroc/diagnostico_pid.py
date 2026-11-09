"""
Diagnostico del PID (VERIFICACION.md 39): por que acierta mas con el
protocolo de este trabajo que con el de los autores en moderada y severa.

    python -m mroc.diagnostico_pid --salida datos/diagnostico_pid/

Factorial completo de cuatro factores, cada uno con el valor de los autores
(A, como la replica) o el de este trabajo (P, como mroc/evaluar.py), en
moderada y severa; solo el PID, 100 casos por combinacion:

  casos   A: los de la condicion ([C-test-cond])   P: los de wind_none ([C-test])
  viento  A: el vector del caso de la condicion      P: horizontal, sorteado con la semilla
  ruido   A: el guardado en el caso                  P: sembrado con la semilla
  V_a     A: 25 m/s                                  P: 18 m/s

Una combinacion se nombra con cuatro letras en ese orden: AAAA es la replica
con el Dryden corregido y PPPP la evaluacion de este trabajo. W_20 del preset,
rho 1.225, bucle con la referencia en cada paso y semilla 10000 + indice en
todas. La Va inicial es siempre la del caso respecto al aire (VERIFICACION.md
36): con el viento explicito se da v_suelo = v_aire + R_bv w; con el sorteado
lo hace el entorno.
"""

import argparse
import itertools
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluar import CONFIG_EVALUACION, RUTA_TEST_SET, SEMILLA_EVALUACION, _aplanar_info
from .replica_paper import RHO_PAPER, W20_PRESET_KT, cargar_conjunto

CONDICIONES = ("moderate", "severe")
MODULO_VIENTO_MPS = {"moderate": 15.0, "severe": 23.0}   # [P] IV.D
VELOCIDAD_NOMINAL = {"A": 25.0, "P": 18.0}
VELOCIDADES = ("velocity_u", "velocity_v", "velocity_w")
VIENTO = ("wind_n", "wind_e", "wind_d")


def _rot_b_v(roll, pitch, yaw):
    """R_bv de PyFly (pyfly.py, _rot_b_v): de ejes vehiculo a ejes cuerpo."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cp * cy, cp * sy, -sp],
                     [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp],
                     [cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp]])


def _rot(estado):
    return _rot_b_v(estado["roll"], estado["pitch"], estado["yaw"])


def _v_aire(estado):
    """Velocidad respecto al aire en ejes cuerpo: v - R_bv w (sin viento, v)."""
    v = np.array([estado[k] for k in VELOCIDADES], dtype=float)
    w = np.array([estado.get(k, 0.0) for k in VIENTO], dtype=float)
    return v - _rot(estado) @ w


def opciones(caso_cond, caso_none, f_casos, f_viento, f_ruido):
    """Estado, objetivo y ruido de un caso segun los factores."""
    base = caso_cond if f_casos == "A" else caso_none
    estado = {k: v for k, v in base["state"].items() if k not in VIENTO}
    v_aire = _v_aire(base["state"])
    if f_viento == "A":
        w = np.array([caso_cond["state"][k] for k in VIENTO], dtype=float)
        v_suelo = v_aire + _rot(estado) @ w
        estado.update(dict(zip(VIENTO, w.tolist())))
        estado.update(dict(zip(VELOCIDADES, v_suelo.tolist())))
    else:
        # El entorno sortea el viento y suma R_bv w a esta velocidad.
        estado.update(dict(zip(VELOCIDADES, v_aire.tolist())))
    kw = {"turbulence_noise": caso_cond["turbulence_noise"]} if f_ruido == "A" else {}
    return {"state": estado, "target": base["target"], "sim_reset_kw": kw}


def evaluar(args):
    cond, combinacion = args
    f_casos, f_viento, f_ruido, f_va = combinacion
    from pyfly.pid_controller import PIDController
    from .env import CONFIG_ENTORNO, MROCFixedWingEnv

    sim_kw = {"turbulence": True, "rho": RHO_PAPER}
    if f_viento == "P":
        m = MODULO_VIENTO_MPS[cond]
        sim_kw.update(wind_magnitude_min=m, wind_magnitude_max=m)
    config_kw = {**CONFIG_EVALUACION, "action": {"scale_space": False}}
    env = MROCFixedWingEnv(str(CONFIG_ENTORNO), w20_knots=W20_PRESET_KT[cond], sim_config_kw=sim_kw,
                           config_kw=config_kw, nominal_airspeed_mps=VELOCIDAD_NOMINAL[f_va])
    casos_cond = cargar_conjunto(cond)
    casos_none = list(np.load(RUTA_TEST_SET, allow_pickle=True))
    pid = PIDController(env.simulator.dt)
    filas = []
    for i in range(len(casos_cond)):
        env.reset(seed=SEMILLA_EVALUACION + i,
                  options=opciones(casos_cond[i], casos_none[i], f_casos, f_viento, f_ruido))
        va_inicial = env.simulator.state["Va"].value
        pid.reset()
        term = trunc = False
        pasos = 0
        while not (term or trunc):
            pid.set_reference(env.target["roll"], env.target["pitch"], env.target["Va"])
            s = env.simulator.state
            omega = env.simulator.get_states_vector(["omega_p", "omega_q", "omega_r"])
            _, _, term, trunc, info = env.step(pid.get_action(s["roll"].value, s["pitch"].value,
                                                             s["Va"].value, omega))
            pasos += 1
        filas.append(_aplanar_info(info, {"condicion": cond, "combinacion": "".join(combinacion),
                                          "caso": i, "pasos": pasos, "va_inicial": va_inicial}))
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, default=Path("datos/diagnostico_pid"))
    ap.add_argument("--procesos", type=int, default=16)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    tareas = [(c, comb) for c in CONDICIONES for comb in itertools.product("AP", repeat=4)]
    with Pool(args.procesos) as pool:
        resultados = pool.map(evaluar, tareas)
    df = pd.DataFrame([f for filas in resultados for f in filas])
    args.salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida / "casos.csv", index=False)

    exito = {v: f"success_{v}" for v in ("all", "roll", "pitch", "Va")}
    resumen = (df.groupby(["condicion", "combinacion"])[list(exito.values())]
               .mean().mul(100).round(1).rename(columns=lambda c: c.replace("success_", "exito_") + "_pct")
               .reset_index())
    resumen.to_csv(args.salida / "resumen.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(resumen.to_string(index=False))


if __name__ == "__main__":
    main()
