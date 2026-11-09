"""
Figuras de la memoria que necesitan simular (no cambian ningun resultado):

- cap4_defecto_dryden.pdf: rafagas de un episodio con el modelo de Dryden tal como lo
  construye PyFly 0.1.2 (argumentos desplazados, pyfly.py:648) y con el del trabajo
  (mroc.dryden_mroc), misma semilla, preset ligero y 1500 pasos, como en la evaluacion.
- cap5_episodio.pdf: un caso de prueba volado por el PID y por un agente PPO, con los
  mismos bucles que mroc.evaluar (misma semilla por caso). El agente y el caso salen de
  una regla fija: tipo TL-P (el que iguala al PID), la semilla mediana por exito en los
  7 escenarios; escenario mroc_tipico; entre los casos que aciertan los dos, el de
  variacion de control del agente mas cercana a su mediana. Se comprueba que los pasos
  y el exito coinciden con datos/eval_*_casos.csv.

    python -m mroc.figuras_simulacion --memoria ../tfm-mroc-memoria
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mroc.figuras_cap5 import REJILLA, TINTA, TINTA_2, coma, estilo

AZUL, NARANJA = "#2a78d6", "#eb6834"
ESC_EP = "mroc_tipico"
TIPO_EP = "ppo_prog_generico_light"


def defecto(salida):
    from pyfly.dryden import DrydenGustModel
    from mroc.dryden_mroc import MROCDrydenGustModel
    pasos = 1500
    original = DrydenGustModel(pasos, 0.01, 2.1, intensity="light")   # como pyfly.py:648
    corregido = MROCDrydenGustModel(dt=0.01, b=2.1, h=100.0, V_a=18.0, w20_knots=15.0)
    for m in (original, corregido):
        m.seed(0)
        m.reset()
        m.simulate(pasos)
    t = np.arange(pasos) * 0.01
    fig, ejes = plt.subplots(3, 1, figsize=(6.3, 3.9), sharex=True)
    for k, (ax, nombre) in enumerate(zip(ejes, ("$u_g$", "$v_g$", "$w_g$"))):
        so, sc = original.vel_lin[k].std(), corregido.vel_lin[k].std()
        ax.plot(t, corregido.vel_lin[k], color=AZUL, lw=1.2, label="modelo corregido")
        ax.plot(t, original.vel_lin[k], color=NARANJA, lw=1.4, ls="--", label="PyFly 0.1.2")
        ax.set_ylabel(f"{nombre} (m/s)")
        ax.text(1.0, 1.02, f"σ en este episodio: {coma(sc, 2)} frente a {coma(so, 3)} m/s", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=TINTA_2)
        ax.grid(color=REJILLA, lw=0.6)
        ax.yaxis.set_major_formatter(lambda y, _: coma(y, 1))
    ejes[-1].set_xlabel("Tiempo (s)")
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(salida / "cap4_defecto_dryden.pdf")
    plt.close(fig)


def elegir(datos):
    pid = pd.read_csv(datos / "eval_pid_casos.csv")
    esc7 = [e for e in pid.escenario.unique() if e != "generico_severe"]
    exito = {}
    for s in range(10):
        c = pd.read_csv(datos / f"eval_{TIPO_EP}_s{s}_casos.csv")
        exito[s] = c[c.escenario.isin(esc7)].groupby("escenario").success_all.mean().mean()
    semilla = sorted(exito, key=exito.get)[4]
    ag = pd.read_csv(datos / f"eval_{TIPO_EP}_s{semilla}_casos.csv")
    p = pid[pid.escenario == ESC_EP].set_index("caso")
    a = ag[ag.escenario == ESC_EP].set_index("caso")
    ambos = a[(a.success_all == 1) & (p.success_all == 1)]
    caso = int((ambos.control_variation_all - ambos.control_variation_all.median()).abs().idxmin())
    return semilla, caso, p.loc[caso], a.loc[caso]


def _registro(env):
    s = env.simulator.state
    return {"roll": np.degrees(s["roll"].value), "pitch": np.degrees(s["pitch"].value), "Va": s["Va"].value,
            "ref_roll": np.degrees(env.target["roll"]), "ref_pitch": np.degrees(env.target["pitch"]),
            "ref_Va": env.target["Va"]}


def _ordenes(env, n):
    s = env.simulator.state
    return {k: np.asarray(s[k].history["command"][-n:]) for k in ("aileron", "elevator", "throttle")}


def volar(caso_i, semilla_agente):
    from pyfly.pid_controller import PIDController
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from mroc.env import config_de_modelo
    from mroc.evaluar import SEMILLA_EVALUACION, _env_evaluacion, _estado_del_caso, cargar_test_set
    casos = cargar_test_set()
    caso = casos[caso_i]
    opciones = {"state": _estado_del_caso(caso), "target": caso["target"]}
    semilla = SEMILLA_EVALUACION + caso_i
    series = {}
    # PID: el bucle de mroc.evaluar.evaluar_pid
    env = _env_evaluacion(ESC_EP, "scenarios", use_pid=True)
    pid = PIDController(env.simulator.dt)
    env.reset(seed=semilla, options=opciones)
    pid.reset()
    filas, term, trunc = [], False, False
    while not (term or trunc):
        pid.set_reference(env.target["roll"], env.target["pitch"], env.target["Va"])
        s = env.simulator.state
        omega = env.simulator.get_states_vector(["omega_p", "omega_q", "omega_r"])
        _, _, term, trunc, info = env.step(pid.get_action(s["roll"].value, s["pitch"].value, s["Va"].value, omega))
        filas.append(_registro(env))
    series["PID"] = (pd.DataFrame(filas), _ordenes(env, len(filas)), info)
    # PPO: el bucle de mroc.evaluar.evaluar_ppo
    carpeta = Path(f"modelos/{TIPO_EP}_s{semilla_agente}")
    base = _env_evaluacion(ESC_EP, "scenarios", use_pid=False, config_path=config_de_modelo(carpeta))
    venv = VecNormalize.load(str(carpeta / "vecnormalize.pkl"), DummyVecEnv([lambda: base]))
    venv.training, venv.norm_reward = False, False
    modelo = PPO.load(str(carpeta / "modelo.zip"), device="cpu")
    obs = venv.normalize_obs(np.asarray([base.reset(seed=semilla, options=opciones)[0]]))
    filas, term, trunc = [], False, False
    while not (term or trunc):
        accion, _ = modelo.predict(obs, deterministic=True)
        o, _, term, trunc, info = base.step(accion[0])
        obs = venv.normalize_obs(np.asarray([o]))
        filas.append(_registro(base))
    series["PPO"] = (pd.DataFrame(filas), _ordenes(base, len(filas)), info)
    return series


def episodio(datos, salida):
    import torch
    torch.set_num_threads(1)
    semilla, caso, fila_pid, fila_ag = elegir(datos)
    series = volar(caso, semilla)
    for nombre, fila in (("PID", fila_pid), ("PPO", fila_ag)):
        df, _, info = series[nombre]
        assert len(df) == fila.pasos, (nombre, len(df), fila.pasos)
        assert info["success"]["all"] == fila.success_all, nombre
    fig, ejes = plt.subplots(3, 2, figsize=(6.3, 5.2), sharex=True)
    etiquetas = [("roll", "Alabeo $\\phi$ (°)", "aileron", "Alerón virtual (°)", True),
                 ("pitch", "Cabeceo $\\theta$ (°)", "elevator", "Elevador virtual (°)", True),
                 ("Va", "$V_a$ (m/s)", "throttle", "Acelerador (0-1)", False)]
    for f, (var, ylab, act, ylab2, grados) in enumerate(etiquetas):
        for nombre, color, ls in (("PID", TINTA, "-"), ("PPO", AZUL, "-")):
            df, ordenes, _ = series[nombre]
            t = np.arange(len(df)) * 0.01
            ejes[f, 0].plot(t, df[var], color=color, lw=1.4, ls=ls, label=nombre)
            u = np.degrees(ordenes[act]) if grados else ordenes[act]
            ejes[f, 1].plot(t, u, color=color, lw=1.0, label=nombre)
        dfp = series["PID"][0]
        ejes[f, 0].plot(np.arange(len(dfp)) * 0.01, dfp[f"ref_{var}"], color=TINTA_2, lw=1, ls=":",
                        label="referencia")
        ejes[f, 0].set_ylabel(ylab)
        ejes[f, 1].set_ylabel(ylab2)
    for ax in ejes.flat:
        ax.grid(color=REJILLA, lw=0.6)
        ax.yaxis.set_major_formatter(lambda y, _: coma(y, 0) if float(y).is_integer() else coma(y, 1))
    for ax in ejes[-1]:
        ax.set_xlabel("Tiempo (s)")
    ejes[0, 0].set_title("Estado frente a la referencia", fontsize=9.5, color=TINTA)
    ejes[0, 1].set_title("Órdenes a los actuadores", fontsize=9.5, color=TINTA)
    fig.legend(*ejes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(salida / "cap5_episodio.pdf")
    plt.close(fig)
    print(f"episodio: {TIPO_EP}_s{semilla}, caso {caso}, {ESC_EP}; pasos PID {int(fila_pid.pasos)}, "
          f"PPO {int(fila_ag.pasos)}; variacion de control PID {fila_pid.control_variation_all:.3f}, "
          f"PPO {fila_ag.control_variation_all:.3f} s^-1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memoria", type=Path, default=Path("../tfm-mroc-memoria"))
    ap.add_argument("--datos", type=Path, default=Path("datos"))
    args = ap.parse_args()
    salida = args.memoria / "figuras"
    estilo(args.memoria)
    defecto(salida)
    episodio(args.datos, salida)


if __name__ == "__main__":
    main()
