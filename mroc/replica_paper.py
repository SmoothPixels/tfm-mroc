"""
Replica exacta de la evaluacion de los autores de Bøhn et al. (2019), tal
como la dejaron en su repositorio (fixed-wing-gym, commit cd691e1,
23-04-2020): sus cuatro conjuntos de prueba por condicion, con el viento
medio y el ruido de Dryden de cada caso, y el bucle de
evaluate_model_on_set ([C-eval]) con sus defectos.

    python -m mroc.replica_paper --controlador pid
    python -m mroc.replica_paper --controlador ppo --modelo modelos/archivo_2026-09-23/ppo_sb3_sin_turbulencia
    opciones: --condiciones none light moderate severe
              --dryden original|corregido   --bucle c_eval|correcto

Las fuentes de cada decision estan en REFERENCIAS_PROTOCOLO.md (seccion 5) y en
VERIFICACION.md (secciones 15 y 16).

Que se reproduce de [C-eval]:
  - Casos: examples/test_sets/test_set_wind_{cond}_step20-20-3.npy. Cada caso
    trae `state` (con el viento medio en wind_n/e/d), `target` y, salvo en
    `none`, `turbulence_noise` (4 x 1500), el ruido blanco de entrada de
    Dryden. Se pasan al reset como hace env_method("reset", **scenario).
  - Turbulencia: el DrydenGustModel de PyFly con el preset de la condicion
    (sim_config_kw turbulence_intensity), con su defecto de orden de
    argumentos (VERIFICACION.md 1.1). Con --dryden corregido se usa
    MROCDrydenGustModel con el W_20 del preset (15 / 30 / 45 kt) sobre el
    mismo ruido: entre ambas pasadas solo cambia el filtro.
  - Densidad 1.225 y el resto de la configuracion por defecto.
  - Protocolo IV.D: CONFIG_EVALUACION de mroc.evaluar (1500 pasos, bandas
    5/5/2, racha de 100, fin al exito).
  - PID, bucle c_eval: seis entornos que avanzan a la vez, como SubprocVecEnv
    con num_envs=6 (VERIFICACION.md 15). La referencia se toma en cada paso
    de info["target"] del paso anterior, asi que el primer paso de cada
    episodio, salvo los seis primeros, usa el objetivo final del episodio
    anterior de ese entorno. Las metricas se anaden en el orden en que
    terminan los episodios (columna orden_llegada).
  - PPO, bucle c_eval: la primera accion de cada episodio se calcula sobre la
    observacion sin normalizar, porque env_method("reset") no pasa por
    VecNormalize; el resto, sobre la normalizada con las estadisticas
    congeladas del agente.
  - --bucle correcto quita esos dos defectos: referencia actual en cada paso
    y observacion normalizada desde el primer paso.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluar import CONFIG_EVALUACION, _aplanar_info

CONDICIONES = ("none", "light", "moderate", "severe")

# W_20 de los presets de PyFly: MIL-F-8785C via MathWorks, REFERENCIAS_PROTOCOLO.md 7.
W20_PRESET_KT = {"light": 15.0, "moderate": 30.0, "severe": 45.0}

# Entornos en paralelo de la evaluacion de los autores, reconstruidos a partir
# del orden de sus resultados (VERIFICACION.md 15).
ENTORNOS_C_EVAL = 6

# Densidad de la configuracion por defecto; [P] no la cambia.
RHO_PAPER = 1.225


def _dir_ejemplos():
    import gym_fixed_wing
    return Path(gym_fixed_wing.__file__).parent / "examples"


def ruta_conjunto(cond):
    """Conjunto de prueba de una condicion en el paquete instalado: [C-test] con none, [C-test-cond] con las demas."""
    return _dir_ejemplos() / "test_sets" / f"test_set_wind_{cond}_step20-20-3.npy"


def ruta_resultados_autores(controlador, cond):
    """controlador: PID, RL_MLP o RL_CNN, como en los nombres de los autores."""
    return _dir_ejemplos() / "evaluations" / f"eval_res_{controlador}_{cond}.npy"


def sha256(ruta):
    """Huella SHA-256 de un archivo, para la procedencia de los conjuntos."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def cargar_conjunto(cond):
    """Los 100 casos del conjunto de prueba de una condicion."""
    casos = list(np.load(ruta_conjunto(cond), allow_pickle=True))
    assert len(casos) == 100, f"el conjunto {cond} debe tener 100 casos, tiene {len(casos)}"
    return casos


def crear_env(cond, dryden, use_pid, config_path=None):
    """
    Entorno de la replica para una condicion: densidad 1.225, turbulencia
    del preset de PyFly (--dryden original) o MROCDrydenGustModel con el
    W_20 del preset (--dryden corregido) y el protocolo IV.D de
    CONFIG_EVALUACION. `config_path`: por defecto la configuracion del
    paquete, con la que se hizo datos/replica/ (agentes archivados); para un
    agente, la suya (mroc.env.config_de_modelo).
    """
    from .env import CONFIG_PAQUETE, MROCFixedWingEnv

    sim_kw = {"turbulence": cond != "none", "rho": RHO_PAPER}
    w20 = None
    if cond != "none":
        if dryden == "original":
            sim_kw["turbulence_intensity"] = cond
        else:
            w20 = W20_PRESET_KT[cond]
    config_kw = dict(CONFIG_EVALUACION)
    if use_pid:
        # [C-eval]: el PID actua en unidades fisicas.
        config_kw["action"] = {"scale_space": False}
    # La replica midio el efecto de corregir el Dryden con la velocidad
    # nominal de PyFly (25 m/s); se deja fija para que datos/replica se siga
    # reproduciendo. La evaluacion propia usa 18 m/s (VERIFICACION.md 20).
    return MROCFixedWingEnv(str(config_path or CONFIG_PAQUETE), w20_knots=w20, sim_config_kw=sim_kw,
                            config_kw=config_kw, nominal_airspeed_mps=25.0)


def opciones_reset(caso):
    """
    Opciones de MROCFixedWingEnv.reset para un caso: su estado, su objetivo
    y, si lo trae, su ruido de Dryden.
    """
    kw = {"turbulence_noise": caso["turbulence_noise"]} if "turbulence_noise" in caso else {}
    return {"state": caso["state"], "target": caso["target"], "sim_reset_kw": kw}


def _copiar_info(info):
    info = dict(info)
    if "target" in info:
        # info["target"] es el propio dict self.target del entorno; se copia
        # para que el reset siguiente no lo altere (en SubprocVecEnv llega
        # serializado, es decir, copiado).
        info["target"] = dict(info["target"])
    return info


def evaluar_pid(cond, dryden, bucle, casos, entornos=ENTORNOS_C_EVAL):
    """Emula evaluate_model_on_set (rama use_pid) con `entornos` en paralelo."""
    from pyfly.pid_controller import PIDController

    envs = [crear_env(cond, dryden, use_pid=True) for _ in range(entornos)]
    pids = [PIDController(envs[0].simulator.dt) for _ in range(entornos)]
    pendientes = list(range(len(casos)))
    activo = [i < len(casos) for i in range(entornos)]
    caso_de = [None] * entornos
    en_curso = [False] * entornos
    hecho = [True] * entornos
    info = [None] * entornos
    pasos = [0] * len(casos)
    recompensas = [0] * len(casos)
    filas = []
    terminado = False
    while not terminado:
        for i in range(entornos):
            if not hecho[i] or not (pendientes or activo[i]):
                continue
            previo = caso_de[i]
            if pendientes:
                k = pendientes.pop(0)
                caso_de[i] = k
                en_curso[i] = True
                envs[i].reset(options=opciones_reset(casos[k]))
                t = casos[k]["target"]
                pids[i].reset()
                pids[i].set_reference(t["roll"], t["pitch"], t["Va"])
            else:
                activo[i] = False
            if info[i] is not None:
                filas.append(_aplanar_info(info[i], {
                    "caso": previo, "orden_llegada": len(filas), "pasos": pasos[previo],
                    "n_recompensas": recompensas[previo]}))
        if not pendientes:
            terminado = not any(activo)

        acciones = []
        for i in range(entornos):
            env = envs[i]
            if bucle == "c_eval":
                # [C-eval]: pid.set_reference(info[i]["target"]) antes de cada accion.
                if info[i] is not None and "target" in info[i]:
                    t = info[i]["target"]
                    pids[i].set_reference(t["roll"], t["pitch"], t["Va"])
            else:
                t = env.target
                pids[i].set_reference(t["roll"], t["pitch"], t["Va"])
            s = env.simulator.state
            omega = env.simulator.get_states_vector(["omega_p", "omega_q", "omega_r"])
            acciones.append(pids[i].get_action(s["roll"].value, s["pitch"].value,
                                               s["Va"].value, omega))

        for i in range(entornos):
            _, _, term, trunc, inf = envs[i].step(acciones[i])
            k = caso_de[i]
            recompensas[k] += 1          # [C-eval] anade recompensas tambien tras el ultimo caso
            if en_curso[i]:
                pasos[k] += 1
            hecho[i] = term or trunc
            info[i] = _copiar_info(inf)
            if hecho[i]:
                en_curso[i] = False
                envs[i].reset()           # auto-reset de SubprocVecEnv; el caso siguiente lo sobrescribe
    return filas


def evaluar_ppo(cond, dryden, bucle, casos, carpeta_modelo):
    """Agente PPO con el bucle de [C-eval]; cada episodio es independiente."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from .env import config_de_modelo

    carpeta = Path(carpeta_modelo)
    base = crear_env(cond, dryden, use_pid=False, config_path=config_de_modelo(carpeta))
    venv = VecNormalize.load(str(carpeta / "vecnormalize.pkl"), DummyVecEnv([lambda: base]))
    venv.training = False
    venv.norm_reward = False
    modelo = PPO.load(str(carpeta / "modelo.zip"), device="cpu")

    filas = []
    for k, caso in enumerate(casos):
        obs_crudo, _ = base.reset(options=opciones_reset(caso))
        if bucle == "c_eval":
            # [C-eval]: obs[i] = test_env.env_method("reset", ...)[0], sin normalizar.
            obs = np.asarray([obs_crudo])
        else:
            obs = venv.normalize_obs(np.asarray([obs_crudo]))
        term = trunc = False
        pasos = 0
        while not (term or trunc):
            accion, _ = modelo.predict(obs, deterministic=True)
            obs_crudo, _, term, trunc, info = base.step(accion[0])
            obs = venv.normalize_obs(np.asarray([obs_crudo]))
            pasos += 1
        filas.append(_aplanar_info(info, {"caso": k, "orden_llegada": np.nan, "pasos": pasos,
                                          "n_recompensas": pasos}))
    return filas


def _commit_gym():
    try:
        return subprocess.run(["git", "-C", str(_dir_ejemplos().parents[1]), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def main():
    """
    Linea de comandos: escribe en --salida un CSV por condicion y la
    procedencia (commit de fixed-wing-gym y SHA-256 de los conjuntos).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--controlador", choices=["pid", "ppo"], required=True)
    ap.add_argument("--modelo", help="carpeta modelos/<nombre> si --controlador ppo")
    ap.add_argument("--condiciones", nargs="+", default=list(CONDICIONES), choices=CONDICIONES)
    ap.add_argument("--dryden", choices=["original", "corregido"], default="original")
    ap.add_argument("--bucle", choices=["c_eval", "correcto"], default="c_eval")
    ap.add_argument("--salida", type=Path, default=Path("datos/replica"))
    args = ap.parse_args()
    if args.controlador == "ppo" and not args.modelo:
        ap.error("--modelo es obligatorio con --controlador ppo")

    etiqueta = "pid" if args.controlador == "pid" else Path(args.modelo).name
    args.salida.mkdir(parents=True, exist_ok=True)
    procedencia = {"commit_fixed_wing_gym": _commit_gym(), "entornos_c_eval": ENTORNOS_C_EVAL,
                   "rho": RHO_PAPER, "conjuntos": {}}
    for cond in args.condiciones:
        if cond == "none" and args.dryden == "corregido":
            print(f"  {cond}: sin turbulencia, el Dryden no interviene; se omite la pasada corregida")
            continue
        casos = cargar_conjunto(cond)
        procedencia["conjuntos"][cond] = sha256(ruta_conjunto(cond))
        if args.controlador == "pid":
            filas = evaluar_pid(cond, args.dryden, args.bucle, casos)
        else:
            filas = evaluar_ppo(cond, args.dryden, args.bucle, casos, args.modelo)
        df = pd.DataFrame(filas)
        df.insert(0, "bucle", args.bucle)
        df.insert(0, "dryden", args.dryden)
        df.insert(0, "condicion", cond)
        df.insert(0, "controlador", etiqueta)
        df.to_csv(args.salida / f"replica_{etiqueta}_{cond}_{args.dryden}_{args.bucle}.csv", index=False)
        print(f"  {etiqueta:32s} {cond:9s} {args.dryden:10s} {args.bucle:9s} "
              f"exito(todos)={100 * df['success_all'].astype(bool).mean():5.1f}%  n={len(df)}")
    (args.salida / f"procedencia_{etiqueta}_{args.dryden}_{args.bucle}.json").write_text(
        json.dumps(procedencia, indent=2) + "\n")


if __name__ == "__main__":
    main()
