"""
Evaluacion de controladores (PID y PPO) con el protocolo de Bøhn et al.
(2019) seccion IV.D, sobre el conjunto de prueba fijo del paper.

    python -m mroc.evaluar --controlador pid --escenarios sin_turbulencia mroc_severo
    python -m mroc.evaluar --controlador ppo --modelo modelos/ppo_mroc_severo --escenarios ...

Las fuentes de los valores estan en REFERENCIAS_PROTOCOLO.md (seccion 5).

Protocolo, tal como lo implementa [C-eval] evaluate_model_on_set():
  - conjunto de prueba: los 100 pares (estado inicial, objetivo) de [C-test]
    (`datos/test_set_wind_none_step20-20-3.npy`), los mismos para todos los
    controladores y escenarios. [P] IV.D: "100 sets of initial conditions
    and target setpoints".
  - episodio maximo 1500 pasos = 15 s. [P] IV.D; [C-eval] steps_max 1500.
  - exito: las tres variables dentro de banda (+-5 deg roll y pitch,
    +-2 m/s Va) durante 100 pasos consecutivos. [P] IV.D; [C-eval] bound
    5/5/2, success_streak_req 100, success_streak_fraction 1.
  - el episodio termina al lograr el exito. [C-eval] on_success "done".
  - semilla: reset(seed = semilla_base + indice del caso) en cada caso, igual
    para todos los controladores y escenarios, de modo que los dos miembros
    de cada par (controlador A, controlador B, mismo caso) ven la misma
    realizacion de Dryden y la misma direccion del viento medio. DECISION
    PROPIA (23 sep 2026), registrada en REFERENCIAS_PROTOCOLO.md seccion 5:
    [C-eval] consigue el mismo efecto guardando el ruido de Dryden en cada
    caso de sus conjuntos con turbulencia (turbulence_noise, commit cd691e1
    de fixed-wing-gym); los casos de wind_none no lo traen, asi que aqui se
    siembra por caso. La version anterior de este script no sembraba y el PID
    no era reproducible en los escenarios con turbulencia (VERIFICACION.md 13).
  - viento medio: el del escenario, horizontal y con direccion sorteada por
    caso (MROCFixedWingEnv._viento_medio_horizontal). Los casos de wind_none
    traen wind_n/e/d = 0 en el estado, y con ellos el viento medio no se
    aplicaba (VERIFICACION.md 14); se quitan esas tres claves antes del reset
    (_estado_del_caso). Opcion (a) de la seccion 14, decision propia del
    23 sep 2026 (VERIFICACION.md 18). [P] IV.D: "a steady wind component,
    with randomized orientation".
  - metricas: las calcula el propio entorno al terminar ([C-env]
    get_metric), no se reimplementan. Tiempo de subida, establecimiento,
    sobreoscilacion y variacion de control solo cuentan en episodios
    exitosos: [P] IV.D "only measured when the episode is counted as a
    success".

Salida: un CSV con una fila por (controlador, escenario, indice de prueba)
y un resumen agregado comparable a la Tabla III de [P].
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# [P] IV.D y [C-eval] evaluate_model_on_set(): config_kw de evaluacion.
STEPS_MAX_EVALUACION = 1500
CONFIG_EVALUACION = {
    "steps_max": STEPS_MAX_EVALUACION,
    "target": {
        "on_success": "done",
        "success_streak_fraction": 1,
        "success_streak_req": 100,
        # indices 0, 1, 2 = roll, pitch, Va en fixed_wing_config.json
        "states": {0: {"bound": 5}, 1: {"bound": 5}, 2: {"bound": 2}},
    },
}

# Relativa al repositorio, no a la carpeta desde la que se ejecuta.
RUTA_TEST_SET = Path(__file__).resolve().parents[1] / "datos" / "test_set_wind_none_step20-20-3.npy"

# Semilla base de la evaluacion. La semilla efectiva del caso i es
# SEMILLA_EVALUACION + i (10000..10099), identica para todos los controladores
# y escenarios: numeros aleatorios comunes, que es lo que hace emparejados los
# contrastes de mroc/analisis_resultados.py tambien en la turbulencia. La base
# 10000 es disjunta de las semillas de los simuladores de entrenamiento (1000 s
# + 100 r, como mucho 9528: entrenar_ppo.semilla_de_actor), para que ningun episodio de prueba comparta realizacion de
# turbulencia con uno de entrenamiento. Solo afecta a la evaluacion: los
# modelos entrenados no cambian.
# Cadena: MROCFixedWingEnv.reset -> FixedWingAircraft.seed -> PyFly.seed ->
# Wind.seed -> DrydenGustModel.seed. Decision propia; REFERENCIAS_PROTOCOLO.md
# seccion 5 y VERIFICACION.md seccion 13.
SEMILLA_EVALUACION = 10_000

# Metricas que [C-eval] recoge por defecto, mas las que el entorno ya calcula
# y que tambien se reportan.
METRICAS_PAPER = ("success", "control_variation", "rise_time", "overshoot",
                  "settling_time")
METRICAS_EXTRA = ("total_error", "end_error", "success_time_frac")


def _config_gym():
    """Configuracion del entorno para el PID: la del reentrenamiento (config/)."""
    from .env import CONFIG_ENTORNO
    return str(CONFIG_ENTORNO)


def cargar_test_set(ruta=RUTA_TEST_SET):
    """Los 100 casos (estado inicial, objetivo) de [C-test]."""
    escenarios = list(np.load(ruta, allow_pickle=True))
    assert len(escenarios) == 100, f"[C-test] debe tener 100 casos, tiene {len(escenarios)}"
    return escenarios


def _env_evaluacion(escenario, directorio, use_pid, config_path=None):
    """
    Entorno de evaluacion del escenario. `config_path`: la configuracion con
    que se entreno el agente (mroc.env.config_de_modelo); por defecto, la del
    reentrenamiento.
    """
    from .escenarios import crear_env

    config_kw = dict(CONFIG_EVALUACION)
    if use_pid:
        # [C-eval]: el PID actua en unidades fisicas.
        config_kw = {**config_kw, "action": {"scale_space": False}}
    return crear_env(escenario, str(config_path or _config_gym()), directorio=directorio,
                     config_kw=config_kw)


def _aplanar_info(info, fila):
    """Vuelca las metricas del entorno (dicts por estado) en columnas."""
    for m in METRICAS_PAPER + METRICAS_EXTRA:
        v = info.get(m)
        if isinstance(v, dict):
            for k, x in v.items():
                fila[f"{m}_{k}"] = x
        elif v is not None:
            fila[m] = v
    fila["terminacion"] = info.get("termination")
    return fila


def _estado_del_caso(caso):
    """Estado inicial del caso sin el viento, para que se aplique el del escenario."""
    return {k: v for k, v in caso["state"].items()
            if k not in ("wind_n", "wind_e", "wind_d")}


def evaluar_pid(escenario, casos, directorio, semilla=SEMILLA_EVALUACION):
    """
    PID de PyFly sobre el conjunto de prueba. Sigue el bucle de [C-env]
    __main__ (fixed_wing.py, linea 1294): la referencia se actualiza en cada
    paso con el objetivo vigente del entorno, porque el de Va es de clase
    "compensate" y cambia durante el episodio; [C-eval] hace lo mismo
    (evaluate_controller.py, lineas 146-149). Accion desde roll/pitch/Va/omega
    del simulador. Hasta el 24 sep 2026 la referencia se fijaba una sola vez
    al empezar y el PID perseguia un objetivo de Va desfasado
    (VERIFICACION.md 15). PPO no tiene ese problema: el objetivo esta en su
    observacion.
    """
    from pyfly.pid_controller import PIDController

    env = _env_evaluacion(escenario, directorio, use_pid=True)
    pid = PIDController(env.simulator.dt)
    filas = []
    for i, caso in enumerate(casos):
        env.reset(seed=semilla + i,
                  options={"state": _estado_del_caso(caso), "target": caso["target"]})
        pid.reset()
        term = trunc = False
        pasos = 0
        while not (term or trunc):
            pid.set_reference(env.target["roll"], env.target["pitch"],
                              env.target["Va"])
            phi = env.simulator.state["roll"].value
            theta = env.simulator.state["pitch"].value
            Va = env.simulator.state["Va"].value
            omega = env.simulator.get_states_vector(
                ["omega_p", "omega_q", "omega_r"])
            _, _, term, trunc, info = env.step(
                pid.get_action(phi, theta, Va, omega))
            pasos += 1
        filas.append(_aplanar_info(info, {
            "controlador": "PID", "escenario": escenario, "caso": i,
            "semilla_eval": semilla + i, "pasos": pasos}))
    return filas


def evaluar_ppo(escenario, casos, directorio, carpeta_modelo,
                semilla=SEMILLA_EVALUACION):
    """
    Agente PPO con sus estadisticas de VecNormalize congeladas.
    SB3 2.9.0, guia Examples, "PyBullet: Normalizing input features"
    (docs/guide/examples.md, lineas 440-443): al evaluar, `training = False`
    ("do not update them at test time") y `norm_reward = False`. Es lo que
    hace [C-eval] con `test_env.training = False` y copiando obs_rms del
    modelo.
    """
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    # Un hilo por proceso: la evaluacion se lanza en paralelo, un proceso por
    # agente (scripts/evaluar_tanda.sh), y con los 24 hilos por defecto de
    # torch los procesos se estorban. Ademas fija el resultado frente al
    # numero de hilos de la maquina. Como entrenar_ppo.py y replica_paper.sh.
    torch.set_num_threads(1)

    from .env import config_de_modelo

    carpeta = Path(carpeta_modelo)
    # [C-eval] evalua cada modelo con la configuracion guardada junto a el
    # (evaluate_controller.py, linea 209): la observacion debe ser la misma
    # con que se entreno.
    base = _env_evaluacion(escenario, directorio, use_pid=False,
                           config_path=config_de_modelo(carpeta))
    venv = DummyVecEnv([lambda: base])
    venv = VecNormalize.load(str(carpeta / "vecnormalize.pkl"), venv)
    venv.training = False
    venv.norm_reward = False
    modelo = PPO.load(str(carpeta / "modelo.zip"), device="cpu")

    filas = []
    for i, caso in enumerate(casos):
        # reset con estado/objetivo fijos y semilla por caso: se hace sobre
        # el entorno base y se normaliza la observacion con las estadisticas
        # congeladas.
        obs_crudo, _ = base.reset(
            seed=semilla + i,
            options={"state": _estado_del_caso(caso), "target": caso["target"]})
        obs = venv.normalize_obs(np.asarray([obs_crudo]))
        term = trunc = False
        pasos = 0
        while not (term or trunc):
            # [P] IV.A: en evaluacion se usa la media de la distribucion.
            accion, _ = modelo.predict(obs, deterministic=True)
            obs_crudo, _, term, trunc, info = base.step(accion[0])
            obs = venv.normalize_obs(np.asarray([obs_crudo]))
            pasos += 1
        filas.append(_aplanar_info(info, {
            "controlador": carpeta.name, "escenario": escenario, "caso": i,
            "semilla_eval": semilla + i, "pasos": pasos}))
    return filas


def resumen_tabla_iii(df):
    """
    Agregado comparable a la Tabla III de [P]: exito por variable y total en
    porcentaje; el resto de metricas promediadas SOLO sobre episodios
    exitosos ([P] IV.D).
    """
    filas = []
    for (ctrl, esc), g in df.groupby(["controlador", "escenario"]):
        ok = g["success_all"].astype(bool)
        fila = {
            "controlador": ctrl, "escenario": esc, "n": len(g),
            "exito_roll_pct": 100 * g["success_roll"].mean(),
            "exito_pitch_pct": 100 * g["success_pitch"].mean(),
            "exito_Va_pct": 100 * g["success_Va"].mean(),
            "exito_todos_pct": 100 * ok.mean(),
        }
        e = g[ok]
        dt = 0.01  # [P] IV.C, 100 Hz
        for var in ["roll", "pitch", "Va"]:
            fila[f"rise_time_{var}_s"] = e[f"rise_time_{var}"].mean() * dt
            fila[f"settling_time_{var}_s"] = e[f"settling_time_{var}"].mean() * dt
            fila[f"overshoot_{var}_pct"] = 100 * e[f"overshoot_{var}"].mean()
        fila["control_variation_s-1"] = e["control_variation_all"].mean()
        filas.append(fila)
    return pd.DataFrame(filas).round(3)


def main():
    """
    Linea de comandos: evalua un controlador en los escenarios pedidos y
    escribe en --salida eval_<etiqueta>_casos.csv (una fila por escenario y
    caso) y eval_<etiqueta>_resumen.csv (formato Tabla III).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--controlador", choices=["pid", "ppo"], required=True)
    ap.add_argument("--modelo", help="carpeta modelos/<nombre> si --controlador ppo")
    ap.add_argument("--escenarios", nargs="+", required=True)
    ap.add_argument("--directorio-escenarios", default="scenarios")
    ap.add_argument("--test-set", type=Path, default=RUTA_TEST_SET)
    ap.add_argument("--salida", type=Path, default=Path("datos"))
    ap.add_argument("--n-casos", type=int, default=None,
                    help="limitar casos (solo para pruebas rapidas)")
    ap.add_argument("--semilla", type=int, default=SEMILLA_EVALUACION,
                    help="semilla base; la del caso i es semilla + i, igual "
                         "para todos los controladores y escenarios")
    args = ap.parse_args()
    if args.controlador == "ppo" and not args.modelo:
        ap.error("--modelo es obligatorio con --controlador ppo")

    casos = cargar_test_set(args.test_set)
    if args.n_casos:
        casos = casos[:args.n_casos]

    filas = []
    for esc in args.escenarios:
        if args.controlador == "pid":
            f = evaluar_pid(esc, casos, args.directorio_escenarios,
                            semilla=args.semilla)
        else:
            f = evaluar_ppo(esc, casos, args.directorio_escenarios, args.modelo,
                            semilla=args.semilla)
        filas.extend(f)
        ok = np.mean([x["success_all"] for x in f])
        print(f"  {args.controlador:4s} {esc:20s} exito(todos)={100*ok:5.1f}%  "
              f"n={len(f)}")

    df = pd.DataFrame(filas)
    etiqueta = args.controlador if args.controlador == "pid" else Path(args.modelo).name
    args.salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida / f"eval_{etiqueta}_casos.csv", index=False)
    res = resumen_tabla_iii(df)
    res.to_csv(args.salida / f"eval_{etiqueta}_resumen.csv", index=False)
    print("\n=== resumen (formato Tabla III de Bøhn et al.) ===")
    cols = ["controlador", "escenario", "exito_roll_pct", "exito_pitch_pct",
            "exito_Va_pct", "exito_todos_pct", "control_variation_s-1"]
    print(res[cols].to_string(index=False))


if __name__ == "__main__":
    main()
