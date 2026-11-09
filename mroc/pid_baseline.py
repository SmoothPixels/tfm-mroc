"""
Linea base PID sobre los escenarios del MROC.

    python -m mroc.pid_baseline --episodios 20 --salida datos/

Reproduce el controlador PID que PyFly ya trae sintonizado para el Skywalker
X8 y lo evalua sobre cada escenario con las metricas del diseno experimental.

ORDEN
-----
La linea base fija las metricas y el protocolo de evaluacion antes de
entrenar: si la metrica se define despues de ver los resultados del RL, la
comparacion esta viciada.

METRICAS
--------
1. MSE de actitud: error cuadratico medio de alabeo y cabeceo frente a la
   referencia, en grados^2.
2. Deflexion acumulada: proxy del desgaste de actuadores. Se reportan dos
   variantes porque miden cosas distintas:
     - `deflexion_integral`: integral de |delta| en el tiempo. Mide cuanto
       tiempo pasa la superficie desviada.
     - `variacion_total`: suma de |cambio| entre pasos consecutivos. Mide
       cuanto se mueve la superficie, que es lo que desgasta el servo.
   La segunda es la que se espera que penalice al RL frente al PID.
3. Tasa de convergencia: fraccion de episodios en que el error de actitud se
   mantiene por debajo del umbral durante una ventana sostenida.

El PID actua en unidades fisicas, asi que el entorno se construye con
`scale_space: False`, igual que en el ejemplo canonico de fixed-wing-gym.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# NOTA: este script mide metricas propias (MSE de actitud, variacion total).
# La linea base comparable con el paper la produce mroc/evaluar.py con el
# protocolo exacto de Bøhn et al. (2019) IV.D. Ver VERIFICACION.md 6.5.
#
# Umbral y ventana tomados de Bøhn et al. (2019) IV.D: "The bound was chosen
# to be +-5 degrees for the roll and pitch angles ... for at least 100
# consecutive time steps". Aqui se aplican a la norma del error de actitud,
# no a cada variable por separado como en el paper: decision propia,
# declarada, que hace este criterio distinto (y no comparable) al de [P].
UMBRAL_CONVERGENCIA_DEG = 5.0

# Ventana sostenida, en pasos. A dt=0.01 s ([P] IV.C, 100 Hz) son 1.0 s.
VENTANA_CONVERGENCIA_PASOS = 100


def _env_para_pid(nombre_escenario, steps_max, directorio="scenarios"):
    """Entorno del escenario con la accion en unidades fisicas."""
    from .env import CONFIG_ENTORNO
    from .escenarios import crear_env

    return crear_env(
        nombre_escenario, str(CONFIG_ENTORNO), directorio=directorio,
        config_kw={"steps_max": steps_max,
                   "action": {"scale_space": False}},
    )


def _convergio(err_deg, umbral=UMBRAL_CONVERGENCIA_DEG,
               ventana=VENTANA_CONVERGENCIA_PASOS):
    """
    True si el error se mantuvo bajo el umbral durante `ventana` pasos
    consecutivos en algun momento del episodio.

    Se exige una racha sostenida, no un instante por debajo del umbral: cruzar la
    referencia oscilando no es converger.
    """
    dentro = (err_deg < umbral).astype(int)
    if len(dentro) < ventana:
        return False, np.nan
    # Suma deslizante de longitud `ventana`
    acum = np.concatenate([[0], np.cumsum(dentro)])
    rachas = acum[ventana:] - acum[:-ventana]
    idx = np.argmax(rachas == ventana)
    if rachas[idx] != ventana:
        return False, np.nan
    return True, int(idx + ventana)


def evaluar_episodio(env, pid, semilla):
    """Corre un episodio con el PID y devuelve las metricas."""
    env.reset(seed=int(semilla))
    pid.reset()

    err_roll, err_pitch, elevador, aleron = [], [], [], []

    terminado = truncado = False
    while not (terminado or truncado):
        pid.set_reference(env.target["roll"], env.target["pitch"],
                          env.target["Va"])
        phi = env.simulator.state["roll"].value
        theta = env.simulator.state["pitch"].value
        Va = env.simulator.state["Va"].value
        omega = env.simulator.get_states_vector(
            ["omega_p", "omega_q", "omega_r"])

        accion = pid.get_action(phi, theta, Va, omega)
        _, _, terminado, truncado, info = env.step(accion)

        err_roll.append(np.degrees(phi - env.target["roll"]))
        err_pitch.append(np.degrees(theta - env.target["pitch"]))
        elevador.append(accion[0])
        aleron.append(accion[1])

    err_roll = np.asarray(err_roll)
    err_pitch = np.asarray(err_pitch)
    elevador = np.degrees(np.asarray(elevador))
    aleron = np.degrees(np.asarray(aleron))

    err_total = np.sqrt(err_roll ** 2 + err_pitch ** 2)
    convergio, paso = _convergio(err_total)
    dt = env.simulator.dt

    return {
        "semilla": int(semilla),
        "pasos": len(err_roll),
        "mse_roll_deg2": float(np.mean(err_roll ** 2)),
        "mse_pitch_deg2": float(np.mean(err_pitch ** 2)),
        "mse_actitud_deg2": float(np.mean(err_roll ** 2 + err_pitch ** 2)),
        "deflexion_integral_elevador_deg_s": float(np.sum(np.abs(elevador)) * dt),
        "deflexion_integral_aleron_deg_s": float(np.sum(np.abs(aleron)) * dt),
        "variacion_total_elevador_deg": float(np.sum(np.abs(np.diff(elevador)))),
        "variacion_total_aleron_deg": float(np.sum(np.abs(np.diff(aleron)))),
        "convergio": bool(convergio),
        "paso_convergencia": paso,
        "terminacion": info.get("termination"),
    }


def evaluar_escenario(nombre, episodios, steps_max, directorio="scenarios"):
    """
    Una fila de metricas por episodio del PID de PyFly en el escenario, con
    semillas 0 a episodios - 1.
    """
    from pyfly.pid_controller import PIDController

    env = _env_para_pid(nombre, steps_max, directorio)
    pid = PIDController(env.simulator.dt)

    filas = []
    for s in range(episodios):
        r = evaluar_episodio(env, pid, s)
        r["escenario"] = nombre
        filas.append(r)
    return pd.DataFrame(filas)


def main():
    """
    Linea de comandos: escribe en --salida pid_baseline_episodios.csv y el
    resumen por escenario, pid_baseline.csv.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodios", type=int, default=20,
                    help="episodios por escenario, con semillas 0..n-1")
    ap.add_argument("--steps-max", type=int, default=1000,
                    help="pasos por episodio (1000 = 10 s a dt=0.01)")
    ap.add_argument("--escenarios", nargs="*", default=None,
                    help="por defecto, todos los generados")
    ap.add_argument("--directorio", default="scenarios")
    ap.add_argument("--salida", type=Path, default=Path("datos"))
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    nombres = args.escenarios or sorted(
        p.stem for p in Path(args.directorio).glob("*.json"))
    if not nombres:
        raise SystemExit("No hay escenarios. Corre: python -m mroc.escenarios")

    print(f"Linea base PID: {len(nombres)} escenarios x {args.episodios} "
          f"episodios de {args.steps_max} pasos\n")

    todo = []
    for n in nombres:
        df = evaluar_escenario(n, args.episodios, args.steps_max,
                               args.directorio)
        todo.append(df)
        print(f"  {n:20s} MSE={df['mse_actitud_deg2'].mean():8.2f} deg^2  "
              f"convergencia={100*df['convergio'].mean():5.1f}%")

    crudo = pd.concat(todo, ignore_index=True)
    crudo.to_csv(args.salida / "pid_baseline_episodios.csv", index=False)

    agg = crudo.groupby("escenario").agg(
        n=("semilla", "count"),
        mse_actitud_deg2=("mse_actitud_deg2", "mean"),
        mse_roll_deg2=("mse_roll_deg2", "mean"),
        mse_pitch_deg2=("mse_pitch_deg2", "mean"),
        variacion_total_elevador_deg=("variacion_total_elevador_deg", "mean"),
        variacion_total_aleron_deg=("variacion_total_aleron_deg", "mean"),
        tasa_convergencia=("convergio", "mean"),
    ).round(3)
    agg.to_csv(args.salida / "pid_baseline.csv")

    print("\n=== resumen por escenario ===")
    print(agg.to_string())
    print(f"\nEscrito en {args.salida}/pid_baseline.csv y "
          f"{args.salida}/pid_baseline_episodios.csv")


if __name__ == "__main__":
    main()
