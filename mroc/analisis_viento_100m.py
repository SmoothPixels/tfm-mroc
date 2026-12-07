"""
Sensibilidad al viento medio a la altura de vuelo (memoria, 5.7).
Compara, caso a caso, la evaluacion de los tres
escenarios del MROC (viento medio a 10 m) con la de scenarios_100m/ (el mismo
viento llevado a 100 m, x1.427; W_20 sin cambios), hecha con
scripts/evaluar_viento_100m.sh.

    python -m mroc.analisis_viento_100m
"""
import glob

import pandas as pd

ESC = ["mroc_tipico", "mroc_severo", "mroc_extremo"]
COLS = ["success_all", "control_variation_all", "total_error_roll",
        "total_error_pitch", "total_error_Va"]


def main():
    n = pd.concat(pd.read_csv(f) for f in glob.glob("datos/viento_100m/eval_*_casos.csv"))
    n["escenario"] = n.escenario.str.replace("_100m", "")
    o = pd.concat(pd.read_csv(f) for f in glob.glob("datos/eval_*_casos.csv"))
    o = o[o.escenario.isin(ESC) & o.controlador.isin(n.controlador.unique())]
    k = ["controlador", "escenario", "caso"]
    m = o.set_index(k)[COLS].join(n.set_index(k)[COLS], rsuffix="_100m", how="inner")
    print(f"controladores: {n.controlador.nunique()}, pares caso a caso: {len(m)}")
    print(f"exito distinto en {(m.success_all != m.success_all_100m).sum()} pares")
    for c in COLS[1:]:
        d = (m[c] - m[c + "_100m"]).abs()
        print(f"max |diferencia| {c}: {d.max():.2e} ({100 * (d / m[c].abs()).max():.2f} % relativa)")
    velocidades()


def velocidades(pasos=50):
    """El viento se aplica: cambia la velocidad respecto al suelo, no la del aire."""
    import numpy as np

    from .escenarios import crear_env
    from .evaluar import SEMILLA_EVALUACION, _config_gym
    for d, n in (("scenarios", "mroc_extremo"), ("scenarios_100m", "mroc_extremo_100m")):
        env = crear_env(n, _config_gym(), directorio=d)
        env.reset(seed=SEMILLA_EVALUACION)
        for _ in range(pasos):
            env.step(np.zeros(env.action_space.shape))
        st = env.unwrapped.simulator.state
        print(f"{n}: Va {st['Va'].value:.3f} m/s, u respecto al suelo {st['velocity_u'].value:.3f} m/s")


if __name__ == "__main__":
    main()
