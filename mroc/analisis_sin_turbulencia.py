"""
Fallos de los agentes PPO en el escenario sin turbulencia (memoria, 6.1).
Lee datos/eval_ppo_*_casos.csv.

    python -m mroc.analisis_sin_turbulencia

end_error es |media del error en los ultimos 50 pasos| (fixed-wing-gym,
get_metric): un valor estable fuera de la banda de 5 grados indica error
estacionario.
"""
import glob

import numpy as np
import pandas as pd


def main():
    df = pd.concat(pd.read_csv(f) for f in glob.glob("datos/eval_ppo_*_s*_casos.csv"))
    st = df[df.escenario == "sin_turbulencia"].set_index(["controlador", "caso"])
    fl = st[~st.success_all]
    solo_pitch = (~fl.success_pitch & fl.success_roll & fl.success_Va).mean()
    q = np.degrees(fl.end_error_pitch.quantile([.25, .5, .75])).round(1).tolist()
    print(f"fallos sin turbulencia: {len(fl)} de {len(st)} ({100 * len(fl) / len(st):.1f} %)")
    print(f"solo falla el cabeceo: {100 * solo_pitch:.0f} %; terminan por tiempo: "
          f"{100 * (fl.terminacion == 'steps').mean():.0f} %")
    print(f"error de cabeceo al final (grados), cuartiles 25/50/75: {q}")
    for e in ["generico_light", "mroc_tipico", "generico_moderate"]:
        o = df[df.escenario == e].set_index(["controlador", "caso"]).loc[fl.index]
        print(f"esos pares, exito en {e}: {100 * o.success_all.mean():.0f} %")


if __name__ == "__main__":
    main()
