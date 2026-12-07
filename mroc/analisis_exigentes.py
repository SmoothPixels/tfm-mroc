"""
Evaluacion descriptiva con referencias exigentes (memoria, 5.8).
Resume datos/exigentes/eval_*_casos.csv, que
escribe scripts/evaluar_exigentes.sh con los casos de mroc/casos_exigentes.py.

    python -m mroc.analisis_exigentes
"""
import glob
import re

import pandas as pd


def main():
    d = pd.concat(pd.read_csv(f) for f in glob.glob("datos/exigentes/eval_*_casos.csv"))
    d["tipo"] = d.controlador.map(lambda c: "PID" if c == "PID" else re.sub(r"_s\d+$", "", c))
    a = d.groupby(["escenario", "tipo", "controlador"]).agg(
        exito=("success_all", "mean"), alabeo=("success_roll", "mean"),
        cabeceo=("success_pitch", "mean"), velocidad=("success_Va", "mean"),
        vc=("control_variation_all", "mean")).reset_index()
    t = a.groupby(["escenario", "tipo"]).agg(
        exito=("exito", "mean"), de=("exito", "std"), minimo=("exito", "min"), maximo=("exito", "max"),
        alabeo=("alabeo", "mean"), cabeceo=("cabeceo", "mean"), velocidad=("velocidad", "mean"), vc=("vc", "mean"))
    pct = ["exito", "de", "minimo", "maximo", "alabeo", "cabeceo", "velocidad"]
    t[pct] *= 100
    print(t.round(2).to_string())
    pid = a[a.tipo == "PID"].set_index("escenario").exito
    for e in pid.index:
        ag = a[(a.tipo != "PID") & (a.escenario == e)]
        print(f"{e}: {int((ag.exito > pid[e]).sum())} de {len(ag)} agentes por encima del PID")


if __name__ == "__main__":
    main()
