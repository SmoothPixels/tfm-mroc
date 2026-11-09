"""
Tabla descriptiva de la evaluacion con los casos con viento de los autores
(REFERENCIAS_PROTOCOLO.md 9, punto 15; VERIFICACION.md 40).

    python -m mroc.analisis_casos_autores --datos datos/casos_autores/ --salida datos/casos_autores/

Lee los eval_*_casos.csv de mroc/evaluar_casos_autores.py y escribe
tabla.csv: por tipo de agente (y el PID) y condicion, el exito total y por
variable y la variacion de control, con media, minimo y maximo sobre las
semillas; el exito en los casos que arrancan con alfa y beta dentro de la
Tabla I de [P] (±26 grados) y fuera; y, como referencia, el exito de los
autores en su repositorio ([C-res]: PID, RL_MLP y RL_CNN) y en la Tabla III.
Sin contrastes ni Holm: no entra en F1-F4.

Como el analisis principal (plan 11), exige el PID y los 60 agentes, cada uno
con sus 300 casos, o su fallo declarado (modelos/<nombre>/FALLO), que cuenta
con 0 % de exito; con --parcial usa los que haya, para revisar una tanda.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .analisis_replica import TABLA_III, cargar_autores
from .analisis_resultados import agente_de, agentes_esperados, fallos_declarados

VARIABLES = ("all", "roll", "pitch", "Va")


def cargar(carpeta):
    """Une los eval_*_casos.csv; una fila por (controlador, condicion, caso)."""
    rutas = sorted(Path(carpeta).glob("eval_*_casos.csv"))
    if not rutas:
        raise SystemExit(f"No hay eval_*_casos.csv en {carpeta}")
    df = pd.concat([pd.read_csv(r) for r in rutas], ignore_index=True)
    for v in VARIABLES:
        df[f"success_{v}"] = df[f"success_{v}"].astype(bool)
    return df


def completar(df, fallos, parcial=False):
    """
    Plan 11: sin --parcial, el PID y los 60 agentes, cada uno con los mismos
    casos que el PID; los que tienen fallo declarado entran con 0 % de exito
    y sin variacion de control.
    """
    if "PID" not in set(df.controlador):
        raise SystemExit("Falta el PID")
    base = df[df.controlador == "PID"][["condicion", "caso", "alfa0_deg", "beta0_deg", "fuera_tabla_I"]]
    casos = set(map(tuple, base[["condicion", "caso"]].to_numpy()))
    incompletos = [c for c, g in df.groupby("controlador")
                   if set(map(tuple, g[["condicion", "caso"]].to_numpy())) != casos
                   or g.duplicated(["condicion", "caso"]).any()]
    if incompletos:
        raise SystemExit(f"No tienen los mismos casos que el PID: {incompletos}")
    presentes = set(df.controlador)
    if not parcial:
        faltan = sorted(set(agentes_esperados()) - presentes - set(fallos))
        if faltan:
            raise SystemExit(f"{len(faltan)} agentes sin evaluar ni fallo declarado: {faltan[:6]}")
    relleno = [base.assign(controlador=a, **{f"success_{v}": False for v in VARIABLES},
                           control_variation_all=np.nan)
               for a in fallos if a not in presentes]
    return pd.concat([df, *relleno], ignore_index=True) if relleno else df


def por_controlador(df):
    """Exito (%) y variacion de control (solo con exito, [P] IV.D) por controlador y condicion."""
    filas = []
    for (ctrl, cond), g in df.groupby(["controlador", "condicion"]):
        fila = {"controlador": ctrl, "condicion": cond,
                "agente": "PID" if ctrl == "PID" else agente_de(ctrl)}
        for v in VARIABLES:
            fila[f"exito_{v}_pct"] = 100 * g[f"success_{v}"].mean()
        fila["variacion_control"] = g.loc[g.success_all, "control_variation_all"].mean()
        for nombre, sel in (("dentro", ~g.fuera_tabla_I.astype(bool)), ("fuera", g.fuera_tabla_I.astype(bool))):
            fila[f"exito_{nombre}_tabla_I_pct"] = 100 * g.loc[sel, "success_all"].mean() if sel.any() else np.nan
        filas.append(fila)
    return pd.DataFrame(filas)


def referencias():
    """Exito de los autores por condicion: [C-res] (su repositorio) y [P] Tabla III."""
    filas = []
    for cond in ("light", "moderate", "severe"):
        fila = {"condicion": cond}
        for ctrl in ("PID", "RL_MLP", "RL_CNN"):
            fila[f"c_res_{ctrl.lower()}_pct"] = 100 * float(np.mean(np.asarray(
                cargar_autores(ctrl, cond)["success"]["all"], float)))
        fila["tabla_iii_pid_pct"] = TABLA_III[(cond, "PID")][3]
        fila["tabla_iii_rl_pct"] = TABLA_III[(cond, "RL")][3]
        filas.append(fila)
    return pd.DataFrame(filas)


def tabla(df):
    """Media, minimo y maximo sobre las semillas por tipo de agente y condicion, con las referencias."""
    pc = por_controlador(df)
    metricas = [c for c in pc.columns if c.endswith("_pct") or c == "variacion_control"]
    agg = pc.groupby(["agente", "condicion"])[metricas].agg(["mean", "min", "max"])
    agg.columns = [f"{c}_{e}" for c, e in agg.columns]
    agg.insert(0, "n_semillas", pc.groupby(["agente", "condicion"]).size())
    n = (df[df.controlador == "PID"].groupby("condicion").fuera_tabla_I
         .agg(n_casos_fuera_tabla_I="sum").astype(int).reset_index())
    out = agg.reset_index().merge(n, on="condicion").merge(referencias(), on="condicion")
    orden = {"PID": 0}
    return out.sort_values(["condicion", "agente"], key=lambda s: s.map(orden).fillna(1) if s.name == "agente" else s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, default=Path("datos/casos_autores"))
    ap.add_argument("--salida", type=Path, default=Path("datos/casos_autores"))
    ap.add_argument("--modelos", type=Path, default=Path("modelos"),
                    help="carpeta de los agentes, donde se buscan los fallos declarados (FALLO)")
    ap.add_argument("--parcial", action="store_true",
                    help="usar los agentes evaluados que haya (revision de una tanda); no es el resultado final")
    args = ap.parse_args()

    fallos = fallos_declarados(args.modelos)
    df = completar(cargar(args.datos), fallos, args.parcial)
    t = tabla(df)
    args.salida.mkdir(parents=True, exist_ok=True)
    t.round(3).to_csv(args.salida / ("tabla_parcial.csv" if args.parcial else "tabla.csv"), index=False)
    cols = ["condicion", "agente", "n_semillas", "exito_all_pct_mean", "exito_all_pct_min", "exito_all_pct_max",
            "exito_dentro_tabla_I_pct_mean", "exito_fuera_tabla_I_pct_mean", "c_res_pid_pct", "tabla_iii_rl_pct"]
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(t[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
