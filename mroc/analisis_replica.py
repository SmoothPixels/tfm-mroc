"""
Compara la replica (mroc/replica_paper.py) con los resultados crudos de los
autores (examples/evaluations/eval_res_{PID,RL_MLP,RL_CNN}_{cond}.npy) y con
la Tabla III publicada de [P].

    python -m mroc.analisis_replica --replica datos/replica

Los resultados crudos guardan las metricas en el orden en que terminan los
episodios de sus entornos en paralelo; solo `rewards` va por caso
(VERIFICACION.md 15). Se reordenan simulando su bucle. El numero de entornos
se infiere de cada archivo: en un episodio exitoso, el tiempo de
establecimiento de "all" es su numero de pasos, porque el episodio termina en
cuanto se completa la racha (fixed_wing.py, get_metric "settling_time";
on_success "done").
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from .replica_paper import CONDICIONES, ruta_resultados_autores

METRICAS = ("success", "control_variation", "rise_time", "settling_time", "overshoot")
DT = 0.01  # [P] IV.C, 100 Hz

# [P] Tabla III, transcrita en REFERENCIAS_PROTOCOLO.md seccion 8.
TABLA_III = {
    ("none", "RL"): (100, 100, 100, 100, 0.517), ("none", "PID"): (100, 100, 98, 98, 0.199),
    ("light", "RL"): (100, 100, 100, 100, 0.748), ("light", "PID"): (100, 100, 99, 99, 0.457),
    ("moderate", "RL"): (100, 100, 98, 98, 0.913), ("moderate", "PID"): (100, 93, 90, 87, 0.781),
    ("severe", "RL"): (100, 100, 92, 92, 1.083), ("severe", "PID"): (99, 96, 87, 86, 1.117),
}

GENERALISTAS = {
    "regla del paper": ["ppo_sb3_sin_turbulencia", "ppo_sb3_sin_turbulencia_s1", "ppo_sb3_sin_turbulencia_s2"],
    "regla progresiva": ["ppo_sb3_prog_sin_turbulencia_s0", "ppo_sb3_prog_sin_turbulencia_s1",
                         "ppo_sb3_prog_sin_turbulencia_s2"],
}


def orden_de_llegada(duraciones, entornos):
    """Orden en que evaluate_model_on_set anade las metricas de cada caso."""
    cur, fin, nxt, orden, activos = {}, {}, 0, [], set()
    for i in range(min(entornos, len(duraciones))):
        cur[i], fin[i] = nxt, duraciones[nxt]
        nxt += 1
        activos.add(i)
    while activos:
        t = min(fin[i] for i in activos)
        for i in sorted(i for i in activos if fin[i] == t):
            orden.append(cur[i])
            if nxt < len(duraciones):
                cur[i], fin[i] = nxt, t + duraciones[nxt]
                nxt += 1
            else:
                activos.discard(i)
    return orden


def cargar_autores(controlador, cond):
    """Resultados crudos de los autores ([C-res]) de un controlador y una condicion."""
    return np.load(ruta_resultados_autores(controlador, cond), allow_pickle=True).item()


def inferir_entornos(res, e_max=16):
    """(entornos, casos que cuadran, casos comparables) con mejor ajuste."""
    duraciones = [len(r) for r in res["rewards"]]
    st = np.asarray(res["settling_time"]["all"], float)
    mejor = (None, -1, 0)
    for e in range(1, e_max + 1):
        o = orden_de_llegada(duraciones, e)
        por_caso = np.full(len(duraciones), np.nan)
        por_caso[o] = st
        ok = ~np.isnan(por_caso)
        n = int(np.sum(por_caso[ok] == np.asarray(duraciones)[ok]))
        if n > mejor[1]:
            mejor = (e, n, int(ok.sum()))
    return mejor


def autores_por_caso(res, entornos):
    """
    Resultados de los autores reordenados por caso, con `entornos` entornos
    en paralelo: una fila por caso con su orden de llegada, su numero de
    recompensas y una columna por metrica y variable.
    """
    duraciones = [len(r) for r in res["rewards"]]
    o = orden_de_llegada(duraciones, entornos)
    df = pd.DataFrame({"caso": np.arange(len(duraciones))})
    pos = np.empty(len(o), int)
    pos[o] = np.arange(len(o))
    df["orden_llegada"] = pos
    df["n_recompensas"] = duraciones
    for m in METRICAS:
        for var, valores in res[m].items():
            a = np.full(len(duraciones), np.nan)
            a[o] = np.asarray(valores, float)
            df[f"{m}_{var}"] = a
    return df


def resumen(df):
    """Agregado en el formato de la Tabla III: metricas continuas solo sobre exitos ([P] IV.D)."""
    ok = df["success_all"].astype(bool)
    e = df[ok]
    fila = {f"exito_{v}": 100 * df[f"success_{v}"].astype(bool).mean() for v in ("roll", "pitch", "Va", "all")}
    fila["var_control"] = e["control_variation_all"].mean()
    for m, escala in (("rise_time", DT), ("settling_time", DT), ("overshoot", 100)):
        for v in ("roll", "pitch", "Va"):
            fila[f"{m}_{v}"] = e[f"{m}_{v}"].mean() * escala
    fila["n"] = len(df)
    return fila


def identicos(a, b, col, tol):
    """Casos en que `col` coincide en `a` y `b` con tolerancia `tol` o es NaN en ambos."""
    x, y = a[col].to_numpy(float), b[col].to_numpy(float)
    ambos_nan = np.isnan(x) & np.isnan(y)
    iguales = np.abs(x - y) <= tol
    return int(np.sum(iguales | ambos_nan))


def mcnemar_exito(a, b):
    """
    Exito (%) de `a` y de `b` en los mismos casos, pares discordantes y p
    del McNemar exacto (1 si no hay discordantes).
    """
    sa, sb = a["success_all"].astype(bool).to_numpy(), b["success_all"].astype(bool).to_numpy()
    tabla = np.array([[np.sum(sa & sb), np.sum(sa & ~sb)], [np.sum(~sa & sb), np.sum(~sa & ~sb)]])
    disc = int(tabla[0, 1] + tabla[1, 0])
    p = mcnemar(tabla, exact=True).pvalue if disc else 1.0
    return 100 * sa.mean(), 100 * sb.mean(), disc, p


def main():
    """
    Linea de comandos: lee los replica_*.csv de --replica y escribe alli los
    entornos inferidos, la identidad del PID, el resumen en formato Tabla
    III, los McNemar de los generalistas y los efectos del Dryden y del
    bucle.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--replica", type=Path, default=Path("datos/replica"))
    args = ap.parse_args()

    de_la_replica = pd.concat([pd.read_csv(p) for p in sorted(args.replica.glob("replica_*.csv"))], ignore_index=True)
    def obtener(ctrl, cond, dry="original", buc="c_eval"):
        return de_la_replica[
            (de_la_replica.controlador == ctrl) & (de_la_replica.condicion == cond) & (de_la_replica.dryden == dry)
            & (de_la_replica.bucle == buc)].sort_values("caso").reset_index(drop=True)

    # 1. Orden de los resultados de los autores
    autores, entornos = {}, []
    for ctrl in ("PID", "RL_MLP", "RL_CNN"):
        for cond in CONDICIONES:
            res = cargar_autores(ctrl, cond)
            e, n, d = inferir_entornos(res)
            autores[(ctrl, cond)] = autores_por_caso(res, e)
            entornos.append({"controlador": ctrl, "condicion": cond, "entornos": e,
                             "casos_que_cuadran": n, "exitos_comparables": d})
    entornos = pd.DataFrame(entornos)
    entornos.to_csv(args.replica / "entornos_autores.csv", index=False)
    print("=== entornos en paralelo inferidos de cada archivo de los autores ===")
    print(entornos.to_string(index=False))

    # 2. PID: identidad con el de los autores. La prueba exacta es por posicion:
    # la lista original de los autores frente a la de la replica en orden de llegada,
    # sin reconstruir etiquetas de caso (las de sus seis ultimos episodios son
    # ambiguas porque su registro de recompensas viene inflado).
    filas = []
    for cond in CONDICIONES:
        m, a = obtener("pid", cond), autores[("PID", cond)]
        if m.empty:
            continue
        res = cargar_autores("PID", cond)
        pos = m.sort_values("orden_llegada")
        cv_pos = np.asarray(res["control_variation"]["all"], float)
        st_pos = np.asarray(res["settling_time"]["all"], float)
        filas.append({"condicion": cond, "n": len(m),
                      "por_posicion_var_control": int(np.sum(np.abs(pos.control_variation_all.to_numpy() - cv_pos) < 1e-4)),
                      "por_posicion_establecimiento": int(np.sum((pos.settling_time_all.to_numpy(float) == st_pos)
                                                                 | (np.isnan(pos.settling_time_all.to_numpy(float)) & np.isnan(st_pos)))),
                      "exito_todos": identicos(m, a, "success_all", 0),
                      "pasos": int(np.sum(m.pasos.to_numpy() == a.settling_time_all.fillna(-1).to_numpy())
                                   + np.sum(~m.success_all.astype(bool) & ~a.success_all.astype(bool))),
                      "var_control": identicos(m, a, "control_variation_all", 1e-4),
                      "establecimiento_todos": identicos(m, a, "settling_time_all", 0),
                      "subida_pitch": identicos(m, a, "rise_time_pitch", 0),
                      "sobreoscilacion_roll": identicos(m, a, "overshoot_roll", 1e-6),
                      "orden_llegada": int(np.sum(m.orden_llegada.to_numpy() == a.orden_llegada.to_numpy()))})
    pid_id = pd.DataFrame(filas)
    pid_id.to_csv(args.replica / "pid_identidad_autores.csv", index=False)
    print("\n=== PID: episodios identicos a los del PID de los autores (Dryden original, bucle c_eval) ===")
    print(pid_id.to_string(index=False))

    # 3. Agregados frente a los autores y la Tabla III
    agregados = []
    for cond in CONDICIONES:
        for etiqueta, df in (("PID replica", obtener("pid", cond)), ("PID autores", autores[("PID", cond)]),
                             ("RL_MLP autores", autores[("RL_MLP", cond)]),
                             ("RL_CNN autores", autores[("RL_CNN", cond)])):
            if not df.empty:
                agregados.append({"condicion": cond, "controlador": etiqueta, **resumen(df)})
        for regla, agentes in GENERALISTAS.items():
            for ag in agentes:
                df = obtener(ag, cond)
                if not df.empty:
                    agregados.append({"condicion": cond, "controlador": f"{ag}", "regla": regla, **resumen(df)})
        for ctrl in ("PID", "RL"):
            v = TABLA_III[(cond, ctrl)]
            agregados.append({"condicion": cond, "controlador": f"{ctrl} Tabla III",
                              "exito_roll": v[0], "exito_pitch": v[1], "exito_Va": v[2], "exito_all": v[3],
                              "var_control": v[4]})
    agregados = pd.DataFrame(agregados)
    agregados.round(3).to_csv(args.replica / "resumen_replica.csv", index=False)
    print("\n=== exito (%) y variacion de control, formato Tabla III ===")
    cols = ["condicion", "controlador", "exito_roll", "exito_pitch", "exito_Va", "exito_all", "var_control"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(agregados[cols].round(3).to_string(index=False))

    # 4. Generalistas frente a las politicas de los autores, caso a caso
    filas = []
    for cond in CONDICIONES:
        for ag in sum(GENERALISTAS.values(), []):
            m = obtener(ag, cond)
            if m.empty:
                continue
            for ref in ("RL_MLP", "RL_CNN", "PID"):
                b = autores[(ref, cond)] if ref != "PID" else obtener("pid", cond)
                pa, pb, disc, p = mcnemar_exito(m, b)
                filas.append({"condicion": cond, "agente": ag, "frente_a": ref, "exito_agente": pa,
                              "exito_ref": pb, "discordantes": disc, "p_mcnemar": p})
    mc = pd.DataFrame(filas)
    mc.round(4).to_csv(args.replica / "mcnemar_generalistas.csv", index=False)

    # 5. Efecto del defecto de Dryden y de los defectos del bucle: mismas entradas
    efectos = []
    for ctrl in ["pid"] + sum(GENERALISTAS.values(), []):
        for cond in CONDICIONES:
            base = obtener(ctrl, cond)
            if base.empty:
                continue
            for nombre, otro in (("Dryden corregido", obtener(ctrl, cond, dry="corregido")),
                                 ("bucle correcto", obtener(ctrl, cond, buc="correcto"))):
                if otro.empty:
                    continue
                pa, pb, disc, p = mcnemar_exito(base, otro)
                ok = base.success_all.astype(bool) & otro.success_all.astype(bool)
                efectos.append({"controlador": ctrl, "condicion": cond, "cambio": nombre,
                                "exito_original": pa, "exito_cambiado": pb, "discordantes": disc,
                                "p_mcnemar": p,
                                "var_control_original": base.control_variation_all[ok].mean(),
                                "var_control_cambiado": otro.control_variation_all[ok].mean()})
    efectos = pd.DataFrame(efectos)
    efectos.round(4).to_csv(args.replica / "efectos_dryden_y_bucle.csv", index=False)
    if not efectos.empty:
        print("\n=== mismas entradas: efecto del Dryden corregido y del bucle correcto ===")
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(efectos.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
