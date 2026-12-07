"""
Figuras y tablas del capitulo 5 de la memoria, a partir de los resultados ya
calculados (VERIFICACION.md 47): presenta datos/conclusiones_f1.csv, datos/resumen_semillas.csv, datos/tabla_descriptiva.csv,
datos/analisis_secundario.csv y modelos/*/entrenamiento.csv, e imprime las cifras del texto
que salen de ellos y no estan en ninguna tabla (cifras_entrenamiento, tabla_mcnemar).

    python -m mroc.figuras_cap5 --memoria ../tfm-mroc-memoria

Escribe figuras/cap5_*.pdf, figuras/cap6_casos_autores.pdf y tablas/cap5_*.tex en la carpeta de la memoria.
Colores: azul y naranja, distinguibles con daltonismo, y ademas linea
continua y discontinua, para que se lean tambien en gris.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mroc.analisis_resultados import ESCENARIOS_DESCRIPTIVOS

TINTA, TINTA_2, REJILLA = "#0b0b0b", "#52514e", "#d9d8d4"
REGLA = {"paper": ("#2a78d6", "-", "Regla de los autores"),
         "prog": ("#eb6834", "--", "Regla progresiva")}
DOMINIOS = [("sin_turbulencia", "Sin perturbación"), ("generico_light", "Turbulencia ligera"),
            ("mroc_severo", "MROC (cizalladura declarada)")]
TIPOS = [(f"ppo_{p}{d}", f"{ab}-{r}") for d, ab in
         [("sin_turbulencia", "SP"), ("generico_light", "TL"), ("mroc_severo", "M")]
         for p, r in [("", "A"), ("prog_", "P")]]
ESCENARIOS = [("sin_turbulencia", "Sin turbulencia"), ("generico_light", "Ligera (norma)"),
              ("generico_moderate", "Moderada (norma)"), ("mroc_tipico", "MROC, día típico"),
              ("mroc_severo", "MROC, cizalladura"), ("mroc_extremo", "MROC, racha"),
              ("control_densidad", "Testigo de densidad"), ("generico_severe", "Severa (norma)*")]


def coma(x, dec):
    return f"{x:.{dec}f}".replace(".", ",").replace("-", "−")


def estilo(memoria):
    for f in (memoria / "fuentes").glob("calibri*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "axes.edgecolor": TINTA_2,
                         "axes.labelcolor": TINTA, "xtick.color": TINTA_2, "ytick.color": TINTA_2,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def figura_f1(datos, salida):
    d = pd.read_csv(datos / "conclusiones_f1.csv").set_index("agente")
    orden = sorted(d.index, key=lambda a: d.loc[a, "diferencia_exito_pts"])
    etiqueta = dict(TIPOS)
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    ax.axvline(0, color=TINTA_2, lw=1)
    ax.axvline(-5, color=TINTA_2, lw=1, ls=":")
    ax.text(-5, len(orden) - 0.35, " margen de no inferioridad (−5)", color=TINTA_2, fontsize=8, va="bottom")
    for i, a in enumerate(orden):
        r = d.loc[a]
        ax.plot([r.ic90_inf_sin_corregir, r.ic90_sup_sin_corregir], [i, i], color=REGLA["paper"][0], lw=2,
                solid_capstyle="round")
        ax.plot(r.diferencia_exito_pts, i, "o", ms=6, color=REGLA["paper"][0], mec="white", mew=1.5)
        ax.text(1.2, i, r.conclusion, va="center", fontsize=8.5, color=TINTA)
    ax.set_yticks(range(len(orden)), [etiqueta[a] for a in orden])
    ax.set_xlim(-19, 4.5)
    ax.set_xlabel("Diferencia de éxito frente al PID (puntos), con su intervalo al 90 %")
    ax.xaxis.set_major_formatter(lambda x, _: coma(x, 0))
    ax.grid(axis="x", color=REJILLA, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(salida / "cap5_f1_diferencia_pid.pdf")
    plt.close(fig)


def figura_entrenamiento(modelos, salida):
    fig, ejes = plt.subplots(2, 3, figsize=(6.3, 4.2), sharex=True, sharey="row")
    for j, (dom, titulo) in enumerate(DOMINIOS):
        for regla, pref in (("paper", ""), ("prog", "prog_")):
            color, ls, nombre = REGLA[regla]
            curvas = [pd.read_csv(modelos / f"ppo_{pref}{dom}_s{s}" / "entrenamiento.csv").set_index("pasos")
                      for s in range(10)]
            for fila, col, esc in ((0, "tasa_exito_100ep", 100), (1, "nivel_curriculo", 1)):
                m = pd.concat([c[col] for c in curvas], axis=1) * esc
                x = m.index / 1e6
                q25, q50, q75 = (m.quantile(q, axis=1) for q in (0.25, 0.5, 0.75))
                ax = ejes[fila, j]
                ax.fill_between(x, q25, q75, color=color, alpha=0.18, lw=0)
                ax.plot(x, q50, color=color, ls=ls, lw=1.6, label=nombre if (fila, j) == (0, 0) else None)
        ejes[0, j].set_title(titulo, fontsize=9.5, color=TINTA)
        ejes[1, j].set_xlabel("Pasos (millones)")
    ejes[0, 0].set_ylabel("Éxito en los últimos\n100 episodios (%)")
    ejes[1, 0].set_ylabel("Nivel del currículo")
    for ax in ejes.flat:
        ax.grid(color=REJILLA, lw=0.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(lambda x, _: coma(x, 0))
    ejes[1, 0].yaxis.set_major_formatter(lambda y, _: coma(y, 2))
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(salida / "cap5_curvas_entrenamiento.pdf")
    plt.close(fig)


def tabla(nombre, caption, label, cabecera, filas, nota, salida, anchos):
    cols = "".join(rf">{{\raggedright\arraybackslash}}p{{{a}cm}}" if i == 0 else rf">{{\centering\arraybackslash}}p{{{a}cm}}"
                   for i, a in enumerate(anchos))
    lineas = [r"\begin{table}[!t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering",
              r"\fontsize{9}{11}\selectfont", r"\setlength{\tabcolsep}{2.5pt}", rf"\begin{{tabular}}{{{cols}}}", r"\hline",
              " & ".join(rf"\textbf{{{c}}}" for c in cabecera) + r" \\", r"\hline"]
    lineas += [" & ".join(f) + r" \\" for f in filas]
    lineas += [r"\hline", r"\end{tabular}", rf"\fuente{{{nota}}}", r"\end{table}"]
    (salida / nombre).write_text("% Generada por tfm-mroc/mroc/figuras_cap5.py; no editar a mano.\n"
                                 + "\n".join(lineas) + "\n", encoding="utf-8")


def suavidad_exacta(datos):
    """Variacion de control media, minima y maxima por tipo y escenario, desde eval_*_casos.csv.

    resumen_semillas.csv la guarda redondeada a 3 decimales; redondearla otra vez a 2 desplaza
    algunas celdas en 0,01. Aqui se recalcula igual que en el analisis (media de los casos con
    exito de cada semilla) pero sin redondear."""
    filas = []
    for agente, ficheros in [("PID", ["eval_pid_casos.csv"])] + [
            (a, [f"eval_{a}_s{s}_casos.csv" for s in range(10)]) for a, _ in TIPOS]:
        por_semilla = []
        for f in ficheros:
            c = pd.read_csv(datos / f)
            c = c[c.success_all.astype(bool)]
            por_semilla.append(c.groupby("escenario").control_variation_all.mean())
        m = pd.concat(por_semilla, axis=1)
        for esc in m.index:
            filas.append({"agente": agente, "escenario": esc, "suavidad_media": m.loc[esc].mean(),
                          "suavidad_min": m.loc[esc].min(), "suavidad_max": m.loc[esc].max()})
    return pd.DataFrame(filas).set_index(["agente", "escenario"])


def tablas(datos, salida):
    r = pd.read_csv(datos / "resumen_semillas.csv").set_index(["agente", "escenario"])
    r = r.drop(columns=["suavidad_media", "suavidad_min", "suavidad_max"]).join(suavidad_exacta(datos))
    cont = [("PID", "PID")] + [(a.removeprefix("ppo_"), e) for a, e in TIPOS]
    leyenda = ("SP, TL y M: entrenados sin perturbación, con turbulencia ligera y con la del MROC; "
               "A y P: regla de los autores y progresiva. Media de las 10 semillas (mínimo y máximo); "
               "el PID es uno solo. * Solo descriptiva")
    for crit, dec, nom, cap in (("exito", 1, "cap5_exito.tex", "Éxito (\\protect\\spanishplainpercent\\%) por controlador y escenario."),
                                ("suavidad", 2, "cap5_suavidad.tex",
                                 "Variación de control (s\\textsuperscript{\\textminus 1}) por controlador y escenario.")):
        filas = []
        for esc, nombre in ESCENARIOS:
            celdas = [nombre]
            for a, _ in cont:
                k = r.loc[("PID" if a == "PID" else "ppo_" + a, esc)]
                txt = coma(k[f"{crit}_media"], dec)
                if a != "PID":
                    txt += f" ({coma(k[f'{crit}_min'], 0 if crit == 'exito' else dec)}–{coma(k[f'{crit}_max'], 0 if crit == 'exito' else dec)})"
                celdas.append(txt)
            filas.append(celdas)
        tabla(nom, cap, f"tab:{nom[:-4]}", ["Escenario"] + [e for _, e in cont], filas,
              f"elaboración propia. {leyenda}.", salida, [2.1] + [1.1] + [1.85] * 6)
    t = pd.read_csv(datos / "tabla_descriptiva.csv")
    t = t[t.escenario != "generico_severe"].groupby("agente").mean(numeric_only=True)
    metr = [("rise_time", "s", 2), ("settling_time", "s", 2), ("overshoot", "%", 0)]
    filas = []
    for a, e in [("PID", "PID")] + TIPOS:
        fila = [e]
        for m, u, dec in metr:
            for v in ("roll", "pitch", "Va"):
                col = [c for c in t.columns if c.startswith(f"{m}_{v}") and c.endswith("_mean")]
                fila.append(coma(t.loc[a, col[0]], dec) if col else "–")
        filas.append(fila)
    cab = ["Controlador"] + [f"{m} {v}" for m in ("Subida (s)", "Estab. (s)", "Sobreos. ({\\spanishplainpercent\\%})")
                             for v in ("$\\phi$", "$\\theta$", "$V_a$")]
    tabla("cap5_respuesta.tex", "Tiempo de subida, tiempo de establecimiento y sobreoscilación por controlador.",
          "tab:cap5_respuesta", cab, filas,
          "elaboración propia. Media de los siete escenarios de los contrastes y, en los agentes, de sus 10 "
          "semillas; la sobreoscilación, solo de los episodios que la tienen. SP, TL, M, A y P, como en la Tabla~"
          "\\ref{tab:cap5_exito}.", salida, [1.9] + [1.35] * 9)


def tabla_mcnemar(datos, salida):
    """Exito caso a caso frente al PID (analisis secundario, McNemar mid-p con Holm): por tipo de
    agente, cuantas de sus 70 comparaciones (10 semillas x 7 escenarios) salen peores, sin
    diferencia o mejores, y cuantas semillas tienen algun escenario peor."""
    d = pd.read_csv(datos / "analisis_secundario.csv")
    f = d[(d.familia == "F1_ppo_vs_pid") & (d.criterio == "exito")].copy()
    assert set(f.prueba) == {"McNemar mid-p"} and len(f) == 420
    f["tipo"] = f.a.str.replace(r"_s\d+$", "", regex=True)
    f["peor"] = f.rechaza_holm & (f.estimacion < 0)
    f["mejor"] = f.rechaza_holm & (f.estimacion > 0)
    filas, total = [], [0, 0, 0, 0]
    for a, e in TIPOS:
        g = f[f.tipo == a]
        n = [int(g.peor.sum()), int((~g.rechaza_holm).sum()), int(g.mejor.sum()),
             int(g.groupby("a").peor.any().sum())]
        total = [t + x for t, x in zip(total, n)]
        filas.append([e] + [str(x) for x in n])
    filas.append(["Total"] + [str(x) for x in total])
    # Cifras del texto del cap. 5: diferencia media con el PID (los 7 escenarios) de las semillas
    # con y sin algun escenario peor, en los cinco tipos que no igualan al PID.
    s = f.groupby(["tipo", "a"]).agg(dif=("estimacion", "mean"), peor=("peor", "any")).reset_index()
    s = s[s.tipo != "ppo_prog_generico_light"]
    con, sin = s[s.peor].groupby("tipo").dif.mean(), s[~s.peor].groupby("tipo").dif.mean()
    print(f"cap5_mcnemar: semillas con algun escenario peor, de {con.max():.1f} a {con.min():.1f} puntos; "
          f"las demas, de {sin.max():.1f} a {sin.min():.1f}")
    tabla("cap5_mcnemar.tex", "Éxito frente al PID caso a caso: comparaciones por tipo de agente.",
          "tab:cap5_mcnemar", ["Tipo", "Peor que el PID", "Sin diferencia", "Mejor que el PID",
                               "Semillas con algún escenario peor"], filas,
          "elaboración propia. Prueba de McNemar mid-p sobre los 100 casos de cada escenario, con la "
          "corrección de Holm; cada tipo suma 70 comparaciones (10 semillas por los siete escenarios de "
          "los contrastes) y la última columna cuenta sobre sus 10 semillas. SP, TL, M, A y P, como en la "
          "Tabla~\\ref{tab:cap5_exito}.", salida, [1.6, 2.2, 2.2, 2.2, 3.2])


def cifras_entrenamiento(datos, modelos):
    """Cifras del entrenamiento del apartado 5.2 y las dos correlaciones de Spearman del 6.4
    (exploratorias, fuera del plan registrado), en los 60 agentes:
    - llegada: primer paso con nivel_curriculo 1.0;
    - minimo: menor tasa_exito_100ep desde esa fila (incluida);
    - ultimo: media de tasa_exito_100ep en el ultimo millon de pasos;
    - exito: exito medio de la evaluacion en los 7 escenarios de los contrastes."""
    filas = []
    for a, e in TIPOS:
        for s in range(10):
            c = pd.read_csv(modelos / f"{a}_s{s}" / "entrenamiento.csv")
            i = c.nivel_curriculo.ge(1.0).idxmax()
            assert c.nivel_curriculo[i:].eq(1.0).all()  # no vuelve a bajar
            r = pd.read_csv(datos / f"eval_{a}_s{s}_resumen.csv")
            filas.append({"tipo": e, "prog": "prog_" in a, "llegada": c.pasos[i] / 1e6,
                          "minimo": c.tasa_exito_100ep[i:].min(),
                          "ultimo": c.tasa_exito_100ep[c.pasos > c.pasos.max() - 1e6].mean(),
                          "exito": r[~r.escenario.isin(ESCENARIOS_DESCRIPTIVOS)].exito_todos_pct.mean()})
    t = pd.DataFrame(filas)
    assert len(t) == 60
    for prog, regla in ((False, "autores"), (True, "progresiva")):
        g = t[t.prog == prog]
        print(f"cap5 entrenamiento, regla {regla}: llegada de {g.llegada.min():.2f} a {g.llegada.max():.2f} "
              f"M pasos; mediana del minimo por tipo de {g.groupby('tipo').minimo.median().min():.3f} "
              f"a {g.groupby('tipo').minimo.median().max():.3f}")
    print("cap5 entrenamiento: mediana del ultimo millon por tipo",
          {k: round(v, 3) for k, v in t.groupby("tipo").ultimo.median().items()})
    for x in ("minimo", "ultimo"):
        rho, p = spearmanr(t[x], t.exito)
        print(f"cap6.4 Spearman {x} frente al exito de la evaluacion: rho = {rho:.2f}, p = {p:.2g}")


DOMINIO_COLOR = {"sin_turbulencia": "#2a78d6", "generico_light": "#eb6834", "mroc_severo": "#1baf7a"}


def _tipos_marcados():
    """(agente, etiqueta, color del dominio, marcador relleno para la regla del articulo)."""
    out = []
    for a, e in TIPOS:
        dom = a.removeprefix("ppo_").removeprefix("prog_")
        out.append((a, e, DOMINIO_COLOR[dom], "prog_" not in a))
    return out


def figura_escenarios(datos, salida):
    r = pd.read_csv(datos / "resumen_semillas.csv").set_index(["agente", "escenario"])
    fig, ejes = plt.subplots(2, 1, figsize=(6.3, 5.0), sharex=True)
    tipos = _tipos_marcados()
    desp = np.linspace(-0.3, 0.3, len(tipos))
    for ax, crit, ylab, dec in ((ejes[0], "exito", "Éxito (%)", 0), (ejes[1], "suavidad", "Variación de control (s⁻¹)", 1)):
        for i, (esc, _) in enumerate(ESCENARIOS):
            pid = r.loc[("PID", esc), f"{crit}_media"]
            ax.plot([i - 0.42, i + 0.42], [pid, pid], color=TINTA, lw=1.6, label="PID" if i == 0 else None)
            for k, (a, e, color, relleno) in enumerate(tipos):
                q = r.loc[(a, esc)]
                x = i + desp[k]
                ax.plot([x, x], [q[f"{crit}_min"], q[f"{crit}_max"]], color=color, lw=1.2, alpha=0.8)
                ax.plot(x, q[f"{crit}_media"], "o", ms=5, color=color, mfc=color if relleno else "white", mew=1.3,
                        label=e if i == 0 else None)
        ax.set_ylabel(ylab)
        ax.yaxis.set_major_formatter(lambda y, _, d=dec: coma(y, d))
        ax.grid(axis="y", color=REJILLA, lw=0.6)
        ax.set_axisbelow(True)
    ejes[1].set_xticks(range(len(ESCENARIOS)), [n for _, n in ESCENARIOS], rotation=30, ha="right")
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="upper center", ncol=7, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.01), handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(salida / "cap5_escenarios.pdf")
    plt.close(fig)


def figura_casos_autores(datos, salida):
    t = pd.read_csv(datos / "casos_autores" / "tabla.csv").set_index(["agente", "condicion"])
    cond = [("light", "Ligera"), ("moderate", "Moderada"), ("severe", "Severa")]
    tipos = _tipos_marcados()
    desp = np.linspace(-0.25, 0.25, len(tipos))
    fig, ejes = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
    for ax, col, titulo in ((ejes[0], "exito_dentro_tabla_I_pct_mean", "Arranques dentro de la Tabla I"),
                            (ejes[1], "exito_fuera_tabla_I_pct_mean", "Arranques fuera de la Tabla I")):
        for i, (c, _) in enumerate(cond):
            pid = t.loc[("PID", c), col]
            ax.plot([i - 0.38, i + 0.38], [pid, pid], color=TINTA, lw=1.6, label="PID" if i == 0 else None)
            for k, (a, e, color, relleno) in enumerate(tipos):
                ax.plot(i + desp[k], t.loc[(a, c), col], "o", ms=5, color=color,
                        mfc=color if relleno else "white", mew=1.3, label=e if i == 0 else None)
        ax.set_xticks(range(3), [n for _, n in cond])
        ax.set_title(titulo, fontsize=9.5, color=TINTA)
        ax.grid(axis="y", color=REJILLA, lw=0.6)
        ax.set_axisbelow(True)
    ejes[0].set_ylabel("Éxito (%), media de 10 semillas")
    ejes[0].yaxis.set_major_formatter(lambda y, _: coma(y, 0))
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="upper center", ncol=7, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.02), handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(salida / "cap6_casos_autores.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memoria", type=Path, default=Path("../tfm-mroc-memoria"))
    ap.add_argument("--datos", type=Path, default=Path("datos"))
    ap.add_argument("--modelos", type=Path, default=Path("modelos"))
    args = ap.parse_args()
    fig, tab = args.memoria / "figuras", args.memoria / "tablas"
    fig.mkdir(exist_ok=True)
    tab.mkdir(exist_ok=True)
    estilo(args.memoria)
    figura_f1(args.datos, fig)
    figura_entrenamiento(args.modelos, fig)
    figura_escenarios(args.datos, fig)
    figura_casos_autores(args.datos, fig)
    tablas(args.datos, tab)
    tabla_mcnemar(args.datos, tab)
    cifras_entrenamiento(args.datos, args.modelos)
    print("figuras:", sorted(p.name for p in fig.glob("cap[56]_*")), "| tablas:", sorted(p.name for p in tab.glob("cap5_*")))


if __name__ == "__main__":
    main()
