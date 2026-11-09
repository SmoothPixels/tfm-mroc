"""
Analisis estadistico de la comparativa segun el plan registrado antes del
reentrenamiento (REFERENCIAS_PROTOCOLO.md seccion 9; registrado el 24 sep 2026
a las 00:58).

    python -m mroc.analisis_resultados --datos datos/ --salida datos/

Lee datos/eval_pid_casos.csv y datos/eval_ppo_*_casos.csv (una fila por
controlador, escenario y caso; mroc/evaluar.py) y los _resumen.csv
correspondientes. Escribe:

  analisis_principal.csv   contrastes con la SEMILLA como unidad (plan 6)
  conclusiones_f1.csv      supera, iguala o no concluyente por tipo de PPO (plan 4)
  f1_por_escenario.csv     diferencia con el PID por escenario, con su intervalo
                           sin corregir (plan 6, descriptivo)
  analisis_secundario.csv  contrastes por semilla con los CASOS como unidad (plan 7)
  tabla_descriptiva.csv    metricas solo descriptivas, formato Tabla III (plan 9)
  resumen_semillas.csv     exito y variacion de control por agente: media,
                           desviacion, minimo y maximo sobre las semillas (OE5)
  fallos.csv               agentes con fallo declarado y su motivo (plan 11)
  variabilidad_reglas.csv  dispersion entre semillas de cada regla, por dominio,
                           y razon entre las dos (OE5, descriptivo)
  exito_por_rango.csv      exito en los casos de [C-test] dentro y fuera del rango
                           de Va del entrenamiento (plan 9, descriptivo)

Exige exactamente los 60 agentes del plan y el PID, cada uno con los mismos
escenarios y casos que el PID y sin filas repetidas: si falta alguno sin
fallo declarado (modelos/<nombre>/FALLO), si sobra alguno o si estan
incompletos, no arranca (plan 11).

Las fuentes de cada decision estan en REFERENCIAS_PROTOCOLO.md, seccion 9.

Analisis principal (plan 6). Cada semilla se resume en los 100 casos de
[C-test], que se toman como banco de pruebas fijo (plan 2), y el contraste se
hace sobre las semillas con la t de una muestra (en F2 a F4, sobre diferencias
emparejadas por semilla; no Welch, que es para grupos
independientes). Principal, el exito; secundario, la variacion de control ([P] IV.D, plan 3).
  F1  cada tipo de PPO frente al PID, con la media de cada semilla en los
      escenarios de las familias (un contraste por tipo; por escenario, solo
      descriptivo en f1_por_escenario.csv). Exito: diferencia de cada semilla
      con el PID, en puntos; t de una muestra unilateral frente a
      -MARGEN_NI_PUNTOS (no inferioridad, "iguala") y frente a 0 (superioridad,
      "supera"). Se concluye con la p corregida por Holm; el intervalo al
      1 - 2*ALFA (Walker y Nowacki, 2011) se informa sin corregir. Suavidad: por
      semilla, media en esos escenarios de la diferencia emparejada en los
      casos con exito de ambos; t bilateral frente a 0. VERIFICACION.md 31.
  F2  PPO-MROC frente a PPO-light y PPO-sin-turbulencia, por regla y
      escenario: t pareada bilateral por semilla. Los agentes de una misma
      semilla comparten pesos iniciales y semillas de los simuladores
      (diseno emparejado, VERIFICACION.md 31).
  F3  cada tipo en su dominio frente a cada escenario fuera de el: t pareada
      bilateral por semilla (la misma politica en dos escenarios).
  F4  (OE5) regla progresiva frente a la del paper, por dominio: t pareada
      bilateral por semilla sobre su media en los escenarios de las familias.
      Un contraste por dominio y no por escenario, por potencia
      (VERIFICACION.md 29 y 31).

Analisis secundario (plan 7), por semilla y con los casos como unidad:
  - Exito: McNemar mid-p, Fagerland et al. (2013), ecuaciones 3-6, p. 3.
  - Variacion de control, solo en los casos con exito de ambos ([P] IV.D):
    Wilcoxon de rangos con signo (Wilcoxon 1945; zero_method="pratt", Pratt
    1959) y delta de Cliff (Cliff 1993).
  - Intervalos al NIVEL_IC por bootstrap de percentiles sobre los casos.

Holm (1979) con alfa = ALFA dentro de cada (analisis, familia, criterio) (plan
8). En F1, no inferioridad y superioridad del exito van en la misma familia.
Los ESCENARIOS_DESCRIPTIVOS (plan 14) no entran en ninguna familia.
"""

import argparse
import json
import re
import zlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, t as dist_t, ttest_1samp, wilcoxon
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# PARAMETROS DEL PLAN (REFERENCIAS_PROTOCOLO.md 9)
# ---------------------------------------------------------------------------
MARGEN_NI_PUNTOS = 5.0      # plan 4: margen de no inferioridad en exito
ALFA = 0.05                 # convencion, declarada
NIVEL_IC_NI = 1 - 2 * ALFA  # 0.90: Walker y Nowacki (2011), (1 - 2 alfa)
NIVEL_IC = 0.95             # plan 10: resto de intervalos
B_BOOTSTRAP = 10_000        # plan 7: remuestreos del bootstrap de percentiles
SEMILLA_BOOTSTRAP = 20260924
N_MIN_WILCOXON = 6          # con n = 5, p bilateral minimo 2/2^5 = 0.0625 > 0.05

ESCENARIOS_DOMINIO = ("sin_turbulencia", "generico_light", "mroc_severo")
SUAVIDAD = "control_variation_all"

# Plan 1 y 11 (REFERENCIAS_PROTOCOLO.md 9): 10 semillas por tipo de agente, 3
# dominios x 2 reglas = 60 agentes, todos en el analisis.
SEMILLAS = tuple(range(10))
PREFIJO_REGLA = {"paper": "ppo", "progresivo": "ppo_prog"}

_SUFIJO_SEMILLA = re.compile(r"_s(\d+)$")


# ---------------------------------------------------------------------------
# NOMBRES DE LOS CONTROLADORES
# ---------------------------------------------------------------------------
def semilla_de(controlador):
    """ppo_mroc_severo_s2 -> 2; sin sufijo -> 0."""
    m = _SUFIJO_SEMILLA.search(controlador)
    return int(m.group(1)) if m else 0


def agente_de(controlador):
    """Tipo de agente: el nombre sin el sufijo de semilla."""
    return _SUFIJO_SEMILLA.sub("", controlador)


def dominio_de(controlador):
    """Dominio de entrenamiento (sufijo de ESCENARIOS_DOMINIO); None si no tiene."""
    base = agente_de(controlador)
    for esc in ESCENARIOS_DOMINIO:
        if base.endswith("_" + esc):
            return esc
    return None


def regla_de(controlador):
    """Regla de curriculo: ppo_prog_* es la progresiva."""
    return "progresivo" if "_prog_" in agente_de(controlador) + "_" else "paper"


# ---------------------------------------------------------------------------
# PRUEBAS
# ---------------------------------------------------------------------------
def mcnemar_midp(n12, n21):
    """
    McNemar mid-p bilateral, Fagerland et al. (2013), p. 3:
      f(x|n) = C(n, x) / 2^n                                   (ec. 3)
      p exacto de una cola = suma de f(x|n), x = 0..min(n12, n21)   (ec. 4)
      mid-p = p exacto bilateral - f(n12|n)                     (ec. 5)
      si n12 = n21: mid-p = 1 - f(n12|n) / 2                    (ec. 6)
    Comprobado con su tabla 6 en tests/verificar.py.
    """
    n = n12 + n21
    if n == 0:
        return 1.0
    if n12 == n21:
        return float(1 - 0.5 * binom.pmf(n12, n, 0.5))
    k = min(n12, n21)
    exacto = min(1.0, 2 * binom.cdf(k, n, 0.5))
    return float(exacto - binom.pmf(k, n, 0.5))


def _ic_t(media, de, n, nivel):
    if n < 2:
        return np.nan, np.nan
    if de == 0:
        return media, media
    medio = dist_t.ppf((1 + nivel) / 2, n - 1) * de / np.sqrt(n)
    return media - medio, media + medio


def t_una_muestra(x, mu, alternativa, nivel):
    """
    Prueba t de una muestra sobre las semillas. Devuelve media, desviacion, n,
    limites del intervalo al `nivel` y p. Si la desviacion es 0 la prueba no
    esta definida: p = 0 si la media cumple la hipotesis alternativa y p = 1
    si no (convencion propia, plan 6).
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return dict(media=np.nan, de=np.nan, n=n, ic_inf=np.nan, ic_sup=np.nan, p=np.nan)
    media, de = float(x.mean()), float(x.std(ddof=1))
    # Identicas salvo el redondeo en coma flotante (la media de 7 porcentajes no
    # es exacta); la misma tolerancia al comparar con mu (FORMULARIO.md D22).
    tol = 1e-9 * max(1.0, float(np.abs(x).max()))
    de = 0.0 if np.ptp(x) <= tol else de
    if de == 0:
        cumple = media - mu > tol if alternativa == "greater" else abs(media - mu) > tol
        p = 0.0 if cumple else 1.0
    else:
        p = float(ttest_1samp(x, popmean=mu, alternative=alternativa).pvalue)
    ic_inf, ic_sup = _ic_t(media, de, n, nivel)
    return dict(media=media, de=de, n=n, ic_inf=ic_inf, ic_sup=ic_sup, p=p)


def cliffs_delta(x, y):
    """
    Delta de Cliff (1993): probabilidad de que x supere a y menos la de que y
    supere a x, sobre todos los pares (x_i, y_j). En [-1, 1]. Con datos
    emparejados se aplica igual en lo descriptivo (Cliff 1993, p. 501).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    return float(np.sign(x[:, None] - y[None, :]).sum() / (len(x) * len(y)))


def _generador(*clave):
    """Generador del bootstrap: semilla fija y una por contraste, para que el
    resultado no dependa del orden en que se calculan."""
    return np.random.default_rng([SEMILLA_BOOTSTRAP, zlib.crc32("|".join(map(str, clave)).encode())])


def ic_bootstrap(valores, estadistico, nivel, generador):
    """Bootstrap de percentiles sobre la primera dimension (los casos). Los
    remuestreos en que el estadistico no esta definido (NaN) no cuentan."""
    valores = np.asarray(valores)
    n = len(valores)
    if n < 2:
        return np.nan, np.nan
    idx = generador.integers(0, n, size=(B_BOOTSTRAP, n))
    muestras = estadistico(valores[idx])
    if np.all(np.isnan(muestras)):
        return np.nan, np.nan
    cola = 100 * (1 - nivel) / 2
    return float(np.nanpercentile(muestras, cola)), float(np.nanpercentile(muestras, 100 - cola))


def _media_con_exito_de_ambos(m):
    """Estadistico del bootstrap de la suavidad sobre los casos: m[..., 0] vale
    1 si los dos controladores tuvieron exito en el caso, y m[..., 1] es la
    diferencia de variacion de control (0 si no). Media de las diferencias en
    los casos con exito de ambos de cada remuestreo; NaN si no hay ninguno."""
    ambos = m[..., 0] > 0
    cuantos = ambos.sum(-1)
    suma = np.where(ambos, m[..., 1], 0.0).sum(-1)
    return np.where(cuantos > 0, suma / np.maximum(cuantos, 1), np.nan)


# ---------------------------------------------------------------------------
# DATOS
# ---------------------------------------------------------------------------
def agentes_esperados(semillas=SEMILLAS):
    """Los nombres de los 60 agentes del plan: ppo[_prog]_<dominio>_s<semilla>."""
    return [f"{p}_{d}_s{s}" for s in semillas for p in PREFIJO_REGLA.values()
            for d in ESCENARIOS_DOMINIO]


def fallos_declarados(modelos, semillas=SEMILLAS):
    """
    Agentes con modelos/<nombre>/FALLO, que escribe scripts/lote_reentrenamiento.sh
    cuando el entrenamiento termina con error dos veces (plan 11). Devuelve
    {nombre: primera linea del archivo}.
    """
    return {a: (Path(modelos) / a / "FALLO").read_text().splitlines()[0]
            for a in agentes_esperados(semillas) if (Path(modelos) / a / "FALLO").exists()}


def completar_agentes(df, fallos, semillas=SEMILLAS):
    """
    Plan 11: el analisis exige los 60 agentes. Un agente con fallo declarado
    cuenta con 0 % de exito en todos los casos y escenarios que tiene el PID, y
    sin variacion de control ([P] IV.D: solo se mide con exito). Si falta un
    agente sin fallo declarado, el analisis no arranca: hacerlo con menos
    semillas cambiaria el plan sin decirlo.
    """
    presentes = set(df.controlador)
    esperados = set(agentes_esperados(semillas))
    sin_explicar = sorted(esperados - presentes - set(fallos))
    if sin_explicar:
        raise SystemExit(f"Faltan {len(sin_explicar)} agentes sin evaluacion ni fallo declarado: "
                         + ", ".join(sin_explicar))
    sobran = sorted(presentes - esperados - {"PID"})
    if sobran:
        raise SystemExit(f"Hay {len(sobran)} controladores que no son del plan (quitar sus "
                         "eval_*_casos.csv de la carpeta): " + ", ".join(sobran))
    repetidas = df.duplicated(["controlador", "escenario", "caso"])
    if repetidas.any():
        raise SystemExit(f"{int(repetidas.sum())} filas repetidas (controlador, escenario, caso)")
    base = df.loc[df.controlador == "PID", ["escenario", "caso"]]
    if base.empty:
        raise SystemExit("Falta la evaluacion del PID")
    casos_pid = set(map(tuple, base.to_numpy()))
    incompletos = sorted(c for c, g in df.groupby("controlador")
                         if set(map(tuple, g[["escenario", "caso"]].to_numpy())) != casos_pid)
    if incompletos:
        raise SystemExit(f"{len(incompletos)} controladores no tienen los mismos escenarios y "
                         "casos que el PID: " + ", ".join(incompletos))
    relleno = [base.assign(controlador=a, success_all=False, **{SUAVIDAD: np.nan})
               for a in fallos if a not in presentes]
    return pd.concat([df, *relleno], ignore_index=True)


def cargar(rutas):
    """Une los CSV por caso; una fila por (controlador, escenario, caso)."""
    df = pd.concat([pd.read_csv(r) for r in rutas], ignore_index=True)
    df["success_all"] = df["success_all"].astype(bool)
    return df


def por_semilla(df):
    """Exito (%) y variacion de control media en los casos con exito, por
    controlador (agente y semilla) y escenario."""
    filas = []
    for (ctrl, esc), g in df.groupby(["controlador", "escenario"]):
        exito = g["success_all"]
        filas.append({"controlador": ctrl, "escenario": esc,
                      "agente": agente_de(ctrl) if ctrl != "PID" else "PID",
                      "semilla": semilla_de(ctrl) if ctrl != "PID" else np.nan,
                      "exito_pct": 100 * int(exito.sum()) / len(exito),
                      "suavidad": g.loc[exito, SUAVIDAD].mean() if exito.any() else np.nan})
    return pd.DataFrame(filas)


def _casos(df, ctrl, esc):
    return df[(df.controlador == ctrl) & (df.escenario == esc)].set_index("caso")


def _dif_suavidad_emparejada(a, b):
    """Diferencia media de variacion de control a - b en los casos con exito de ambos."""
    comunes = a.index.intersection(b.index)
    a, b = a.loc[comunes], b.loc[comunes]
    ambos = a["success_all"].values & b["success_all"].values
    if not ambos.any():
        return np.nan
    return float((a.loc[ambos, SUAVIDAD].values - b.loc[ambos, SUAVIDAD].values).mean())


# ---------------------------------------------------------------------------
# ANALISIS PRINCIPAL: LA SEMILLA COMO UNIDAD (plan 6)
# ---------------------------------------------------------------------------
def _fila(analisis, familia, criterio, prueba, escenario, a, b, res, nivel):
    return {"analisis": analisis, "familia": familia, "criterio": criterio,
            "prueba": prueba, "escenario": escenario, "a": a, "b": b,
            "n": res["n"], "estimacion": res["media"], "desviacion": res["de"],
            "nivel_ic": nivel, "ic_inf": res["ic_inf"], "ic_sup": res["ic_sup"],
            "p": res["p"]}


def analisis_principal(df):
    """
    Analisis principal (plan 6), con la semilla como unidad: F1, F2, F3 y F4
    tal como los describe el docstring del modulo. Una fila por contraste, sin
    corregir; la correccion la hace corregir_holm.
    """
    sem = por_semilla(solo_familias(df))
    ppo = sem[sem.agente.str.startswith("ppo_")]
    escs = sorted(sem.escenario.unique())
    medias = medias_por_semilla(ppo)
    filas = []

    # F1: cada tipo de PPO frente al PID, con la media de cada semilla en
    # los escenarios de las familias. Como todos los controladores tienen los mismos
    # escenarios (completar_agentes), la media de las diferencias por
    # escenario es la diferencia de las medias.
    pid = sem[sem.agente == "PID"]
    if not pid.empty:
        exito_pid = pid.exito_pct.mean()
        for agente in sorted(medias.agente.unique()):
            g = medias[medias.agente == agente]
            d_exito = g.exito_pct.values - exito_pid
            filas.append(_fila("principal", "F1_ppo_vs_pid", "exito",
                               f"no inferioridad: t unilateral frente a -{MARGEN_NI_PUNTOS:g}",
                               "todos", agente, "PID",
                               t_una_muestra(d_exito, -MARGEN_NI_PUNTOS, "greater", NIVEL_IC_NI),
                               NIVEL_IC_NI))
            filas.append(_fila("principal", "F1_ppo_vs_pid", "exito",
                               "superioridad: t unilateral frente a 0", "todos", agente, "PID",
                               t_una_muestra(d_exito, 0.0, "greater", NIVEL_IC_NI), NIVEL_IC_NI))
            d_suav = [_suavidad_frente_al_pid(df, c, escs)
                      for c in sorted(ppo[ppo.agente == agente].controlador.unique())]
            filas.append(_fila("principal", "F1_ppo_vs_pid", "suavidad",
                               "t bilateral frente a 0", "todos", agente, "PID",
                               t_una_muestra(d_suav, 0.0, "two-sided", NIVEL_IC), NIVEL_IC))

    # F2: PPO-MROC frente a los otros tipos de la misma regla, por escenario,
    # emparejados por semilla.
    for m in sorted(a for a in ppo.agente.unique() if dominio_de(a) == "mroc_severo"):
        otros = sorted(a for a in ppo.agente.unique()
                       if dominio_de(a) != "mroc_severo" and regla_de(a) == regla_de(m))
        for otro, esc in product(otros, escs):
            x = ppo[(ppo.agente == m) & (ppo.escenario == esc)].set_index("semilla")
            y = ppo[(ppo.agente == otro) & (ppo.escenario == esc)].set_index("semilla")
            comunes = x.index.intersection(y.index)
            if len(comunes) == 0:
                continue
            for criterio, col in (("exito", "exito_pct"), ("suavidad", "suavidad")):
                d = x.loc[comunes, col].values - y.loc[comunes, col].values
                filas.append(_fila("principal", "F2_mroc_vs_otros_ppo", criterio,
                                   "t pareada bilateral por semilla", esc, m, otro,
                                   t_una_muestra(d, 0.0, "two-sided", NIVEL_IC), NIVEL_IC))

    # F3: cada tipo en su dominio frente a cada escenario fuera de el.
    for agente in sorted(ppo.agente.unique()):
        dom = dominio_de(agente)
        dentro = ppo[(ppo.agente == agente) & (ppo.escenario == dom)].set_index("semilla")
        if dentro.empty:
            continue
        for esc in escs:
            if esc == dom:
                continue
            fuera = ppo[(ppo.agente == agente) & (ppo.escenario == esc)].set_index("semilla")
            comunes = dentro.index.intersection(fuera.index)
            if len(comunes) == 0:
                continue
            for criterio, col in (("exito", "exito_pct"), ("suavidad", "suavidad")):
                d = dentro.loc[comunes, col].values - fuera.loc[comunes, col].values
                filas.append(_fila("principal", "F3_dentro_vs_fuera_dominio", criterio,
                                   "t pareada bilateral", f"{dom} - {esc}", agente, agente,
                                   t_una_muestra(d, 0.0, "two-sided", NIVEL_IC), NIVEL_IC))

    # F4 (OE5): regla progresiva frente a la del paper, por dominio, con la
    # media de cada semilla en los escenarios de las familias, emparejadas por semilla.
    # Estimacion: progresiva - paper.
    for _dom, prog, paper in _pares_de_reglas(medias):
        x, y = prog.set_index("semilla"), paper.set_index("semilla")
        comunes = x.index.intersection(y.index)
        for criterio, col in (("exito", "exito_pct"), ("suavidad", "suavidad")):
            d = x.loc[comunes, col].values - y.loc[comunes, col].values
            filas.append(_fila("principal", "F4_regla_progresiva_vs_paper", criterio,
                               "t pareada bilateral por semilla, media en los escenarios de las familias",
                               "todos", prog.agente.iloc[0], paper.agente.iloc[0],
                               t_una_muestra(d, 0.0, "two-sided", NIVEL_IC), NIVEL_IC))
    return pd.DataFrame(filas)


def _suavidad_frente_al_pid(df, ctrl, escs):
    """
    F1, suavidad de una semilla: media en los escenarios de su diferencia de
    variacion de control con el PID en los casos con exito de ambos. Un
    escenario sin casos con exito de ambos no entra en la media; NaN si no hay
    ninguno.
    """
    difs = [_dif_suavidad_emparejada(_casos(df, ctrl, esc), _casos(df, "PID", esc)) for esc in escs]
    difs = [d for d in difs if not np.isnan(d)]
    return float(np.mean(difs)) if difs else np.nan


def f1_por_escenario(df):
    """
    Plan 6, descriptivo: la diferencia de exito de cada tipo de PPO con el PID
    en cada escenario, media sobre las semillas, con su intervalo al
    NIVEL_IC_NI sin corregir. No se contrasta: el contraste de F1 es sobre la
    media en los escenarios de las familias. Incluye los ESCENARIOS_DESCRIPTIVOS.
    """
    sem = por_semilla(df)
    pid = sem[sem.agente == "PID"].set_index("escenario").exito_pct
    filas = []
    for (agente, esc), g in sem[sem.agente.str.startswith("ppo_")].groupby(["agente", "escenario"]):
        res = t_una_muestra(g.exito_pct.values - pid[esc], -MARGEN_NI_PUNTOS, "greater", NIVEL_IC_NI)
        filas.append({"agente": agente, "escenario": esc, "n_semillas": res["n"],
                      "diferencia_exito_pts": res["media"], "desviacion": res["de"],
                      "nivel_ic": NIVEL_IC_NI, "ic_inf": res["ic_inf"], "ic_sup": res["ic_sup"]})
    return pd.DataFrame(filas)


def medias_por_semilla(ppo):
    """
    Exito y variacion de control de cada semilla promediados en los escenarios
    (cada escenario tiene los mismos 100 casos, asi que pesan igual). La
    variacion de control de un escenario sin exitos no entra en la media.
    """
    return ppo.groupby(["agente", "semilla"])[["exito_pct", "suavidad"]].mean().reset_index()


def _pares_de_reglas(medias):
    """(dominio, semillas de la regla progresiva, semillas de la del paper) por dominio."""
    for dom in ESCENARIOS_DOMINIO:
        prog = medias[medias.agente == f"{PREFIJO_REGLA['progresivo']}_{dom}"]
        paper = medias[medias.agente == f"{PREFIJO_REGLA['paper']}_{dom}"]
        if not prog.empty and not paper.empty:
            yield dom, prog, paper


def casos_fuera_de_rango(test_set, config):
    """
    Mascara de los casos de [C-test] con una Va que no se da en el
    entrenamiento (VERIFICACION.md 24): la inicial por encima del maximo que
    permiten las componentes de la velocidad de `config` (sqrt(u^2 + v^2 +
    w^2) con sus maximos) o la objetivo fuera de su rango. Con
    config/fixed_wing_config.json son 46 de 100.
    """
    cfg = json.loads(Path(config).read_text())
    ini = {s["name"]: s for s in cfg["simulator"]["states"]}
    va_max = np.sqrt(sum(max(abs(ini[c]["init_min"]), abs(ini[c]["init_max"])) ** 2
                         for c in ("velocity_u", "velocity_v", "velocity_w")))
    obj = next(s for s in cfg["target"]["states"] if s["name"] == "Va")
    casos = np.load(test_set, allow_pickle=True)
    va0 = np.array([c["state"]["Va"] for c in casos])
    va_obj = np.array([c["target"]["Va"] for c in casos])
    return (va0 > va_max) | (va_obj < obj["low"]) | (va_obj > obj["high"])


def exito_por_rango(df, fuera):
    """
    Plan 9, descriptivo: exito (%) de cada tipo de agente y del PID en los
    casos dentro y fuera del rango de Va del entrenamiento, media sobre las
    semillas, por escenario. `fuera`: casos_fuera_de_rango, indexada por caso.
    """
    d = df.assign(fuera=np.asarray(fuera)[df["caso"].to_numpy()])
    d["agente"] = [c if c == "PID" else agente_de(c) for c in d.controlador]
    por_ctrl = (d.groupby(["agente", "controlador", "escenario", "fuera"])["success_all"]
                .mean().mul(100).unstack("fuera"))
    tabla = por_ctrl.groupby(["agente", "escenario"]).mean()
    tabla.columns = ["exito_dentro_pct" if not c else "exito_fuera_pct" for c in tabla.columns]
    tabla.insert(0, "n_semillas", por_ctrl.groupby(["agente", "escenario"]).size())
    tabla["n_casos_dentro"] = int((~np.asarray(fuera)).sum())
    tabla["n_casos_fuera"] = int(np.asarray(fuera).sum())
    return tabla.reset_index()


def variabilidad_por_regla(df):
    """
    OE5, descriptivo: por dominio y regla, media y desviacion entre semillas
    de su exito y su variacion de control medios en los escenarios de las familias, y la
    razon entre las desviaciones (progresiva / paper). No se contrasta: con 10
    semillas por grupo, Brown-Forsythe detectaria el doble de desviacion solo
    el 31 % de las veces (VERIFICACION.md 29).
    """
    sem = por_semilla(solo_familias(df))
    filas = []
    for dom, prog, paper in _pares_de_reglas(medias_por_semilla(sem[sem.agente.str.startswith("ppo_")])):
        fila = {"dominio": dom}
        for criterio, col in (("exito", "exito_pct"), ("suavidad", "suavidad")):
            for regla, g in (("paper", paper), ("progresiva", prog)):
                fila[f"{criterio}_{regla}_n"] = int(g[col].notna().sum())
                fila[f"{criterio}_{regla}_media"] = g[col].mean()
                fila[f"{criterio}_{regla}_de"] = g[col].std(ddof=1)
            de_paper = fila[f"{criterio}_paper_de"]
            fila[f"{criterio}_razon_de"] = (fila[f"{criterio}_progresiva_de"] / de_paper
                                            if de_paper else np.nan)
        filas.append(fila)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# ANALISIS SECUNDARIO: POR SEMILLA, LOS CASOS COMO UNIDAD (plan 7)
# ---------------------------------------------------------------------------
def contraste_por_casos(a, b, familia, escenario, ctrl_a, ctrl_b):
    """
    Las dos filas del analisis secundario (plan 7) entre `a` y `b`, indexados
    por caso, en sus casos comunes: el exito con McNemar mid-p y la variacion
    de control con Wilcoxon y delta de Cliff en los casos con exito de ambos,
    cada una con su intervalo por bootstrap. Con menos de N_MIN_WILCOXON
    casos, o si todas las diferencias son 0, p queda en NaN.
    """
    comunes = a.index.intersection(b.index)
    a, b = a.loc[comunes], b.loc[comunes]
    sa = a["success_all"].values
    sb = b["success_all"].values
    base = {"analisis": "secundario", "familia": familia, "escenario": escenario,
            "a": ctrl_a, "b": ctrl_b}
    filas = []

    n12, n21 = int(np.sum(sa & ~sb)), int(np.sum(~sa & sb))
    exito = np.column_stack([sa, sb]).astype(float)
    ic = ic_bootstrap(exito, lambda m: 100 * (m[..., 0].mean(-1) - m[..., 1].mean(-1)),
                      NIVEL_IC, _generador(familia, escenario, ctrl_a, ctrl_b, "exito"))
    filas.append({**base, "criterio": "exito", "prueba": "McNemar mid-p",
                  "n": len(sa), "n_discordantes": n12 + n21,
                  "valor_a": 100 * sa.mean(), "valor_b": 100 * sb.mean(),
                  "estimacion": 100 * (sa.mean() - sb.mean()), "efecto_cliff": np.nan,
                  "nivel_ic": NIVEL_IC, "ic_inf": ic[0], "ic_sup": ic[1],
                  "p": mcnemar_midp(n12, n21)})

    va = a[SUAVIDAD].astype(float).values
    vb = b[SUAVIDAD].astype(float).values
    ambos = sa & sb & ~np.isnan(va) & ~np.isnan(vb)
    xa, xb = va[ambos], vb[ambos]
    n = len(xa)
    p = np.nan
    if n >= N_MIN_WILCOXON and not np.all(xa == xb):
        p = float(wilcoxon(xa, xb, zero_method="pratt").pvalue)
    # Plan 7: bootstrap sobre los casos comunes (los 100), no solo sobre los
    # que tienen exito de ambos; en cada remuestreo, la media en sus casos con
    # exito de ambos.
    ic = (np.nan, np.nan)
    if n >= 2:
        pares = np.column_stack([ambos, np.where(ambos, va - vb, 0.0)]).astype(float)
        ic = ic_bootstrap(pares, _media_con_exito_de_ambos, NIVEL_IC,
                          _generador(familia, escenario, ctrl_a, ctrl_b, "suavidad"))
    filas.append({**base, "criterio": "suavidad", "prueba": "Wilcoxon (signo), casos con exito de ambos",
                  "n": n, "n_discordantes": np.nan,
                  "valor_a": xa.mean() if n else np.nan, "valor_b": xb.mean() if n else np.nan,
                  "estimacion": (xa - xb).mean() if n else np.nan,
                  "efecto_cliff": cliffs_delta(xa, xb),
                  "nivel_ic": NIVEL_IC, "ic_inf": ic[0], "ic_sup": ic[1], "p": p})
    return filas


def analisis_secundario(df):
    """
    Analisis secundario (plan 7) de F1, F2 y F3, cada semilla por separado.
    En F2 se emparejan agentes de la misma regla y la misma semilla.
    """
    ctrls = sorted(df.controlador.unique())
    escs = sorted(solo_familias(df).escenario.unique())
    ppos = [c for c in ctrls if c.startswith("ppo_")]
    filas = []

    if "PID" in ctrls:
        for ppo, esc in product(ppos, escs):
            filas += contraste_por_casos(_casos(df, ppo, esc), _casos(df, "PID", esc),
                                         "F1_ppo_vs_pid", esc, ppo, "PID")

    for m in [p for p in ppos if dominio_de(p) == "mroc_severo"]:
        otros = [p for p in ppos if dominio_de(p) != "mroc_severo"
                 and regla_de(p) == regla_de(m) and semilla_de(p) == semilla_de(m)]
        for otro, esc in product(otros, escs):
            filas += contraste_por_casos(_casos(df, m, esc), _casos(df, otro, esc),
                                         "F2_mroc_vs_otros_ppo", esc, m, otro)

    for ppo in ppos:
        dom = dominio_de(ppo)
        if dom not in escs:
            continue
        for esc in escs:
            if esc != dom:
                filas += contraste_por_casos(_casos(df, ppo, dom), _casos(df, ppo, esc),
                                             "F3_dentro_vs_fuera_dominio", f"{dom} - {esc}",
                                             ppo, ppo)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# HOLM (plan 8) Y CONCLUSIONES
# ---------------------------------------------------------------------------
def corregir_holm(res):
    """Holm (1979) con alfa = ALFA dentro de cada (analisis, familia, criterio)."""
    res = res.copy()
    res["p_holm"] = np.nan
    res["rechaza_holm"] = False
    for _, idx in res.groupby(["analisis", "familia", "criterio"]).groups.items():
        sub = res.loc[idx]
        validos = sub["p"].notna()
        if validos.sum() == 0:
            continue
        rech, p_corr, _, _ = multipletests(sub.loc[validos, "p"].values, alpha=ALFA,
                                           method="holm")
        res.loc[sub.index[validos], "p_holm"] = p_corr
        res.loc[sub.index[validos], "rechaza_holm"] = rech
    return res


def conclusiones_f1(principal):
    """
    Una fila por tipo de PPO: supera, iguala o no concluyente (plan 4), segun
    las p corregidas por Holm. El intervalo al 90 % se informa sin corregir.
    """
    f1 = principal[(principal.familia == "F1_ppo_vs_pid") & (principal.criterio == "exito")]
    filas = []
    for (agente, esc), g in f1.groupby(["a", "escenario"]):
        ni = g[g.prueba.str.startswith("no inferioridad")].iloc[0]
        sup = g[g.prueba.str.startswith("superioridad")].iloc[0]
        if sup.rechaza_holm:
            conclusion = "supera"
        elif ni.rechaza_holm:
            conclusion = "iguala"
        else:
            conclusion = "no concluyente"
        filas.append({"agente": agente, "escenario": esc, "n_semillas": ni.n,
                      "diferencia_exito_pts": ni.estimacion,
                      "ic90_inf_sin_corregir": ni.ic_inf, "ic90_sup_sin_corregir": ni.ic_sup,
                      "p_holm_no_inferioridad": ni.p_holm,
                      "p_holm_superioridad": sup.p_holm, "conclusion": conclusion})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# DESCRIPTIVOS (plan 9) Y RESUMEN POR SEMILLAS (OE5)
# ---------------------------------------------------------------------------
def tabla_descriptiva(rutas_resumen, fallos=()):
    """Media, minimo y maximo sobre las semillas de cada columna de los
    _resumen.csv de mroc/evaluar.py (formato de la Tabla III de [P]). Los
    agentes con fallo declarado entran con 0 % en las columnas de exito y sin
    valor en las demas (plan 11)."""
    res = pd.concat([pd.read_csv(r) for r in rutas_resumen], ignore_index=True)
    escenarios = res.loc[res.controlador == "PID", "escenario"].unique()
    relleno = [{"controlador": a, "escenario": e, "n": 100,
                **{c: 0.0 for c in res.columns if c.startswith("exito_")}}
               for a in fallos if a not in set(res.controlador) for e in escenarios]
    if relleno:
        res = pd.concat([res, pd.DataFrame(relleno)], ignore_index=True)
    res["agente"] = [c if c == "PID" else agente_de(c) for c in res.controlador]
    numericas = [c for c in res.columns if c not in ("controlador", "escenario", "agente", "n")
                 and pd.api.types.is_numeric_dtype(res[c])]
    agg = res.groupby(["agente", "escenario"])[numericas].agg(["mean", "min", "max"])
    agg.columns = [f"{col}_{est}" for col, est in agg.columns]
    agg.insert(0, "n_semillas", res.groupby(["agente", "escenario"]).size())
    return agg.reset_index()


def resumen_semillas(df):
    """
    Exito y variacion de control por agente y escenario: media, desviacion,
    minimo y maximo sobre las semillas (OE5).
    """
    sem = por_semilla(df)
    return sem.groupby(["agente", "escenario"]).agg(
        n_semillas=("controlador", "nunique"),
        exito_media=("exito_pct", "mean"), exito_de=("exito_pct", "std"),
        exito_min=("exito_pct", "min"), exito_max=("exito_pct", "max"),
        suavidad_media=("suavidad", "mean"), suavidad_de=("suavidad", "std"),
        suavidad_min=("suavidad", "min"), suavidad_max=("suavidad", "max"),
    ).reset_index()


# ---------------------------------------------------------------------------
# ESCENARIOS SOLO DESCRIPTIVOS (plan 14, anadido el 25 sep 2026, antes de la
# tanda 1)
# ---------------------------------------------------------------------------
# generico_severe es la condicion severa de [P] (W_20 45 kt, 23 m/s). Se
# evalua y sale en las tablas por escenario (f1_por_escenario,
# tabla_descriptiva, resumen_semillas, exito_por_rango), pero no entra en
# F1-F4, en el analisis secundario ni en las medias de variabilidad_reglas:
# asi los contrastes, las familias de Holm y la potencia son los del plan
# registrado con los 7 escenarios.
#
ESCENARIOS_DESCRIPTIVOS = ("generico_severe",)


def solo_familias(df):
    """Filas de los escenarios que entran en F1-F4 y en el secundario (plan 14)."""
    return df[~df.escenario.isin(ESCENARIOS_DESCRIPTIVOS)]


def main():
    """
    Linea de comandos: escribe en --salida los CSV del docstring del modulo e
    imprime las conclusiones de F1.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, default=Path("datos"),
                    help="carpeta con eval_*_casos.csv y eval_*_resumen.csv")
    ap.add_argument("--salida", type=Path, default=Path("datos"))
    ap.add_argument("--modelos", type=Path, default=Path("modelos"),
                    help="carpeta de los agentes, donde se buscan los fallos declarados (FALLO)")
    args = ap.parse_args()

    casos = sorted(args.datos.glob("eval_*_casos.csv"))
    resumenes = sorted(args.datos.glob("eval_*_resumen.csv"))
    if not casos:
        raise SystemExit(f"No hay eval_*_casos.csv en {args.datos}")
    fallos = fallos_declarados(args.modelos)
    df = completar_agentes(cargar(casos), fallos)
    print(f"{df.controlador.nunique()} controladores, {df.escenario.nunique()} escenarios, "
          f"{len(fallos)} con fallo declarado (0 % de exito)")
    descriptivos = sorted(set(df.escenario) & set(ESCENARIOS_DESCRIPTIVOS))
    if descriptivos:
        print(f"Solo descriptivos, fuera de F1-F4 y del secundario (plan 14): {', '.join(descriptivos)}")

    principal = corregir_holm(analisis_principal(df))
    secundario = corregir_holm(analisis_secundario(df))
    args.salida.mkdir(parents=True, exist_ok=True)
    principal.round(4).to_csv(args.salida / "analisis_principal.csv", index=False)
    conclusiones_f1(principal).round(4).to_csv(args.salida / "conclusiones_f1.csv", index=False)
    f1_por_escenario(df).round(4).to_csv(args.salida / "f1_por_escenario.csv", index=False)
    secundario.round(4).to_csv(args.salida / "analisis_secundario.csv", index=False)
    tabla_descriptiva(resumenes, fallos).round(4).to_csv(args.salida / "tabla_descriptiva.csv", index=False)
    pd.DataFrame({"agente": list(fallos), "motivo": list(fallos.values())}).to_csv(
        args.salida / "fallos.csv", index=False)
    resumen_semillas(df).round(3).to_csv(args.salida / "resumen_semillas.csv", index=False)
    variabilidad_por_regla(df).round(3).to_csv(args.salida / "variabilidad_reglas.csv", index=False)
    from .env import CONFIG_ENTORNO
    from .evaluar import RUTA_TEST_SET
    exito_por_rango(df, casos_fuera_de_rango(RUTA_TEST_SET, CONFIG_ENTORNO)).round(2).to_csv(
        args.salida / "exito_por_rango.csv", index=False)

    concl = conclusiones_f1(principal)
    print(f"\nF1, exito frente al PID (margen de no inferioridad {MARGEN_NI_PUNTOS:g} puntos, "
          f"IC al {100 * NIVEL_IC_NI:.0f} %, Holm):")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(concl.round(2).to_string(index=False))
    print(f"\nPrincipal: {len(principal)} contrastes, {int(principal.rechaza_holm.sum())} "
          f"rechazos tras Holm. Secundario: {len(secundario)} contrastes, "
          f"{int(secundario.rechaza_holm.sum())} rechazos.")


if __name__ == "__main__":
    main()
