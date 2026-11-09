"""
Potencia estadistica del plan de analisis registrado (REFERENCIAS_PROTOCOLO.md
9, VERIFICACION.md 29 y 31): con que probabilidad cada contraste detecta una
diferencia real, con las semillas del plan.

    python -m mroc.potencia        # imprime las tablas que citan los documentos
    python -m mroc.potencia --planificacion   # semillas para un estudio futuro (6.6)

Prueba t de una muestra sobre las n semillas (F1, y F2 a F4 sobre las
diferencias emparejadas): t = (media - delta0) / (s / sqrt(n)). Si la media
real es mu y la desviacion real sigma, t sigue una t no central con n - 1
grados de libertad y no centralidad

    lambda = sqrt(n) * (mu - delta0) / sigma,

y la potencia de la prueba unilateral al nivel alfa es

    P(t > t_{1-alfa, n-1}) = 1 - F_{t'(n-1, lambda)}(t_{1-alfa, n-1}),

con t' la t no central. La bilateral suma las dos colas con t_{1-alfa/2}. Con
Holm, el primer paso usa alfa/m, el nivel mas exigente. Es la formula de
statsmodels 0.15.0 (stats/power.py, ttest_power, lineas 117-134, no
centralidad d * sqrt(nobs)); la referencia clasica del analisis de potencia de
la t es Cohen (1988), Statistical Power Analysis for the Behavioral Sciences,
2.a ed. (reed. Routledge 2013, doi:10.4324/9780203771587, Crossref consultado
el 24 sep 2026). tests/verificar.py la compara con statsmodels y con una
simulacion.

El contraste de varianzas (Brown-Forsythe, scipy.stats.levene con
center="median") no tiene formula cerrada: se simula con semilla fija.
"""

import argparse

import numpy as np
from scipy.stats import levene, nct, t as dist_t

N_SEMILLAS = 10                    # plan 1
MARGEN_NI = -5.0                   # plan 4: no inferioridad, en puntos de exito
ALFA = 0.05                        # plan 8
DISPERSIONES = (10.0, 15.0, 25.0)  # desviacion entre semillas, en puntos (propias). La
                                   # mediana en la matriz archivada es 15.65: desviacion del exito
                                   # entre sus 3 semillas por tipo y escenario (FORMULARIO.md D26)
SEMILLA_SIMULACION = 20260924


def potencia_t(mu, delta0, sigma, n, alfa, alternativa="mayor"):
    """
    Potencia de la t de una muestra frente a delta0 (formula del docstring del
    modulo). alternativa: "mayor" (H1: media > delta0) o "bilateral".
    """
    gl = n - 1
    lam = np.sqrt(n) * (mu - delta0) / sigma
    if alternativa == "mayor":
        return float(nct.sf(dist_t.ppf(1 - alfa, gl), gl, lam))
    critico = dist_t.ppf(1 - alfa / 2, gl)
    return float(nct.sf(critico, gl, lam) + nct.cdf(-critico, gl, lam))


def potencia_t_simulada(mu, delta0, sigma, n, alfa, alternativa="mayor", repeticiones=20_000,
                        semilla=SEMILLA_SIMULACION):
    """La misma potencia por simulacion: fraccion de muestras normales en que la t rechaza."""
    x = np.random.default_rng(semilla).normal(mu, sigma, size=(repeticiones, n))
    t = (x.mean(1) - delta0) / (x.std(1, ddof=1) / np.sqrt(n))
    gl = n - 1
    if alternativa == "mayor":
        return float((t > dist_t.ppf(1 - alfa, gl)).mean())
    return float((np.abs(t) > dist_t.ppf(1 - alfa / 2, gl)).mean())


def potencia_brown_forsythe(razon, n, alfa, repeticiones=20_000, semilla=SEMILLA_SIMULACION):
    """
    Potencia simulada de Brown-Forsythe entre dos grupos de n semillas cuando
    la desviacion de uno es `razon` veces la del otro (datos normales).
    """
    rng = np.random.default_rng(semilla)
    p = np.array([levene(rng.normal(0, razon, n), rng.normal(0, 1, n), center="median").pvalue
                  for _ in range(repeticiones)])
    return float((p < alfa).mean())


def tablas(repeticiones_varianza=20_000):
    """
    Las tablas de potencia que citan REFERENCIAS_PROTOCOLO.md 9 y
    VERIFICACION.md 29 y 31, como lista de (titulo, filas).
    """
    n, m_f1 = N_SEMILLAS, 12       # F1: 6 tipos x (no inferioridad + superioridad)
    salida = []
    salida.append(("F1 'iguala' (no inferioridad a -5) si el PPO iguala al PID (mu = 0)", [
        (f"sigma {s:g}", f"sin corregir {100 * potencia_t(0, MARGEN_NI, s, n, ALFA):.1f} %",
         f"Holm 12 {100 * potencia_t(0, MARGEN_NI, s, n, ALFA / m_f1):.1f} %",
         f"Holm 84 (diseno anterior) {100 * potencia_t(0, MARGEN_NI, s, n, ALFA / 84):.1f} %")
        for s in DISPERSIONES]))
    salida.append(("F1 'supera' (superioridad) segun la ventaja real del PPO, Holm 12", [
        (f"sigma {s:g}", *(f"+{d} pts {100 * potencia_t(d, 0, s, n, ALFA / m_f1):.0f} %"
                           for d in (10, 20, 30)))
        for s in DISPERSIONES]))
    salida.append(("F4 regla contra regla, t pareada bilateral, Holm 3 (sigma de las diferencias)", [
        (f"sigma {s:g}", *(f"{d} pts {100 * potencia_t(d, 0, s, n, ALFA / 3, 'bilateral'):.0f} %"
                           for d in (10, 20, 30)))
        for s in DISPERSIONES]))
    salida.append(("Varianzas entre reglas, Brown-Forsythe (simulado), alfa 0.05 y 0.05/3", [
        (f"una desviacion {r:g} veces la otra",
         f"{100 * potencia_brown_forsythe(r, n, ALFA, repeticiones_varianza):.0f} %",
         f"{100 * potencia_brown_forsythe(r, n, ALFA / 3, repeticiones_varianza):.0f} %")
        for r in (1.5, 2.0, 2.5)]))
    return salida


def semillas_necesarias(sigma, alfa, potencia=0.8, delta0=MARGEN_NI):
    """Menor n con el que la no inferioridad (H1: media > delta0) se confirma con la potencia
    pedida si el PPO iguala de verdad al PID (mu = 0)."""
    n = 2
    while potencia_t(0.0, delta0, sigma, n, alfa) < potencia:
        n += 1
    return n


def planificacion(datos="datos"):
    """
    Semillas que necesitaria un estudio futuro para confirmar "iguala" en F1 (apartado 6.6 de
    la memoria), con los 60 agentes como estudio piloto (Colas et al. 2018, pp. 12-13): solo se
    toma la desviacion entre semillas observada (columna desviacion de analisis_principal.csv);
    la diferencia real se fija en 0. Potencia del 80 % (Cohen 1988, p. 56), margen de 5 puntos
    y alfa/12 (primer paso de Holm) o alfa sin corregir.
    """
    import pandas as pd
    a = pd.read_csv(f"{datos}/analisis_principal.csv")
    f1 = a[(a.familia == "F1_ppo_vs_pid") & (a.criterio == "exito")
           & a.prueba.str.startswith("no inferioridad")]
    assert len(f1) == 6
    filas, extra = [], 0
    for _, r in f1.iterrows():
        n12, n1 = semillas_necesarias(r.desviacion, ALFA / 12), semillas_necesarias(r.desviacion, ALFA)
        filas.append((r.a, f"sigma {r.desviacion:.2f}", f"alfa/12: {n12}", f"alfa: {n1}"))
        if not r.rechaza_holm:                  # los cinco tipos no concluyentes
            extra += n12 - N_SEMILLAS
    horas = extra * 27 / 60                     # 27 h de reloj para 60 agentes (memoria, 5.1)
    return filas, extra, horas


def main():
    """Linea de comandos: imprime las tablas de potencia del plan."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeticiones", type=int, default=20_000,
                    help="simulaciones del contraste de varianzas")
    ap.add_argument("--planificacion", action="store_true",
                    help="semillas para un estudio futuro con la dispersion observada")
    args = ap.parse_args()
    if args.planificacion:
        filas, extra, horas = planificacion()
        print("Semillas para confirmar 'iguala' en F1 (potencia 80 %, margen -5)")
        for fila in filas:
            print("  " + " | ".join(fila))
        print(f"  agentes mas para llevar los cinco tipos no concluyentes a su minimo (alfa/12): "
              f"{extra}, unas {horas:.0f} h de reloj ({horas / 24:.1f} dias)")
        return
    print(f"Potencia con {N_SEMILLAS} semillas por tipo de agente (mroc/potencia.py)\n")
    for titulo, filas in tablas(args.repeticiones):
        print(titulo)
        for fila in filas:
            print("  " + " | ".join(fila))
        print()


if __name__ == "__main__":
    main()
