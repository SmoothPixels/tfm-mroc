"""
Densidad real del aire en el MROC a partir de los METAR, para corregir el
`rho` de PyFly.

    python -m mroc.densidad_mroc --csv datos/MROC.csv --salida datos/

MOTIVACION
----------
`pyfly_config.json` trae `"rho": 1.225`, la densidad de la atmosfera estandar
al NIVEL DEL MAR. El MROC esta a 929 m y con las temperaturas del Valle
Central la densidad real es sensiblemente menor. La densidad entra
linealmente en la presion dinamica (q = 0.5 * rho * V^2), asi que afecta
directamente a las fuerzas aerodinamicas y a la autoridad de las superficies
de mando: con menos densidad, la misma deflexion produce menos momento.

Junto con la turbulencia derivada de los METAR, esto hace que el escenario
sea especifico del sitio en DOS dimensiones (viento y densidad), no solo una.

METODO
------
1. Presion de estacion a partir del reglaje altimetrico (QNH) y la elevacion,
   con la relacion barometrica de la atmosfera estandar.
2. Presion de vapor a partir del punto de rocio (forma de Magnus con los
   coeficientes de Alduchov y Eskridge, 1996).
3. Densidad del aire humedo como suma de las densidades parciales de aire
   seco y vapor, cada una con su constante especifica de gas.

El aire humedo es MENOS denso que el seco a igual presion y temperatura
(el vapor de agua pesa menos que el aire), asi que ignorar la humedad
sobreestimaria la densidad. En el Valle Central, con puntos de rocio altos,
no es despreciable.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# ELEVACION DEL AERODROMO
# ---------------------------------------------------------------------------
# AIP de Centroamerica (COCESNA), AD 2.2 MROC, "Elevacion: 929 M (3048 FT)",
# enmienda NON-AIRAC 58/26 efectiva 03 sep 2026 (misma edicion que resolvio
# RUMBO_VERDADERO_PISTA_07 en mroc/analisis_mroc.py; ver VERIFICACION.md
# §2.3). La sensibilidad es baja: 20 m de error mueven la densidad en torno
# al 0.2%; los 8 m frente al valor provisional anterior (921) son
# despreciables.
ELEVACION_MROC_M = 929.0

# Altura nominal de vuelo sobre el terreno usada en el entorno (mroc/env.py),
# que es el valor por defecto h=100 de pyfly.dryden.DrydenGustModel (v0.1.2).
ALTURA_VUELO_NOMINAL_M = 100.0

# Constantes especificas de gas [J/(kg*K)], derivadas de las constantes de la
# formula CIPM-2007 (Picard, Davis, Glaser y Fujii, 2008, Metrologia 45(2),
# 149-155, doi:10.1088/0026-1394/45/2/004, seccion 2.1): R = 8.314472
# J/(mol K) y M_a = 28.96546 g/mol (aire seco con x_CO2 = 0.0004), p. 150;
# M_v = 18.01528 g/mol, p. 151. Estan en el texto, no en la tabla 1 (que es
# la composicion del aire seco); corregido el 24 sep 2026, FORMULARIO.md D18.
R_UNIVERSAL = 8.314472
R_AIRE_SECO = R_UNIVERSAL / 0.02896546   # 287.048
R_VAPOR = R_UNIVERSAL / 0.01801528       # 461.523

# Atmosfera estandar: U.S. Standard Atmosphere, 1976 (NOAA/NASA/USAF,
# NASA-TM-X-74335), que segun su resumen es identica a la de la OACI (1964)
# hasta 32 km y a la ISO (1973) hasta 50 km:
# T0 = 288.15 K, p0 = 1013.25 hPa, g0 = 9.80665 m/s2, R* = 8.31432 J/(mol K)
# (tabla 2, p. 2); gradiente 6.5 K/km (tabla 4, p. 3); M0 = 28.9644 g/mol
# (seccion 1.2.4, p. 9); rho0 = 1.225 kg/m3 (tabla I, p. 52). Verificado en
# el PDF de NTRS el 23 sep 2026 (NOAA, 1976).
T0_ISA = 288.15          # K
GRADIENTE_ISA = 0.0065   # K/m
# g0 * M0 / (R* * L) = 9.80665 * 0.0289644 / (8.31432 * 0.0065) = 5.25588
EXPONENTE_ISA = 9.80665 * 0.0289644 / (8.31432 * GRADIENTE_ISA)

# 1 inHg (convencional) = 3386.389 Pa. NIST SP 811, Apendice B.8.
INHG_A_HPA = 33.86389

# Limites de plausibilidad del QNH: los extremos mundiales de la presion al
# nivel del mar evaluados por la OMM (Records of Weather and Climate Extremes,
# tabla al 31 de julio de 2025, p. 1): minimo 870 hPa (ojo del tifon Tip,
# 12 oct 1979) y maximo por debajo de 750 m, 1083.8 hPa (31 dic 1968). Un QNH
# fuera de ese intervalo es un error del reporte, no una presion posible. En
# 2012-2025 descarta 53 de 129.344 reportes (QNH de 2.0 a 1693 hPa); la media
# de la densidad a 100 m pasa de 1.050073 a 1.050216 kg/m3. El viento ya tenia
# su techo de plausibilidad (mroc/analisis_mroc.py). FORMULARIO.md D19.
QNH_MIN_HPA = 870.0
QNH_MAX_HPA = 1083.8


def presion_estacion_hpa(qnh_hpa, altura_m):
    """
    Presion real en la estacion a partir del reglaje altimetrico.

    El QNH del METAR es el reglaje del altimetro con el que este marca, en
    tierra, la elevacion del aerodromo (OACI, PANS-ABC: "Altimeter sub-scale
    setting to obtain elevation when on the ground"; airservices2026). Como el
    altimetro se gradua con la atmosfera estandar (faa2026, p. 8-10), la
    presion de estacion es la que esa atmosfera da a la elevacion con el QNH
    como presion de referencia (FORMULARIO.md 3.4); el QNH no es la presion
    que mide el barometro. Para la densidad hace falta la presion de estacion.
    """
    return qnh_hpa * (1 - GRADIENTE_ISA * altura_m / T0_ISA) ** EXPONENTE_ISA


def presion_vapor_hpa(t_rocio_c):
    """
    Presion parcial de vapor de agua, forma de Magnus con los coeficientes de
    Alduchov, O. A. y Eskridge, R. E. (1996), "Improved Magnus form
    approximation of saturation vapor pressure", J. Appl. Meteor. 35(4),
    601-609, doi:10.1175/1520-0450(1996)035<0601:IMFAOS>2.0.CO;2 (ec. 21:
    6.1094 exp(17.625 t / (243.04 + t)), en hPa y grados C).

    Evaluada en el punto de rocio da la presion de vapor REAL (por definicion
    de punto de rocio), no la de saturacion a la temperatura del aire.
    """
    return 6.1094 * np.exp(17.625 * t_rocio_c / (t_rocio_c + 243.04))


def densidad_aire_humedo(t_aire_c, t_rocio_c, presion_hpa):
    """
    Densidad del aire humedo [kg/m^3] como suma de las densidades parciales
    de aire seco y vapor, cada una con su constante especifica de gas:

        rho = p_seco / (R_seco * T) + p_vapor / (R_vapor * T)

    Es la forma de gas ideal de la formula CIPM-2007 con factor de
    compresibilidad Z = 1: Picard, A., Davis, R. S., Glaser, M. y Fujii, K.
    (2008), "Revised formula for the density of moist air (CIPM-2007)",
    Metrologia 45(2), 149-155, doi:10.1088/0026-1394/45/2/004, ec. (1),
    p. 150, con dos simplificaciones propias, declaradas: Z = 1 y factor de
    mejora f = 1 (ecs. A1.2 y A1.4, p. 153), con la presion de vapor de
    Magnus en lugar de la ec. A1.1. Efecto conjunto sobre la densidad media a
    100 m de 2012-2025: -0.031 % (1.050216 frente a 1.050540 con la formula
    completa; Z medio 0.99964). Calculado el 24 sep 2026, FORMULARIO.md D18.

    T0 = 273.15 K por definicion (NIST SP 811, 2008, seccion 4.2.1.1).
    """
    T = t_aire_c + 273.15
    e = presion_vapor_hpa(t_rocio_c)
    p_seco = presion_hpa - e
    return (p_seco * 100) / (R_AIRE_SECO * T) + (e * 100) / (R_VAPOR * T)


def f_a_c(f):
    """Fahrenheit a Celsius: t/C = (t/F - 32)/1.8 (NIST SP 811, 2008, Apendice B.8)."""
    return (f - 32.0) * 5.0 / 9.0


def calcular(df, desde=2012, hasta=2025, elevacion_m=ELEVACION_MROC_M):
    """Serie de densidad para la ventana limpia."""
    d = df[(df["year"] >= desde) & (df["year"] <= hasta)].copy()
    d = d.dropna(subset=["tmpf", "dwpf", "alti"])

    # El punto de rocio no puede superar la temperatura del aire; cuando pasa
    # es error de codificacion del METAR de origen. Se recorta en vez de
    # descartar: la diferencia es de decimas y afecta a muy pocos reportes.
    d["t_c"] = f_a_c(d["tmpf"])
    d["td_c"] = np.minimum(f_a_c(d["dwpf"]), d["t_c"])

    d["qnh_hpa"] = d["alti"] * INHG_A_HPA
    # QNH imposibles fuera (ver QNH_MIN_HPA): error de codificacion del reporte.
    d = d[(d["qnh_hpa"] >= QNH_MIN_HPA) & (d["qnh_hpa"] <= QNH_MAX_HPA)].copy()
    d["p_estacion_hpa"] = presion_estacion_hpa(d["qnh_hpa"], elevacion_m)
    d["rho"] = densidad_aire_humedo(d["t_c"], d["td_c"], d["p_estacion_hpa"])

    # Densidad a la altura nominal de vuelo del entorno.
    p_vuelo = presion_estacion_hpa(d["qnh_hpa"],
                                   elevacion_m + ALTURA_VUELO_NOMINAL_M)
    t_vuelo = d["t_c"] - GRADIENTE_ISA * ALTURA_VUELO_NOMINAL_M
    td_vuelo = np.minimum(d["td_c"], t_vuelo)
    d["rho_vuelo"] = densidad_aire_humedo(t_vuelo, td_vuelo, p_vuelo)

    return d


def resumen(d):
    """
    Media y percentiles 5, 50 y 95 de la densidad (superficie y altura de
    vuelo), la presion de estacion, la temperatura y el punto de rocio. En
    las densidades, ademas, la desviacion (%) frente a 1.225 kg/m^3.
    """
    filas = []
    for etiqueta, serie in [("rho_superficie", d["rho"]),
                            ("rho_altura_vuelo", d["rho_vuelo"]),
                            ("presion_estacion_hPa", d["p_estacion_hpa"]),
                            ("temperatura_C", d["t_c"]),
                            ("punto_rocio_C", d["td_c"])]:
        s = serie.dropna()
        fila = {"metrica": etiqueta, "n": len(s), "media": s.mean()}
        for p in [5, 50, 95]:
            fila[f"p{p}"] = np.percentile(s, p)
        filas.append(fila)
    res = pd.DataFrame(filas)
    res["desviacion_vs_1.225"] = np.where(
        res["metrica"].str.startswith("rho"),
        100 * (res["media"] - 1.225) / 1.225, np.nan)
    return res


def main():
    """
    Linea de comandos: escribe --salida/densidad.csv e imprime la densidad
    media, el valor sugerido para pyfly_config.json y la media por mes.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--salida", type=Path, default=Path("datos"))
    ap.add_argument("--desde", type=int, default=2012)
    ap.add_argument("--hasta", type=int, default=2025)
    ap.add_argument("--elevacion", type=float, default=ELEVACION_MROC_M)
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv, low_memory=False,
                     usecols=["valid", "tmpf", "dwpf", "alti"])
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    df["year"] = df["valid"].dt.year
    for c in ["tmpf", "dwpf", "alti"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    d = calcular(df, args.desde, args.hasta, args.elevacion)
    res = resumen(d)
    res.to_csv(args.salida / "densidad.csv", index=False)

    print(f"Elevacion usada: {args.elevacion:.0f} m "
          f"(AIP de Centroamerica, AD 2.2 MROC)\n")
    print(f"=== densidad del aire, ventana {args.desde}-{args.hasta}, "
          f"n={len(d)} ===")
    print(res.round(4).to_string(index=False))

    rho = d["rho"].mean()
    rho_v = d["rho_vuelo"].mean()
    print(f"\nrho medio en superficie   : {rho:.4f} kg/m^3 "
          f"({100*(rho-1.225)/1.225:+.1f}% frente a 1.225)")
    print(f"rho medio a {ALTURA_VUELO_NOMINAL_M:.0f} m sobre el campo: "
          f"{rho_v:.4f} kg/m^3 "
          f"({100*(rho_v-1.225)/1.225:+.1f}% frente a 1.225)")
    print(f"\nValor sugerido para pyfly_config.json: \"rho\": {rho_v:.4f}")

    # Variacion estacional: importa porque los eventos de cizalladura se
    # concentran en la estacion seca.
    print("\n=== rho medio por mes ===")
    porm = d.groupby(d["valid"].dt.month)["rho_vuelo"].mean()
    print(porm.round(4).to_string())
    # Guardada para la figura de la memoria, con el n de cada mes.
    n = d.groupby(d["valid"].dt.month)["rho_vuelo"].size()
    pd.DataFrame({"mes": porm.index, "n": n.values, "rho_vuelo_media": porm.values}).to_csv(
        args.salida / "densidad_mensual.csv", index=False)


if __name__ == "__main__":
    main()
