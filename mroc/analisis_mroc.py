"""
Diagnostico de cobertura y analisis de viento del archivo METAR del MROC
descargado de Iowa Environmental Mesonet.

    python -m mroc.analisis_mroc --csv MROC.csv --salida datos/

Produce:
  - cobertura_por_anio.csv   : diagnostico que justifica la ventana de analisis
  - viento_procesado.csv     : serie limpia con componentes respecto a pista 07
  - percentiles.csv          : escenarios para configurar Dryden
  - eventos_ws.csv           : reportes con cizalladura declarada en pista 07
  - sensibilidad_rumbo.csv   : percentiles de la cruzada segun el rumbo supuesto
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# RUMBO VERDADERO DE LA PISTA 07
# ---------------------------------------------------------------------------
# El designador "07" es magnetico y redondeado a la decena. La direccion del
# viento en METAR es referida al norte verdadero, asi que hay que usar el
# rumbo verdadero de la pista.
#
# FUENTES CONSULTADAS (septiembre de 2026):
#
#   69.1 deg  AirportGuide (SJO), alineacion verdadera; declara variacion
#             magnetica 2.9 W segun WMM2020
#   69.3 deg  Carta SID NANJO del AIP de Centroamerica (COCESNA), "derrota
#             verdadera" de salida desde la pista 07.
#   69.0 deg  AIP de Centroamerica (COCESNA), AD 2.12 MROC, tabla de
#             caracteristicas fisicas de pista: RWY 07 "069 GEO / 071.41 MAG".
#             Enmienda NON-AIRAC 58/26, efectiva 03 SEP 2026.
#             https://www.cocesna.org/aipca/AIP_2658/Eurocontrol/COCESNA/2026-09-03-NON%20AIRAC/html/eAIP/ES-AD-2.MROC-es-ES.html#MROC-AD-2.12
#             Es la fuente oficial: la propia tabla AD 2.12, no un
#             agregador ni una carta de procedimiento derivada.
#   71.0 deg  SkyVector, rumbo verdadero de la 07
#
# AirportGuide y las dos del AIP (SID NANJO y AD 2.12) coinciden en
# 69.0-69.3; SkyVector da 71.0.
#
# Sensibilidad real, medida sobre la ventana 2012-2025 (n=119.326):
#
#   rumbo    p95 de la componente cruzada    diferencia frente a 70.0 (valor redondeado)
#   63.0            10.06 kt                      +16.2%
#   69.0             8.76 kt                       +1.1%
#   69.1             8.74 kt                       +0.9%
#   69.3             8.72 kt                       +0.7%
#   70.0             8.66 kt                        ---
#   71.0             8.57 kt                       -1.0%
#   77.0             7.50 kt                      -13.4%
#
# El rango amplio 63-77 (+-7 grados) mueve el p95 hasta un 16 %. Con las
# fuentes consultadas, el rumbo verdadero esta entre 69.0 y 71.0, y en ese
# rango el p95 varia alrededor de un 2 %, asi que el parametro queda bien
# acotado. La tabla de arriba compara contra 70.0, el valor redondeado;
# `sensibilidad_rumbo` compara contra el adoptado, 69.0.
#
#
# Adoptado 69.0 (AD 2.12, ver arriba). No afecta los escenarios de
# entrenamiento (`ESCENARIOS` en mroc/dryden_mroc.py usa el viento sostenido,
# no la componente cruzada), solo este analisis de riesgo de cruzada.
RUMBO_VERDADERO_PISTA_07 = 69.0

# Valores alternativos para el analisis de sensibilidad.
RUMBOS_CANDIDATOS = {
    "airportguide": 69.1,
    "aip_sid_nanjo": 69.3,
    "aip_ad212": 69.0,
    "guia_previa_70": 70.0,
    "skyvector": 71.0,
}

# Altura normalizada de medida del viento en superficie: 10 m sobre el terreno.
# OMM-N.° 8, Guia de instrumentos y metodos de observacion, Vol. I, edicion
# 2024, cap. 5, seccion 5.9.2, p. 234: "La exposicion normalizada de los
# instrumentos de viento sobre terreno abierto llano se efectua a 10 m por
# encima del suelo". Verificado en el PDF el 23 sep 2026 (OMM,
# 2024).
ALTURA_ANEMOMETRO_M = 10.0

# Rugosidad del perfil de viento medio de la MIL-F-8785C, 3.7.3.2 (p. 51):
# z0 = 0.15 ft para las fases de vuelo de categoria C (despegue, aproximacion
# y aterrizaje), donde se declara la cizalladura WS R07; 2.0 ft en las demas.
Z0_CATEGORIA_C_M = 0.15 * 0.3048   # 0.04572 m

# Techo de plausibilidad fisica para viento sostenido en superficie en el
# Valle Central. Por encima de esto son errores de codificacion del METAR
# de origen, no viento real. Ver documentacion de control de calidad abajo.
# Decision propia, sin referencia externa. Justificacion empirica (notas
# del archivo METAR, abajo): los 34 reportes por encima en 2012-2025 son errores de codificacion
# identificables (grupos de viento de 6 digitos, o falta del sufijo KT que el
# parser convierte de m/s dando valores no enteros). El techo no mueve el p95;
# solo recorta el maximo y los percentiles extremos.
MAX_SKNT_PLAUSIBLE = 40.0

# Todas las variantes con que el MROC declara cizalladura en pista 07
RE_WS_R07 = re.compile(r'\bWS\s+(R07|RWY07|RWY\s*07)\b')


def cargar(ruta):
    """Lee el CSV de IEM con `valid` en UTC, el año y las columnas numericas."""
    df = pd.read_csv(ruta, low_memory=False)
    df['valid'] = pd.to_datetime(df['valid'], utc=True)
    df['year'] = df['valid'].dt.year
    for c in ['drct', 'sknt', 'gust', 'tmpf', 'dwpf', 'alti',
              'peak_wind_gust', 'peak_wind_drct']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def etiquetar(df):
    """Marca procedencia, casos no direccionales y control de calidad."""
    df = df.copy()
    m = df['metar'].fillna('')

    # Reportes reconstruidos por IEM a partir del NCEI ISD (formato DS3505).
    # No son texto METAR original: IEM los sintetiza. Se reconocen por el
    # marcador IEM_DS3505 y por llevar AUTO y RMK inventados.
    df['ds3505'] = m.str.contains('IEM_DS3505')

    # La calma se codifica 00000KT -> drct=0, sknt=0. No es viento del norte.
    df['calma'] = (df['sknt'] == 0)
    df['vrb'] = m.str.contains('VRB')

    # Control de calidad: errores de codificacion en el METAR de origen.
    # Dos modos identificados en 2012-2025:
    #   a) grupo de viento de 6 digitos (ej. 110057KT, 120190KT): el parser
    #      toma 3 digitos de rumbo y 3 de velocidad, produciendo valores
    #      imposibles de 45 a 190 kt (20 reportes).
    #   De los 34 reportes por encima del techo (40,8 a 190 kt), los otros 14
    #   son del modo b) o erratas sueltas de grupos de 5 digitos (ej. 27994KT).
    #   b) falta el sufijo KT (ej. 07019G30): el parser asume m/s y multiplica
    #      por 1.944. Se reconocen por dar velocidades no enteras
    #      (36.93 = 19 m/s, 38.88 = 20 m/s, 50.54 = 26 m/s).
    df['qc_viento'] = df['sknt'] <= MAX_SKNT_PLAUSIBLE

    df['valido'] = (df['drct'].notna() & df['sknt'].notna()
                    & ~df['calma'] & ~df['vrb'] & df['qc_viento'])

    df['ws_r07'] = m.apply(lambda x: bool(RE_WS_R07.search(x)))
    return df


def cobertura(df):
    """Diagnostico por año que justifica la eleccion de la ventana."""
    def pct(s):
        return 100 * s.mean()

    def res_dir(s, mod):
        v = s.dropna()
        v = v[v > 0]
        return np.nan if len(v) == 0 else 100 * (v % mod == 0).mean()

    g = df.groupby('year')
    out = pd.DataFrame({
        'n': g.size(),
        'pct_ds3505': g['ds3505'].apply(pct),
        'pct_con_racha': g['gust'].apply(lambda s: 100 * s.notna().mean()),
        'pct_con_altimetro': g['alti'].apply(lambda s: 100 * s.notna().mean()),
        'pct_dir_mult45': g['drct'].apply(lambda s: res_dir(s, 45)),
        'pct_dir_mult10': g['drct'].apply(lambda s: res_dir(s, 10)),
        'n_ws_r07': g['ws_r07'].sum(),
        'n_qc_descartados': g['qc_viento'].apply(lambda s: (~s).sum()),
    })

    # Intervalo modal entre reportes
    interv = []
    for _, sub in df.groupby('year'):
        d = sub.sort_values('valid')['valid'].diff().dt.total_seconds().div(60)
        # Sin duplicados ni huecos de mas de 400 min (datos ausentes, no el
        # intervalo de reporte, que es de 60 o 180 min). Umbral propio.
        d = d[(d > 0) & (d < 400)].dropna()
        interv.append(d.median() if len(d) else np.nan)
    out['intervalo_mediano_min'] = interv
    return out.round(1)


def componentes(df, rumbo=RUMBO_VERDADERO_PISTA_07):
    """
    Componentes del viento respecto al rumbo verdadero `rumbo` de la pista:
    cruzada (con signo y en valor absoluto), de frente y cruzada de la racha.
    Sin racha, o con una racha por encima de 1.5 * MAX_SKNT_PLAUSIBLE, la
    cruzada de la racha es la del viento sostenido. El 1.5 (60 kt) es una
    decision propia, como el techo del sostenido: una racha mayor en el Valle
    Central se trata como error de codificacion.
    """
    df = df.copy()
    rel = np.deg2rad(df['drct'] - rumbo)
    df['cruzado_kt'] = df['sknt'] * np.sin(rel)
    df['cruzado_abs_kt'] = df['cruzado_kt'].abs()
    df['frente_kt'] = df['sknt'] * np.cos(rel)
    df['cruzado_racha_abs_kt'] = np.where(
        df['gust'].notna() & (df['gust'] <= MAX_SKNT_PLAUSIBLE * 1.5),
        (df['gust'] * np.sin(rel)).abs(),
        df['cruzado_abs_kt'])
    return df


def w20_desde_superficie(v_kt, altura_sensor_m=ALTURA_ANEMOMETRO_M):
    """
    Viento en superficie -> W_20 (viento a 20 pies) que exige Dryden.

    Perfil de viento medio de la MIL-F-8785C, 3.7.3.2 (p. 51), categoria C:
    u(h) = u20 ln(h/z0) / ln(20/z0), z0 = 0.15 ft; factor 10 m -> 20 ft 0.908.
    Decision propia (Bøhn et al., 2019, fijan W_20 sin convertir alturas);
    se descarto la ley de potencia 1/7 de Peterson y Hennessey (1978). El
    perfil supone terreno llano; el Valle Central tiene orografia compleja.
    """
    return v_kt * np.log(6.096 / Z0_CATEGORIA_C_M) / np.log(altura_sensor_m / Z0_CATEGORIA_C_M)


def percentiles(df, desde=2012, hasta=2025):
    """
    Percentiles del viento valido de la ventana `desde`-`hasta` (sostenido,
    cruzado y cruzado de racha) y de los reportes con cizalladura declarada
    en la pista 07 que pasan el control de calidad, con el W_20 equivalente
    a cada media.
    """
    en_ventana = (df['year'] >= desde) & (df['year'] <= hasta)
    v = df[en_ventana & df['valido']]
    # Los eventos WS usan la misma ventana que el resto. Hasta el 23 sep 2026
    # no se filtraban por ano e incluian 22 reportes de 2026, un ano
    # incompleto (VERIFICACION.md seccion 17).
    e = df[en_ventana & df['ws_r07'] & df['qc_viento']]

    filas = []
    for etiqueta, serie in [('viento_sostenido_kt', v['sknt']),
                            ('cruzado_abs_kt', v['cruzado_abs_kt']),
                            ('cruzado_racha_abs_kt', v['cruzado_racha_abs_kt'])]:
        s = serie.dropna()
        fila = {'metrica': etiqueta, 'n': len(s), 'media': s.mean()}
        for p in [50, 75, 90, 95, 99]:
            fila[f'p{p}'] = np.percentile(s, p)
        filas.append(fila)

    # Escenario severo anclado en eventos de cizalladura declarados, no en un
    # percentil arbitrario.
    for etiqueta, serie in [('WS_R07_sostenido_kt', e['sknt']),
                            ('WS_R07_racha_kt', e['gust'])]:
        s = serie.dropna()
        if len(s) == 0:
            continue
        fila = {'metrica': etiqueta, 'n': len(s), 'media': s.mean()}
        for p in [50, 75, 90, 95, 99]:
            fila[f'p{p}'] = np.percentile(s, p)
        filas.append(fila)

    res = pd.DataFrame(filas)
    res['W_20_equivalente_media'] = w20_desde_superficie(res['media'])
    return res


def sensibilidad_rumbo(df, desde=2012, hasta=2025, rumbos=None):
    """
    Como cambian los percentiles de la componente cruzada con el rumbo
    supuesto de la pista. Sirve para acotar el efecto de la incertidumbre en
    RUMBO_VERDADERO_PISTA_07 sin tener que reejecutar todo el analisis.
    """
    if rumbos is None:
        rumbos = dict(RUMBOS_CANDIDATOS)
        rumbos.update({"extremo_bajo": 63.0, "extremo_alto": 77.0})

    base = df[(df['year'] >= desde) & (df['year'] <= hasta) & df['valido']]
    filas = []
    for etiqueta, r in sorted(rumbos.items(), key=lambda kv: kv[1]):
        c = componentes(base, rumbo=r)['cruzado_abs_kt'].dropna()
        fila = {'fuente': etiqueta, 'rumbo_deg': r, 'n': len(c),
                'media': c.mean()}
        for p in [50, 90, 95, 99]:
            fila[f'p{p}'] = np.percentile(c, p)
        filas.append(fila)

    res = pd.DataFrame(filas)
    ref = res.loc[res['rumbo_deg'] == RUMBO_VERDADERO_PISTA_07, 'p95']
    if len(ref):
        res['dif_p95_pct'] = 100 * (res['p95'] - ref.iloc[0]) / ref.iloc[0]
    return res


def main():
    """
    Linea de comandos: escribe en --salida los CSV del docstring del modulo
    y sensibilidad_rumbo.csv, e imprime cada resumen.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--salida', type=Path, default=Path('datos'))
    ap.add_argument('--desde', type=int, default=2012)
    ap.add_argument('--hasta', type=int, default=2025)
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    df = componentes(etiquetar(cargar(args.csv)))

    cob = cobertura(df)
    cob.to_csv(args.salida / 'cobertura_por_anio.csv')
    print('=== cobertura por año ===')
    print(cob.to_string())

    df.to_csv(args.salida / 'viento_procesado.csv', index=False)

    pct = percentiles(df, args.desde, args.hasta)
    pct.to_csv(args.salida / 'percentiles.csv', index=False)
    print(f'\n=== percentiles, ventana {args.desde}-{args.hasta} ===')
    print(pct.round(2).to_string(index=False))

    sens = sensibilidad_rumbo(df, args.desde, args.hasta)
    sens.to_csv(args.salida / 'sensibilidad_rumbo.csv', index=False)
    print('\n=== sensibilidad al rumbo verdadero de la pista ===')
    print(sens.round(3).to_string(index=False))

    ws = df[df['ws_r07'] & (df['year'] >= args.desde) & (df['year'] <= args.hasta)]
    ws.to_csv(args.salida / 'eventos_ws.csv', index=False)
    print(f'\n=== cizalladura declarada en pista 07: {len(ws)} reportes ===')
    print('años:', ws['year'].min(), '-', ws['year'].max())
    print('\npor mes:')
    print(ws['valid'].dt.month.value_counts().sort_index().to_string())
    print('\npor hora UTC:')
    print(ws['valid'].dt.hour.value_counts().sort_index().to_string())


if __name__ == '__main__':
    main()
