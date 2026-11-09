"""
Figuras de datos del capitulo 4 de la memoria (datos del MROC), a partir de los
datos ya generados por el analisis de los METAR y de la densidad:
datos/cobertura_por_anio.csv, datos/viento_procesado.csv (no versionado: lo
regenera python -m mroc.analisis_mroc), datos/percentiles.csv,
datos/eventos_ws.csv y datos/densidad_mensual.csv.

    python -m mroc.figuras_cap4 --memoria ../tfm-mroc-memoria

Escribe figuras/cap4_*.pdf en la carpeta de la memoria y copia alli la figura
del sorteo del viento (figuras/viento_direcciones.png, de figura_viento.py).
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mroc.figuras_cap5 import REJILLA, TINTA, TINTA_2, coma, estilo

AZUL, GRIS = "#2a78d6", "#a8a7a2"
RAMPA = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # rampa ordinal, de claro a oscuro
MESES = ["E", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]


def rejilla(ax, eje="y"):
    ax.grid(axis=eje, color=REJILLA, lw=0.6)
    ax.set_axisbelow(True)


def cobertura(datos, salida):
    c = pd.read_csv(datos / "cobertura_por_anio.csv")
    rec = c.n * c.pct_ds3505 / 100
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.axvspan(2011.5, 2025.5, color=AZUL, alpha=0.08, lw=0)
    ax.text(2018.5, 11.3, "ventana 2012-2025", ha="center", va="top", fontsize=8, color=TINTA_2)
    ax.bar(c.year, rec / 1000, width=0.8, color=GRIS, label="Reconstruidos (IEM_DS3505)")
    ax.bar(c.year, (c.n - rec) / 1000, bottom=rec / 1000, width=0.8, color=AZUL, label="METAR del texto original")
    ax.set_ylabel("Reportes por año (miles)")
    ax.set_xlim(1954, 2027)
    ax.set_ylim(0, 11.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    rejilla(ax)
    fig.tight_layout()
    fig.savefig(salida / "cap4_cobertura.pdf")
    plt.close(fig)


def viento(datos, salida):
    v = pd.read_csv(datos / "viento_procesado.csv", usecols=["year", "valido", "sknt", "drct"], low_memory=False)
    v = v[(v.year >= 2012) & (v.year <= 2025) & v.valido]
    p = pd.read_csv(datos / "percentiles.csv").set_index("metrica")["media"]
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    k = np.arange(1, 41)
    frec = v.sknt.round().value_counts(normalize=True).reindex(k, fill_value=0) * 100
    ax.bar(k, frec, width=0.8, color=AZUL)
    marcas = [(p["viento_sostenido_kt"], "media: día típico"),
              (p["WS_R07_sostenido_kt"], "media con cizalladura"),
              (p["WS_R07_racha_kt"], "media de la racha\ncon cizalladura")]
    for i, (x, txt) in enumerate(marcas):
        ax.axvline(x, color=TINTA, lw=1, ls="--")
        ax.text(x - 0.4 if i == 0 else x + 0.4, frec.max() * 1.42, f"{txt}\n{coma(x, 1)} kt", fontsize=8,
                va="top", ha="right" if i == 0 else "left", color=TINTA)
    ax.set_ylim(0, frec.max() * 1.45)
    ax.set_xlabel("Velocidad del viento sostenido (kt)")
    ax.set_ylabel("Reportes (%)")
    ax.yaxis.set_major_formatter(lambda y, _: coma(y, 0))
    rejilla(ax)
    fig.tight_layout()
    fig.savefig(salida / "cap4_viento.pdf")
    plt.close(fig)
    return v


def rosa(v, salida):
    sector = ((v.drct % 360) / 22.5).round().astype(int) % 16
    clases = pd.cut(v.sknt, [0, 5, 10, 15, 100], labels=["1-5 kt", "6-10 kt", "11-15 kt", "más de 15 kt"])
    t = pd.crosstab(sector, clases, normalize="all").reindex(range(16), fill_value=0) * 100
    theta = np.deg2rad(np.arange(16) * 22.5)
    fig = plt.figure(figsize=(4.2, 4.2))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    base = np.zeros(16)
    for col, color in zip(t.columns, RAMPA):
        ax.bar(theta, t[col], width=np.deg2rad(20), bottom=base, color=color, edgecolor="white", lw=0.8, label=col)
        base += t[col].values
    ax.set_xticks(np.deg2rad([0, 90, 180, 270]), ["N", "E", "S", "O"])
    ax.yaxis.set_major_formatter(lambda y, _: coma(y, 0) + " %")
    ax.tick_params(axis="y", labelsize=7, colors=TINTA_2)
    ax.grid(color=REJILLA, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(salida / "cap4_rosa.pdf", bbox_inches="tight")
    plt.close(fig)


def cizalladura(datos, salida):
    e = pd.read_csv(datos / "eventos_ws.csv", usecols=["valid"])
    t = pd.to_datetime(e.valid, utc=True).dt.tz_convert("America/Costa_Rica")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    a1.bar(range(1, 13), t.dt.month.value_counts().reindex(range(1, 13), fill_value=0), color=AZUL, width=0.75)
    a1.set_xticks(range(1, 13), MESES)
    a1.set_xlabel("Mes")
    a1.set_ylabel("Reportes con cizalladura")
    a2.bar(range(24), t.dt.hour.value_counts().reindex(range(24), fill_value=0), color=AZUL, width=0.75)
    a2.set_xticks(range(0, 24, 3))
    a2.set_xlabel("Hora local (UTC−6)")
    for ax in (a1, a2):
        rejilla(ax)
    fig.tight_layout()
    fig.savefig(salida / "cap4_cizalladura.pdf")
    plt.close(fig)


def densidad(datos, salida):
    d = pd.read_csv(datos / "densidad_mensual.csv")
    media = pd.read_csv(datos / "densidad.csv").set_index("metrica").loc["rho_altura_vuelo", "media"]
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    ax.axhline(media, color=TINTA_2, lw=1, ls="--")
    ax.text(12.3, media, f"media\n{coma(media, 4)}", fontsize=8, va="center", color=TINTA_2)
    ax.plot(d.mes, d.rho_vuelo_media, color=AZUL, lw=2, marker="o", ms=5, mec="white", mew=1.2)
    ax.set_xticks(range(1, 13), MESES)
    ax.set_xlim(0.5, 13.3)
    ax.set_ylim(media * 0.99, media * 1.01)
    lo, hi = (d.rho_vuelo_media.min() / media - 1) * 100, (d.rho_vuelo_media.max() / media - 1) * 100
    ax.text(0.7, media * 1.0085, f"variación mensual: del {coma(lo, 1)} % al +{coma(hi, 1)} % respecto de la media",
            fontsize=8, color=TINTA_2, va="top")
    ax.set_ylabel("Densidad a 100 m (kg/m³)")
    ax.yaxis.set_major_formatter(lambda y, _: coma(y, 3))
    rejilla(ax)
    fig.tight_layout()
    fig.savefig(salida / "cap4_densidad.pdf")
    plt.close(fig)


def perfil(datos, salida):
    """Perfil logaritmico de la MIL-F-8785C (3.7.3.2, p. 51; categoria C, z0 = 0,15 ft)
    anclado en la media del METAR a 10 m del dia tipico."""
    z0 = 0.15 / 3.281
    u10 = pd.read_csv(datos / "percentiles.csv").set_index("metrica").loc["viento_sostenido_kt", "media"]
    h = np.geomspace(1, 150, 200)
    u = u10 * np.log(h / z0) / np.log(10 / z0)
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    ax.plot(u, h, color=AZUL, lw=2)
    puntos = [(20 / 3.281, "a 20 pies, $W_{20}$: fija la intensidad de la turbulencia"),
              (10, "a 10 m: lo que mide el METAR"),
              (100, "a 100 m, altura de vuelo, según el perfil")]
    for hp, txt in puntos:
        up = u10 * np.log(hp / z0) / np.log(10 / z0)
        ax.plot(up, hp, "o", ms=6, color=AZUL, mec="white", mew=1.3)
        ax.text(up + 0.25, hp, f"{txt}: {coma(up, 1)} kt", va="center", fontsize=8, color=TINTA)
    ax.axvline(u10, color=TINTA_2, lw=1, ls="--")
    ax.text(u10 - 0.15, 130, "viento medio de la simulación\n(el valor a 10 m, sin corregir)", ha="right",
            va="top", fontsize=8, color=TINTA_2)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.set_xlim(0, 16)
    ax.set_xlabel("Viento medio (kt), día típico del MROC")
    ax.set_ylabel("Altura sobre el terreno (m)")
    ax.xaxis.set_major_formatter(lambda x, _: coma(x, 0))
    rejilla(ax, "both")
    fig.tight_layout()
    fig.savefig(salida / "cap4_perfil_viento.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memoria", type=Path, default=Path("../tfm-mroc-memoria"))
    ap.add_argument("--datos", type=Path, default=Path("datos"))
    args = ap.parse_args()
    salida = args.memoria / "figuras"
    salida.mkdir(exist_ok=True)
    estilo(args.memoria)
    cobertura(args.datos, salida)
    rosa(viento(args.datos, salida), salida)
    cizalladura(args.datos, salida)
    densidad(args.datos, salida)
    perfil(args.datos, salida)
    shutil.copy(salida / "viento_direcciones.png", salida / "cap4_viento_direcciones.png")
    print("figuras:", sorted(p.name for p in salida.glob("cap4_*")))


if __name__ == "__main__":
    main()
