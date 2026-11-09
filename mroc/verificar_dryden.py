"""
Verificacion de la turbulencia de Dryden con el criterio de Yeager (1998, pp. 35, 53):
en simulaciones largas, la desviacion tipica de cada componente debe coincidir con
la de la norma y la densidad espectral de potencia simulada con la teorica.

Se simula el modelo del trabajo (mroc.dryden_mroc.MROCDrydenGustModel) con la
configuracion de los entornos (paso de 0,01 s, altitud nominal de 100 m, velocidad
nominal de 18 m/s y la envergadura del X8, 2,1 m) para los W_20 de los escenarios.
Teoria: MIL-F-8785C, 3.7.3.4 (p. 53) para sigma y escalas por debajo de 1000 ft, y
3.7.1.2 (p. 47) para los espectros de Dryden (FORMULARIO.md 2.10), en su forma
unilateral (la integral de 0 a infinito vale sigma^2; hoblit1988, pp. 31-32).

    python -m mroc.verificar_dryden --memoria ../tfm-mroc-memoria

Escribe datos/verificacion_dryden.csv y figuras/cap4_verificacion_dryden.pdf.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from mroc.dryden_mroc import MROCDrydenGustModel

DT, H_M, V_MPS, B_M = 0.01, 100.0, 18.0, 2.1   # mroc/env.py; x8_param.mat de PyFly
KT, FT = 0.5144, 3.281                          # los factores de pyfly/dryden.py
N_PASOS, DESCARTE_S = 2_000_000, 300.0          # 20.000 s; se descartan 300 s (>20 constantes de tiempo)
W20_KT = {"MROC, dia tipico": 7.5, "MROC, cizalladura": 13.2, "ligera (norma)": 15.0,
          "MROC, racha": 25.0, "moderada (norma)": 30.0, "severa (norma)": 45.0}
BANDA_HZ = (0.005, 2.0)                         # banda donde se compara el espectro


def teoria(w20_kt):
    """sigma (m/s) y escalas (m) de la MIL-F-8785C por debajo de 1000 ft."""
    h_ft = H_M * FT
    sw = 0.1 * w20_kt * KT
    su = sw / (0.177 + 0.000823 * h_ft) ** 0.4
    lu = h_ft / (0.177 + 0.000823 * h_ft) ** 1.2 / FT
    return {"u": (su, lu), "v": (su, lu), "w": (sw, H_M)}


def psd_teorica(f, comp, sigma, L):
    """Densidad espectral unilateral en Hz: S(f) = 2*pi/V * Phi(Omega), Omega = 2*pi*f/V."""
    om = 2 * np.pi * f / V_MPS
    if comp == "u":
        phi = sigma**2 * 2 * L / np.pi / (1 + (L * om) ** 2)
    else:
        phi = sigma**2 * L / np.pi * (1 + 3 * (L * om) ** 2) / (1 + (L * om) ** 2) ** 2
    return 2 * np.pi / V_MPS * phi


def simular(w20_kt, semilla=0):
    m = MROCDrydenGustModel(dt=DT, b=B_M, h=H_M, V_a=V_MPS, w20_knots=w20_kt)
    m.seed(semilla)
    m.reset()
    m.simulate(N_PASOS)
    return m.vel_lin[:, int(DESCARTE_S / DT):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memoria", type=Path, default=None)
    ap.add_argument("--datos", type=Path, default=Path("datos"))
    args = ap.parse_args()
    filas, espectros = [], {}
    for nombre, w20 in W20_KT.items():
        x = simular(w20)
        th = teoria(w20)
        for k, comp in enumerate("uvw"):
            sigma, L = th[comp]
            f, s = welch(x[k], fs=1 / DT, nperseg=2**16)
            banda = (f >= BANDA_HZ[0]) & (f <= BANDA_HZ[1])
            razon = s[banda] / psd_teorica(f[banda], comp, sigma, L)
            filas.append({"escenario": nombre, "w20_kt": w20, "componente": comp,
                          "sigma_teorica_mps": sigma, "sigma_simulada_mps": x[k].std(),
                          "razon_sigma": x[k].std() / sigma,
                          "razon_psd_mediana": np.median(razon),
                          "razon_psd_p10": np.percentile(razon, 10), "razon_psd_p90": np.percentile(razon, 90)})
            if nombre == "ligera (norma)":
                espectros[comp] = (f, s, psd_teorica(f, comp, sigma, L))
    t = pd.DataFrame(filas)
    t.to_csv(args.datos / "verificacion_dryden.csv", index=False, float_format="%.5g")
    print(t.round(3).to_string(index=False))
    if args.memoria:
        figura(espectros, args.memoria)


def figura(espectros, memoria):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mroc.figuras_cap5 import REJILLA, TINTA, estilo
    estilo(memoria)
    fig, ejes = plt.subplots(1, 3, figsize=(6.3, 2.5), sharey=True)
    for ax, comp, nombre in zip(ejes, "uvw", ("$u_g$, longitudinal", "$v_g$, lateral", "$w_g$, vertical")):
        f, s, th = espectros[comp]
        ok = (f > 0) & (f <= 10)
        ax.loglog(f[ok], s[ok], color="#2a78d6", lw=1, label="simulada")
        ax.loglog(f[ok], th[ok], color=TINTA, lw=1.4, ls="--", label="teórica (MIL-F-8785C)")
        ax.set_title(nombre, fontsize=9.5, color=TINTA)
        ax.set_xlabel("Frecuencia (Hz)")
        ax.grid(color=REJILLA, lw=0.5, which="major")
    ejes[0].set_ylabel("Densidad espectral\n((m/s)²/Hz)")
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(memoria / "figuras" / "cap4_verificacion_dryden.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
