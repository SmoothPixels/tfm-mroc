"""
Animacion de las tres formas de sortear el viento medio (VERIFICACION.md 18).

    python -m mroc.figura_viento            -> ../tfm-mroc-memoria/figuras/viento_direcciones.gif y .png

El GIF (presentacion) lleva titulo propio. El PNG (memoria) no: segun las
instrucciones del TFE y la guia APA de UNIR, numero y titulo van encima de la
figura en el documento y la fuente debajo, en el pie.

Cada columna es un esquema; arriba, la direccion vista desde arriba (norte
arriba, este a la derecha); abajo, la inclinacion vista de lado. Cada fotograma
anade un sorteo y deja su punta marcada, de modo que se va viendo la
distribucion completa.

  - PyFly (entrenamiento anterior): formula de Wind.reset, pyfly.py lineas
    678-684; todas las direcciones y una componente descendente grande.
  - Casos del paper: los 300 vientos reales de [C-test-cond]; casi
    horizontales y solo hacia el noreste.
  - Propuesta: horizontal y direccion uniforme (MROCFixedWingEnv).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

# Colores distinguibles con daltonismo y con contraste suficiente sobre fondo
# claro; los textos van en negro.
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
REJILLA = "#dcdbd6"
COLORES = ["#2a78d6", "#eb6834", "#1baf7a"]

N_FOTOGRAMAS = 60


def sorteo_pyfly(rng, n):
    """
    `n` direcciones unitarias (n, e, d) con la formula de Wind.reset de
    PyFly (pyfly.py, lineas 678-684); la componente d nunca es negativa.
    """
    w_n = rng.uniform(-1, 1, n)
    w_e = rng.uniform(-1, 1, n) * np.sqrt(1 - w_n ** 2)
    w_d = np.sqrt(np.clip(1 - w_n ** 2 - w_e ** 2, 0, None))
    return np.column_stack([w_n, w_e, w_d])


def vientos_paper(rng, n):
    """
    `n` direcciones unitarias tomadas al azar de los 300 vientos de los
    casos light, moderate y severe de [C-test-cond].
    """
    import gym_fixed_wing
    base = Path(gym_fixed_wing.__file__).parent / "examples" / "test_sets"
    w = []
    for cond in ("light", "moderate", "severe"):
        casos = np.load(base / f"test_set_wind_{cond}_step20-20-3.npy", allow_pickle=True)
        w += [[c["state"]["wind_n"], c["state"]["wind_e"], c["state"]["wind_d"]] for c in casos]
    w = np.array(w)
    w = w / np.linalg.norm(w, axis=1, keepdims=True)
    return w[rng.permutation(len(w))[:n]]


def sorteo_propuesta(rng, n):
    """`n` direcciones horizontales con rumbo uniforme en [0, 2*pi), como MROCFixedWingEnv."""
    r = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([np.cos(r), np.sin(r), np.zeros(n)])


ESQUEMAS = [
    ("Antes: sorteo de PyFly", "todas las direcciones\n62 % hacia abajo de media", sorteo_pyfly),
    ("Casos de prueba del paper", "solo hacia el noreste\n8° hacia abajo de media", vientos_paper),
    ("Propuesta", "todas las direcciones\nhorizontal (0°)", sorteo_propuesta),
]


def preparar_eje_superior(ax):
    """Eje de la vista desde arriba: circulo unidad, cruz y puntos cardinales."""
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color=REJILLA, lw=1)
    ax.plot([-1, 1], [0, 0], color=REJILLA, lw=0.8)
    ax.plot([0, 0], [-1, 1], color=REJILLA, lw=0.8)
    for x, y, txt in [(0, 1.14, "N"), (1.14, 0, "E"), (0, -1.14, "S"), (-1.14, 0, "O")]:
        ax.text(x, y, txt, ha="center", va="center", color=TINTA_2, fontsize=9)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def preparar_eje_lateral(ax):
    """Eje de la vista de lado: la horizontal y la vertical hacia abajo."""
    ax.plot([0, 1.05], [0, 0], color=REJILLA, lw=1)
    ax.text(1.13, 0, "horizontal", ha="left", va="center", color=TINTA_2, fontsize=8)
    ax.text(0.02, -1.08, "hacia abajo", ha="left", va="center", color=TINTA_2, fontsize=8)
    ax.plot([0, 0], [0.05, -1.0], color=REJILLA, lw=0.8)
    ax.set_xlim(-0.1, 1.5)
    ax.set_ylim(-1.15, 0.2)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    """Linea de comandos: escribe en --salida el GIF y el PNG del docstring del modulo."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, default=Path("../tfm-mroc-memoria/figuras"))
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.semilla)
    vientos = [f(rng, N_FOTOGRAMAS) for _, _, f in ESQUEMAS]

    fig, ejes = plt.subplots(2, 3, figsize=(9, 5.6), dpi=100,
                             gridspec_kw={"height_ratios": [1.25, 1]})
    fig.patch.set_facecolor(SUPERFICIE)
    titulos = [
        fig.text(0.5, 0.965, "Dirección del viento medio en cada episodio",
                 ha="center", color=TINTA, fontsize=13, weight="bold"),
        fig.text(0.5, 0.925, "Arriba: vista desde arriba.  Abajo: inclinación vista de lado.  "
                 "La fuerza es la del escenario en los tres casos.",
                 ha="center", color=TINTA_2, fontsize=9),
    ]

    artistas = []
    for k, (titulo, nota, _) in enumerate(ESQUEMAS):
        sup, lat = ejes[0, k], ejes[1, k]
        preparar_eje_superior(sup)
        preparar_eje_lateral(lat)
        sup.set_title(titulo, color=TINTA, fontsize=11, pad=14)
        lat.text(0.68, 0.16, nota, ha="center", va="bottom", color=TINTA_2, fontsize=8.5)
        c = COLORES[k]
        puntos_sup = sup.scatter([], [], s=14, color=c, alpha=0.35, linewidths=0)
        puntos_lat = lat.scatter([], [], s=14, color=c, alpha=0.35, linewidths=0)
        flecha_sup = sup.annotate("", xy=(0, 0), xytext=(0, 0),
                                  arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2))
        flecha_lat = lat.annotate("", xy=(0, 0), xytext=(0, 0),
                                  arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2))
        artistas.append((puntos_sup, puntos_lat, flecha_sup, flecha_lat))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.02, hspace=0.12, wspace=0.08)

    def dibujar(i):
        for k, (ps, pl, fs, fl) in enumerate(artistas):
            w = vientos[k][: i + 1]
            este, norte = w[:, 1], w[:, 0]
            horiz, abajo = np.hypot(w[:, 0], w[:, 1]), w[:, 2]
            ps.set_offsets(np.column_stack([este, norte]))
            pl.set_offsets(np.column_stack([horiz, -abajo]))
            fs.xy = (este[-1], norte[-1])
            fl.xy = (horiz[-1], -abajo[-1])
        return [a for grupo in artistas for a in grupo]

    anim = FuncAnimation(fig, dibujar, frames=N_FOTOGRAMAS, interval=150, blit=False)
    ruta_gif = args.salida / "viento_direcciones.gif"
    anim.save(ruta_gif, writer=PillowWriter(fps=7))
    dibujar(N_FOTOGRAMAS - 1)
    for t in titulos:
        t.remove()
    fig.set_size_inches(9, 5.1)
    fig.subplots_adjust(top=0.93)
    ruta_png = args.salida / "viento_direcciones.png"
    fig.savefig(ruta_png, facecolor=SUPERFICIE)
    print(f"listo: {ruta_gif} y {ruta_png}")


if __name__ == "__main__":
    main()
