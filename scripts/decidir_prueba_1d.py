"""
Criterio de la prueba 1.d: perfil de hiperparametros de la tanda 1, paper o
sb3 (REFERENCIAS_PROTOCOLO.md 1, registrado el 25 de septiembre de 2026 antes
de lanzar la prueba). Lo llama scripts/prueba_1d.sh al terminar; tambien a mano:

    python scripts/decidir_prueba_1d.py            # modelos/prueba_1d, 5M pasos

Solo lee protocolo.json y entrenamiento.csv de los cuatro agentes; no mira el
conjunto de prueba. De la ultima fila de entrenamiento.csv salen el nivel del
curriculo y tasa_exito_100ep, el exito de los ultimos 100 episodios (la
ventana de SB, EP_INFO_BUF_MAXLEN de mroc/entrenar_ppo.py).

Un agente *termina en nivel 1.0* si su ultima fila tiene nivel 1.0 y lo
alcanzo con margen para que los 100 episodios de la ventana hayan empezado
todos a ese nivel. Con episodios de `episodio_max_pasos` pasos como mucho (2000,
steps_max de config/fixed_wing_config.json) y `n_actores` actores (6), cada
actor termina el episodio en curso en 2000 pasos suyos y despues al menos uno
cada 2000; con ceil(100 / 6) = 17 por actor bastan. Margen: 6 x 2000 x (1 + 17)
= 216.000 pasos.

Regla, por este orden:
  1. Si algun sb3 tiene FALLO (plan 11) o no termina en nivel 1.0: PARAR. No
     se aplica la regla y se decide a mano antes de la tanda 1, sea cual sea el
     resultado del perfil paper.
  2. Si en las dos semillas el paper termina en nivel 1.0 con
     tasa_exito_100ep igual o mayor que la del sb3 de la misma semilla: PAPER.
     El empate lo gana el perfil del articulo. Un paper con FALLO no cumple.
  3. Si no: SB3.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

SEMILLAS = (0, 1)
PERFILES = ("paper", "sb3")
ESCENARIO = "sin_turbulencia"
REGLA = "paper"
CONFIG = Path("config/fixed_wing_config.json")


def nombre(perfil, semilla):
    """Carpeta del agente, como la nombra scripts/prueba_1d.sh."""
    return f"ppo_{perfil}_sin_turbulencia_s{semilla}"


def leer(carpeta, perfil, semilla, pasos):
    """
    Estado final de un agente: {"fallo": True} si tiene FALLO; si no, su
    nivel y exito finales, los pasos desde que llego a nivel 1.0 y el margen
    exigido. Sale con error si el agente no ha terminado o no es del diseno
    registrado.
    """
    if (carpeta / "FALLO").exists():
        return {"fallo": True}
    if not (carpeta / "modelo.zip").exists():
        sys.exit(f"{carpeta} no ha terminado (sin modelo.zip ni FALLO)")
    p = json.loads((carpeta / "protocolo.json").read_text())
    config = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    pedido = {"perfil_hiperparametros": perfil, "escenario": ESCENARIO,
              "semilla": semilla, "pasos_totales": pasos}
    distintos = {k: (p.get(k), v) for k, v in pedido.items() if p.get(k) != v}
    if p.get("curriculo", {}).get("regla") != REGLA:
        distintos["regla"] = (p.get("curriculo", {}).get("regla"), REGLA)
    if p.get("configuracion_entorno", {}).get("sha256") != config:
        distintos["configuracion"] = "no es la de config/fixed_wing_config.json"
    if p.get("codigo") is None or p["codigo"]["cambios_sin_commit_en_congelados"]:
        distintos["codigo"] = "sin commit o con cambios sin commit en archivos congelados"
    if distintos:
        sys.exit(f"{carpeta} no es del diseno registrado (tiene, pedido): {distintos}")

    with open(carpeta / "entrenamiento.csv", newline="") as f:
        filas = list(csv.DictReader(f))
    ultima = filas[-1]
    nivel = float(ultima["nivel_curriculo"])
    llego = next((int(r["pasos"]) for r in filas if float(r["nivel_curriculo"]) >= 1.0), None)
    n_actores = p["hiperparametros"]["n_actores"]
    ventana = p["curriculo"]["ventana_episodios"]
    margen = n_actores * p["episodio_max_pasos"] * (1 + math.ceil(ventana / n_actores))
    desde = int(ultima["pasos"]) - llego if llego is not None else None
    return {"fallo": False, "commit": p["codigo"]["commit"], "pasos": int(ultima["pasos"]),
            "nivel": nivel, "exito": float(ultima["tasa_exito_100ep"]),
            "desde_nivel_1": desde, "margen": margen,
            "cumple_nivel": nivel >= 1.0 and desde is not None and desde >= margen}


def decidir(a):
    """Aplica la regla del docstring a {(perfil, semilla): estado}; devuelve (decision, motivo)."""
    for s in SEMILLAS:
        sb3 = a[("sb3", s)]
        if sb3["fallo"] or not sb3["cumple_nivel"]:
            que = "tiene FALLO" if sb3["fallo"] else "no termina en nivel 1.0"
            return "PARAR", (f"sb3 semilla {s} {que}: no se aplica la regla; "
                             "se decide a mano antes de la tanda 1")
    for s in SEMILLAS:
        paper, sb3 = a[("paper", s)], a[("sb3", s)]
        if paper["fallo"] or not paper["cumple_nivel"]:
            que = "tiene FALLO" if paper["fallo"] else "no termina en nivel 1.0"
            return "SB3", f"paper semilla {s} {que}"
        if paper["exito"] < sb3["exito"]:
            return "SB3", (f"paper semilla {s} termina con exito {paper['exito']:.2f}, "
                           f"menor que sb3 ({sb3['exito']:.2f})")
    return "PAPER", "paper termina en nivel 1.0 con exito >= sb3 en las dos semillas"


def main():
    """Linea de comandos: tabla de los cuatro agentes y la decision."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", type=Path, default=Path("modelos/prueba_1d"))
    ap.add_argument("--pasos", type=int, default=5_000_000,
                    help="presupuesto registrado; otro valor solo para probar el script")
    args = ap.parse_args()

    a = {(pf, s): leer(args.modelos / nombre(pf, s), pf, s, args.pasos)
         for s in SEMILLAS for pf in PERFILES}
    commits = {e["commit"] for e in a.values() if not e["fallo"]}
    if len(commits) > 1:
        sys.exit(f"Los agentes se entrenaron con commits distintos: {sorted(commits)}")

    print("Prueba 1.d (REFERENCIAS_PROTOCOLO.md 1): ultima fila de entrenamiento.csv")
    print(f"{'agente':<34} {'pasos':>9} {'nivel':>6} {'exito':>6} {'a nivel 1.0 desde':>18}")
    for (pf, s), e in a.items():
        if e["fallo"]:
            print(f"{nombre(pf, s):<34} FALLO declarado (plan 11)")
            continue
        desde = f"{e['desde_nivel_1']:,} pasos" if e["desde_nivel_1"] is not None else "nunca"
        print(f"{nombre(pf, s):<34} {e['pasos']:>9,} {e['nivel']:>6.2f} {e['exito']:>6.2f} "
              f"{desde:>18}")
    margen = next((e["margen"] for e in a.values() if not e["fallo"]), None)
    if margen is not None:
        print(f"Margen para que la ventana de 100 episodios sea toda a nivel 1.0: {margen:,} pasos")
    decision, motivo = decidir(a)
    print(f"\nDECISION: {decision} ({motivo})")
    if args.pasos != 5_000_000:
        print("AVISO: presupuesto distinto del registrado; solo vale como prueba del script")


if __name__ == "__main__":
    main()
