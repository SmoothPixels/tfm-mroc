"""
Estado del reentrenamiento por tandas (VERIFICACION.md 21).

    python -m mroc.progreso                  # todos los agentes de modelos/
    python -m mroc.progreso --semillas 0 1 2 # solo los de esas semillas

Lee los logs de modelos/entrenar_<nombre>.log (una linea de progreso cada
15.360 pasos con el perfil paper) y la presencia de los resultados de evaluacion en datos/. Para
cada agente muestra el porcentaje de pasos, la tasa de exito y el nivel de
curriculo de la ultima linea, el tiempo que le queda estimado y si ya esta
evaluado.
"""

import argparse
import re
from pathlib import Path

DOMINIOS = ("sin_turbulencia", "generico_light", "mroc_severo")
PREFIJOS = ("ppo", "ppo_prog")

_TOTAL = re.compile(r"Entrenando \S+: ([\d,]+) pasos")
_LINEA = re.compile(r"^\s*(\d+) pasos\s+(\d+) s\s+exito=([\d.]+)\s+curriculo=([\d.]+)", re.M)
_LISTO = re.compile(r"Listo en ([\d.]+) min")


def esperados(semillas):
    """Los 6 agentes de cada semilla, como los nombra scripts/lote_reentrenamiento.sh."""
    return [f"{p}_{d}_s{s}" for s in semillas for p in PREFIJOS for d in DOMINIOS]


def estado(nombre, modelos=Path("modelos"), datos=Path("datos")):
    """
    Estado de un agente (pendiente, entrenando, terminado, evaluando, evaluado
    o fallo, si tiene un fallo declarado), con el porcentaje de pasos, el exito
    y el curriculo de la ultima linea de su log y los minutos que le quedan.
    """
    log = modelos / f"entrenar_{nombre}.log"
    fila = {"agente": nombre, "estado": "pendiente", "pct": 0.0, "exito": None,
            "curriculo": None, "restante_min": None, "evaluado": False}
    if (modelos / nombre / "FALLO").exists():
        fila["estado"] = "fallo"
        return fila
    if (datos / f"eval_{nombre}_resumen.csv").exists():
        fila["evaluado"] = True
    if not log.exists():
        return fila
    texto = log.read_text(errors="replace")
    total = _TOTAL.search(texto)
    total = int(total.group(1).replace(",", "")) if total else 5_000_000
    lineas = _LINEA.findall(texto)
    if lineas:
        pasos, segundos, exito, curriculo = lineas[-1]
        pasos, segundos = int(pasos), int(segundos)
        fila.update(pct=100 * min(pasos / total, 1.0), exito=float(exito),
                    curriculo=float(curriculo))
        if segundos > 0 and pasos < total:
            fila["restante_min"] = (total - pasos) / (pasos / segundos) / 60
    terminado = bool(_LISTO.search(texto)) and (modelos / nombre / "modelo.zip").exists()
    if terminado:
        fila.update(pct=100.0, restante_min=0.0)
    if fila["evaluado"]:
        fila["estado"] = "evaluado"
    elif terminado and (modelos / nombre / "evaluacion.log").exists():
        fila["estado"] = "evaluando"
    elif terminado:
        fila["estado"] = "terminado"
    else:
        fila["estado"] = "entrenando"
    return fila


def main():
    """Linea de comandos: una fila por agente y el recuento por estado."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", nargs="*", type=int, default=None)
    ap.add_argument("--modelos", type=Path, default=Path("modelos"))
    ap.add_argument("--datos", type=Path, default=Path("datos"))
    args = ap.parse_args()

    if args.semillas is not None:
        nombres = esperados(args.semillas)
    else:
        # Los logs de intentos fallidos (entrenar_<nombre>_intento<k>.log) no
        # son agentes aparte.
        nombres = sorted(p.name[len("entrenar_"):-len(".log")]
                         for p in args.modelos.glob("entrenar_ppo_*.log")
                         if not re.search(r"_intento\d+\.log$", p.name))
    if not nombres:
        print("No hay agentes que mostrar en", args.modelos)
        return

    filas = [estado(n, args.modelos, args.datos) for n in nombres]
    ancho = max(len(f["agente"]) for f in filas)
    print(f"{'agente':<{ancho}}  {'estado':<10} {'pasos':>6} {'exito':>6} "
          f"{'curric.':>7} {'queda':>8}")
    for f in filas:
        exito = f"{f['exito']:.2f}" if f["exito"] is not None else "-"
        curric = f"{f['curriculo']:.2f}" if f["curriculo"] is not None else "-"
        queda = (f"{f['restante_min']:.0f} min" if f["restante_min"] not in (None, 0.0)
                 else "-")
        print(f"{f['agente']:<{ancho}}  {f['estado']:<10} {f['pct']:>5.0f}% "
              f"{exito:>6} {curric:>7} {queda:>8}")

    cuenta = {}
    for f in filas:
        cuenta[f["estado"]] = cuenta.get(f["estado"], 0) + 1
    resumen = ", ".join(f"{v} {k}" for k, v in sorted(cuenta.items()))
    restantes = [f["restante_min"] for f in filas if f["estado"] == "entrenando"
                 and f["restante_min"] is not None]
    print(f"\n{len(filas)} agentes: {resumen}.", end="")
    if restantes:
        print(f" Los que entrenan terminan en unos {max(restantes):.0f} min.", end="")
    print()


if __name__ == "__main__":
    main()
