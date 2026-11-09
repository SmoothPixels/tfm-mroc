"""
Descarga los METAR historicos del MROC desde Iowa Environmental Mesonet (IEM)
en datos/MROC.csv, el archivo del que parten mroc/analisis_mroc.py y
mroc/densidad_mroc.py.

Uso:
    python -m mroc.metar_mroc --salida datos/

Con los parametros por defecto la descarga es identica byte a byte al
MROC.csv del TFM (385.009 reportes, 4 jul 1955 - 9 sep 2026), cuyo sha256
esta en datos/MROC.csv.sha256; comprobado el 24 sep 2026. Si IEM revisa sus
datos el sha256 dejara de coincidir, y `tests.verificar --csv` dice si
cambian los resultados derivados.

Fuente: servicio /cgi-bin/request/asos.py de IEM. Estacion MROC, red CR__ASOS
(registrada en IEM como "San Jose"). Una sola peticion con todas las columnas
(data=all): analisis_mroc usa el viento y el texto del METAR; densidad_mroc,
la temperatura, el punto de rocio y el altimetro.

LIMITES DEL SERVICIO, verificados en la documentacion de IEM:
  - Throttle de 1 peticion por segundo por IP (vigente desde abril de 2026).
  - Tope de 1.000 estaciones-año por peticion; se excede y devuelve HTTP 422.
    Aqui es una estacion y 72 años.
  - Puede devolver 503 si el servidor esta cargado. Reintentar con espera.
  - Si no se pasa 'tz', asume UTC. Se pasa explicito de todas formas.

Hasta el 24 sep 2026 este modulo pedia seis columnas (drct, sknt, gust,
peak_wind_gust, peak_wind_drct, metar) por bloques de 5 años, las guardaba en
mroc_metar_crudo.csv y repetia por su cuenta un analisis del viento que ya
hace analisis_mroc.py, con otro control de calidad. Ese crudo no servia a
analisis_mroc ni a densidad_mroc, que leen MROC.csv (VERIFICACION.md 23).

Se descartaron metar-taf.com y agregadores similares como fuente: bloquean
el acceso automatizado, no ofrecen descarga masiva y no dan trazabilidad ni
licencia clara de la serie. IEM es fuente primaria y citable.
"""

import argparse
import hashlib
import time
from pathlib import Path

import requests

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

# Parametros con los que IEM devuelve el MROC.csv del TFM byte a byte
# (comprobado el 24 sep 2026 contra datos/MROC.csv.sha256).
PARAMETROS = {
    "station": "MROC",
    "network": "CR__ASOS",
    "data": "all",
    "tz": "Etc/UTC",
    "format": "onlycomma",
    "latlon": "no",
    "elev": "no",
    "missing": "M",
    "trace": "T",
    "direct": "no",
}
INICIO = "1955-01-01"   # incluido; el primer reporte es del 4 jul 1955
FIN = "2026-09-10"      # excluido; el ultimo reporte es del 9 sep 2026

SHA256_TFM = Path(__file__).resolve().parents[1] / "datos" / "MROC.csv.sha256"


def descargar(destino, inicio=INICIO, fin=FIN, reintentos=3):
    """
    Descarga los METAR entre inicio (incluido) y fin (excluido), fechas
    AAAA-MM-DD en UTC, y los escribe en destino tal como los sirve IEM, sin
    pasar por pandas, para que el archivo se pueda comparar byte a byte.
    Devuelve el sha256 del archivo.
    """
    params = dict(PARAMETROS, sts=f"{inicio}T00:00:00Z", ets=f"{fin}T00:00:00Z")
    parcial = destino.with_name(destino.name + ".part")

    for intento in range(reintentos):
        print(f"  descargando {inicio} a {fin} (intento {intento + 1})...")
        with requests.get(IEM_URL, params=params, stream=True, timeout=(30, 600)) as r:
            if r.status_code == 200:
                h = hashlib.sha256()
                with open(parcial, "wb") as f:
                    for trozo in r.iter_content(chunk_size=1 << 20):
                        f.write(trozo)
                        h.update(trozo)
                parcial.replace(destino)
                return h.hexdigest()
            if r.status_code == 422:
                raise RuntimeError(
                    "HTTP 422: el rango excede el tope de estaciones-año. "
                    "Reducir el rango."
                )
            if r.status_code == 503:
                espera = 30 * (intento + 1)
                print(f"    503, servidor cargado. Esperando {espera}s...")
                time.sleep(espera)
                continue
            r.raise_for_status()

    raise RuntimeError(f"Fallaron {reintentos} intentos para {inicio} a {fin}")


def sha256_tfm():
    """sha256 del MROC.csv del TFM, leido de datos/MROC.csv.sha256 (formato de sha256sum)."""
    return SHA256_TFM.read_text().split()[0]


def main():
    """
    Linea de comandos: descarga MROC.csv en --salida y, con el rango por
    defecto, comprueba que es el archivo del TFM.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--inicio", default=INICIO, help="AAAA-MM-DD, incluido")
    ap.add_argument("--fin", default=FIN, help="AAAA-MM-DD, excluido")
    ap.add_argument("--salida", type=Path, default=Path("datos"))
    args = ap.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)
    destino = args.salida / "MROC.csv"

    print(f"Descargando los METAR del MROC de IEM en {destino}")
    sha = descargar(destino, args.inicio, args.fin)
    print(f"  sha256: {sha}")

    if (args.inicio, args.fin) != (INICIO, FIN):
        print("  Rango distinto del del TFM: no se compara con datos/MROC.csv.sha256.")
        return
    if sha != sha256_tfm():
        raise SystemExit(
            "  NO coincide con el MROC.csv del TFM (datos/MROC.csv.sha256): IEM "
            "ha cambiado los datos. `python -m tests.verificar --csv "
            f"{destino}` dice si cambian los resultados derivados."
        )
    print("  Identico al MROC.csv del TFM (datos/MROC.csv.sha256).")


if __name__ == "__main__":
    main()
