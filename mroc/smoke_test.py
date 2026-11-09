"""
Verificacion minima del montaje: importa cada dependencia en orden; si
falla, el problema esta en la instalacion.

    python -m mroc.smoke_test
"""

import sys


def main():
    """
    Importa cada pieza del montaje en orden e imprime su version; el primer
    paso que falle senala la pieza rota.
    """
    print("1. Interprete:", sys.version.split()[0])

    import numpy
    import scipy
    print("2. numpy", numpy.__version__, "| scipy", scipy.__version__)

    import gymnasium
    import stable_baselines3
    import torch
    print("3. gymnasium", gymnasium.__version__,
          "| SB3", stable_baselines3.__version__,
          "| torch", torch.__version__)

    from pyfly.pyfly import PyFly  # noqa: F401
    print("4. PyFly importado correctamente")

    from mroc.dryden_mroc import MROCDrydenGustModel, w20_from_metar_wind
    m = MROCDrydenGustModel(dt=0.01, b=2.1, h=100, V_a=25, w20_knots=18.5)
    print("5.", m)
    print("   W_20 desde METAR de 20 kt:",
          round(w20_from_metar_wind(20.0), 2), "kt")

    from gym_fixed_wing.fixed_wing import FixedWingAircraft  # noqa: F401
    print("6. gym_fixed_wing importado (parche a gymnasium aplicado)")

    print("\nMontaje correcto.")


if __name__ == "__main__":
    main()
