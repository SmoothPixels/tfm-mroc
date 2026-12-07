"""
Casos de prueba con referencias exigentes (memoria, 5.8).
Los mismos 100 estados iniciales de los autores
(datos/test_set_wind_none_step20-20-3.npy) con referencias de alabeo de 45 a
60 grados y de cabeceo de 25 a 30, de signo aleatorio (rangos en la
linea de olivares2024, pp. 84-85); la de velocidad no cambia.
Estan dentro de los rangos de referencia del entrenamiento (+-60 y +-30
grados). Analisis descriptivo anadido el 6 dic 2026, despues del plan.

    python -m mroc.casos_exigentes   # escribe datos/test_set_exigente.npy
"""
import copy

import numpy as np

from .evaluar import RUTA_TEST_SET, cargar_test_set

SEMILLA = 2026
RUTA = RUTA_TEST_SET.parent / "test_set_exigente.npy"


def main():
    rng = np.random.default_rng(SEMILLA)
    casos = []
    for c in cargar_test_set():
        c = copy.deepcopy(c)
        c["target"]["roll"] = np.radians(rng.choice([-1, 1]) * rng.uniform(45, 60))
        c["target"]["pitch"] = np.radians(rng.choice([-1, 1]) * rng.uniform(25, 30))
        casos.append(c)
    np.save(RUTA, np.array(casos, dtype=object), allow_pickle=True)
    r = np.degrees([abs(c["target"]["roll"]) for c in casos])
    p = np.degrees([abs(c["target"]["pitch"]) for c in casos])
    print(f"{RUTA}: alabeo {r.min():.1f}-{r.max():.1f}, cabeceo {p.min():.1f}-{p.max():.1f} grados")


if __name__ == "__main__":
    main()
