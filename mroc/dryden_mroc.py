"""
Modelo de turbulencia de Dryden parametrizado desde datos METAR del MROC.

Resuelve dos problemas del paquete original (pyfly-fixed-wing 0.1.2):

1) DEFECTO DE ORDEN DE ARGUMENTOS EN EL ORIGINAL
   pyfly.py llama:
       DrydenGustModel(self.turbulence_sim_length, dt, b, intensity=...)
   pero la firma declarada es:
       DrydenGustModel(dt, b, h=100, V_a=25, intensity=None)
   Es decir, se pasa la longitud de simulacion como paso de integracion, el
   paso como envergadura y la envergadura como altitud. Verificado en la
   version publicada 0.1.2: el modelo queda con dt=300 s (el
   turbulence_sim_length por defecto de pyfly_config.json; dentro del
   entorno de gym-fixed-wing, que lo iguala a steps_max, dt=2000 s), b=0.01 m y
   h=2.1 m. El numerador de los filtros sale 5.77 veces mayor (H_u), pero el
   efecto neto es una turbulencia mucho MAS DEBIL: el ruido queda escalado
   por sqrt(pi/L) en lugar de sqrt(pi/0.01) y las muestras separadas L s
   (preset light: sigma de u, v, w de 0.045, 0.032 y 0.006 m/s frente a 1.06,
   1.04 y 0.77). El defecto entro en pyfly en el commit 4150d82 (23 abr
   2020), que quito `size` de la firma sin cambiar la llamada; el PyFly del
   paper (c6353e0, 13 nov 2019) tenia la firma (size, dt, b, ...) y la
   llamada coincidia (VERIFICACION.md 1.1; FORMULARIO.md D11). Esta clase
   permite construirlo con los valores correctos.

2) INTENSIDAD LIMITADA A TRES PRESETS
   El original solo acepta "light", "moderate" y "severe", que corresponden
   a W_20 (viento a 20 pies) de 15, 30 y 45 nudos respectivamente. Para
   derivar la turbulencia de la climatologia real del MROC hace falta un
   W_20 arbitrario.

   Los filtros de conformacion de Dryden (MIL-F-8785C) son LINEALES en la
   intensidad: sigma_w = 0.1 * W_20, y las ganancias K_u, K_v, K_w, K_p son
   proporcionales a sigma. Las escalas de longitud L_u, L_v, L_w dependen
   solo de la altitud, no de W_20, asi que los denominadores no cambian.
   Comprobado numericamente: el cociente de los numeradores entre los
   presets "severe" y "light" es exactamente 3.000000 en los seis filtros,
   con denominadores identicos.

   Por eso basta construir el modelo con un preset conocido y reescalar los
   numeradores. No se reimplementa la formulacion, con lo que el diff
   respecto al original queda minimo y auditable.

3) RUIDO CRUZADO EN LAS RAFAGAS ANGULARES (corregido el 24 sep 2026)
   El original alimenta H_q, que es H_w filtrado, con el ruido de H_v, y H_r,
   que es H_v filtrado, con el de H_w (pyfly/dryden.py, lineas 191-193). La
   MIL-F-8785C (3.7.5, p. 60) exige lo contrario: "q_g is correlated with
   w_g, and r_g is correlated with v_g", porque q_g sale de la derivada de
   w_g y r_g de la de v_g (p. 58). Esta clase sobrescribe simulate() con el
   ruido de H_q igual al de H_w y el de H_r igual al de H_v; u, v, w y p no
   cambian. FORMULARIO.md D12; VERIFICACION.md 32.2.
"""

import math

import numpy as np
from pyfly.dryden import DrydenGustModel, Filter

# W_20 del preset "light" del original, en nudos. MIL-F-8785C [MIL]; la
# referencia [46] del paper (MathWorks, Dryden Wind Turbulence Model) lo
# enuncia textualmente: "at 20 feet (6 meters) the wind speed is 15 knots in
# light turbulence, 30 knots in moderate turbulence, and 45 knots for severe
# turbulence", con sigma_w = 0.1 W20 a baja altitud (< 1000 ft).
_W20_LIGHT_KT = 15.0
# 1 nudo = 1852 m / 3600 s = 0.5144444 m/s (milla nautica = 1852 m exactos).
# NIST SP 811, Apendice B.8. Se usa 0.5144, el knots2mpers con que PyFly define
# sus presets de W_20 (pyfly/dryden.py, linea 63), para que los escenarios del
# MROC y los genericos usen la misma conversion; el error es 4.4e-5 m/s por
# nudo (8.6e-5 relativo).
KNOTS_TO_MPS = 0.5144
# Rugosidad del perfil de viento medio de la MIL-F-8785C, 3.7.3.2 (p. 51):
# z0 = 0.15 ft para las fases de vuelo de categoria C (2.0 ft en las demas).
Z0_CATEGORIA_C_M = 0.15 * 0.3048   # 0.04572 m


class MROCDrydenGustModel(DrydenGustModel):
    """Dryden con W_20 arbitrario, derivado de METAR."""

    def __init__(self, dt, b, h=100.0, V_a=25.0, w20_knots=_W20_LIGHT_KT):
        """
        :param dt: paso de muestreo del ruido blanco de banda limitada [s]
        :param b: envergadura de la aeronave [m]
        :param h: altitud nominal [m]
        :param V_a: velocidad aerodinamica nominal [m/s]
        :param w20_knots: viento a 20 pies sobre el terreno [nudos].
                          Se obtiene de la estadistica METAR del MROC.
        """
        if w20_knots <= 0:
            raise ValueError("w20_knots debe ser positivo")

        # Construccion con el preset conocido y los argumentos en su lugar.
        super().__init__(dt=dt, b=b, h=h, V_a=V_a, intensity="light")

        self.w20_knots = float(w20_knots)
        scale = self.w20_knots / _W20_LIGHT_KT

        if scale != 1.0:
            for name, filt in self.filters.items():
                tf = filt.filter
                self.filters[name] = Filter(tf.num * scale, tf.den)

        # Reconstruir los filtros los deja sin estado; el reset lo formaliza.
        self.reset()

    def simulate(self, length):
        """
        Copia de DrydenGustModel.simulate (pyfly-fixed-wing 0.1.2,
        pyfly/dryden.py, lineas 158-202; licencia MIT, E. Bohn) con un solo
        cambio: H_q recibe el ruido de H_w (fila 2) y H_r el de H_v (fila 1),
        como exige la MIL-F-8785C, 3.7.5, p. 60 (ver el punto 3 del docstring
        del modulo). El original los cruza (lineas 191-193). El resto, incluido
        el troceado del ruido de los conjuntos de prueba, es identico.

        :param length: (int) numero de pasos a simular.
        """
        t_span = [self.sim_length, self.sim_length + length]

        t = np.linspace(t_span[0] * self.dt, t_span[1] * self.dt, length)

        if self.noise is None:
            noise = self._generate_noise(t.shape[0])
        else:
            if self.noise.shape[-1] >= t_span[1]:
                noise = self.noise[:, t_span[0]:t_span[1]]
            else:
                noise_start_i = t_span[0] % self.noise.shape[-1]
                remaining_noise_length = self.noise.shape[-1] - noise_start_i
                if remaining_noise_length >= length:
                    noise = self.noise[:, noise_start_i:noise_start_i + length]
                else:
                    if length - remaining_noise_length > self.noise.shape[-1]:
                        concat_noise = np.pad(self.noise,
                                              ((0, 0), (0, length - remaining_noise_length - self.noise.shape[-1])),
                                              mode="wrap")
                    else:
                        concat_noise = self.noise[:, :length - remaining_noise_length]
                    noise = np.concatenate((self.noise[:, noise_start_i:], concat_noise), axis=-1)

        vel_lin = np.array([self.filters["H_u"].simulate(noise[0], t),
                            self.filters["H_v"].simulate(noise[1], t),
                            self.filters["H_w"].simulate(noise[2], t)])

        # Unico cambio respecto al original: q_g con el ruido de w_g y r_g con
        # el de v_g (en el original, noise[1] y noise[2] al reves).
        vel_ang = np.array([self.filters["H_p"].simulate(noise[3], t),
                            self.filters["H_q"].simulate(noise[2], t),
                            self.filters["H_r"].simulate(noise[1], t)])

        if self.vel_lin is None:
            self.vel_lin = vel_lin
            self.vel_ang = vel_ang
        else:
            self.vel_lin = np.concatenate((self.vel_lin, vel_lin), axis=1)
            self.vel_ang = np.concatenate((self.vel_ang, vel_ang), axis=1)

        self.sim_length += length

    def __repr__(self):
        return (f"MROCDrydenGustModel(W_20={self.w20_knots:.1f} kt, "
                f"dt={self.dt})")


def w20_from_metar_wind(wind_speed_knots, sensor_height_m=10.0):
    """
    Convierte la velocidad de viento reportada en un METAR al W_20 que exige
    el modelo de Dryden.

    Limitacion metodologica:
    los METAR reportan viento en superficie a la altura normalizada del
    anemometro (10 m, OMM-N.° 8, 5.9.2), no a 20 pies (6.096 m), y no
    contienen perfiles verticales ni cizalladura. El salto de un dato a otro
    exige un perfil de capa limite. Bøhn et al. (2019) no lo necesitan, porque
    fijan W_20 directamente, asi que la eleccion es propia. Se usa el perfil
    de viento medio de la misma norma que define Dryden, MIL-F-8785C 3.7.3.2
    (p. 51): u(h) = u20 ln(h/z0) / ln(20/z0), con z0 = 0.15 ft para las fases
    de vuelo de categoria C (despegue, aproximacion y aterrizaje), que es
    donde se declara la cizalladura WS R07. El factor 10 m -> 20 ft es 0.908.
    Alternativa descartada: ley de potencia 1/7 (Peterson y Hennessey, 1978),
    factor 0.932, un 2.6 % mas de W_20. El perfil supone terreno llano; el
    Valle Central tiene orografia compleja y eso es una limitacion explicita
    del trabajo. 20 ft = 6.096 m exactos (1 ft = 0.3048 m, NIST SP 811 B.8).

    :param wind_speed_knots: viento del METAR [nudos]
    :param sensor_height_m: altura del anemometro [m]
    :return: W_20 estimado [nudos]
    """
    h_20ft_m = 6.096
    z0_m = Z0_CATEGORIA_C_M
    return wind_speed_knots * math.log(h_20ft_m / z0_m) / math.log(sensor_height_m / z0_m)


# ---------------------------------------------------------------------------
# ESCENARIOS DE LA MATRIZ COMPARATIVA
# ---------------------------------------------------------------------------
# Valores derivados del archivo METAR real del MROC (IEM, 385.009 reportes,
# 1955-2026). Ventana de analisis 2012-2025, n=119.326 observaciones validas.
# Ver datos/percentiles.csv y RESUMEN_TFM.md seccion 2.3. W_20 con el perfil
# de la MIL-F-8785C 3.7.3.2, categoria C (w20_from_metar_wind), y eventos WS
# limitados a 2012-2025, ambos desde el 23 de septiembre de 2026. Antes eran
# 7.6, 13.7 y 25.9 kt (ley 1/7 y eventos WS hasta 2026).
#
# VIENTO MEDIO (`viento_medio_mps`). Bøhn et al. (2019) IV.D evaluan con
# "a steady wind component, with randomized orientation and a magnitude of
# 7, 15, 23 and 0 m/s respectively, and additive turbulence given by the
# Dryden model". Los escenarios genericos replican esos valores. Para el
# MROC el componente medio se toma DIRECTAMENTE del viento sostenido METAR
# (datos/percentiles.csv, columna `media`), convertido de nudos a m/s, con la
# misma estadistica que fija W_20 en cada escenario. Notese que en el paper el
# viento medio en m/s coincide casi con el W_20 del preset en m/s (7 vs 7.7,
# 15 vs 15.4, 23 vs 23.1): la estructura es la misma aqui.
#
# Los escenarios del MROC quedan por debajo de los presets del paper original
# (light=15, moderate=30, severe=45 kt). El MROC no es un sitio de viento
# extremo en magnitud absoluta; su dificultad viene de la orografia y del
# gradiente.
#
ESCENARIOS = {
    # Linea base del paper original (Bøhn et al., 2019)
    "generico_light": {
        "w20_knots": 15.0,
        "viento_medio_mps": 7.0,     # [P] IV.D "light"
        "descripcion": "preset light del paquete original; viento medio 7 m/s",
    },
    "generico_moderate": {
        "w20_knots": 30.0,
        "viento_medio_mps": 15.0,    # [P] IV.D "moderate"
        "descripcion": "preset moderate del paquete original; viento medio 15 m/s",
    },

    # MROC. Derivados de datos reales.
    "mroc_tipico": {
        "w20_knots": 7.5,
        # Nudos con 4 decimales de datos/percentiles.csv (columna media): con
        # 2 decimales, mroc_severo daba 7.49 m/s en lugar de 7.50 (hasta el
        # 24 sep 2026; VERIFICACION.md 31).
        "viento_medio_mps": round(8.2047 * KNOTS_TO_MPS, 2),  # 4.22 m/s
        "descripcion": "media del viento sostenido valido 2012-2025, sin calmas ni VRB (8.2 kt superficie)",
    },
    "mroc_severo": {
        "w20_knots": 13.2,
        "viento_medio_mps": round(14.5738 * KNOTS_TO_MPS, 2),  # 7.50 m/s
        "descripcion": ("media del sostenido durante los reportes con "
                        "cizalladura declarada WS R07 en 2012-2025 (298 de los "
                        "299 traen viento sostenido; 14.6 kt superficie)"),
    },
    "mroc_extremo": {
        "w20_knots": 25.0,
        "viento_medio_mps": round(27.5469 * KNOTS_TO_MPS, 2),  # 14.17 m/s
        "descripcion": ("media de la racha durante los eventos WS R07 "
                        "de 2012-2025 (27.5 kt superficie)"),
    },
}

# Condicion severa de Bøhn et al. (2019): viento medio de 23 m/s ([P] IV.D,
# arriba) y el preset severe de PyFly, W_20 = 45 kt. Solo descriptiva: se
# evalua, pero no entra en F1-F4 ni en el analisis secundario
# (REFERENCIAS_PROTOCOLO.md 9, punto 14; ESCENARIOS_DESCRIPTIVOS en
# mroc/analisis_resultados.py). Anadida el 25 sep 2026, antes de la tanda 1.
# Va aparte del diccionario de los escenarios del plan.
ESCENARIOS["generico_severe"] = {
    "w20_knots": 45.0,
    "viento_medio_mps": 23.0,    # [P] IV.D "severe"
    "descripcion": ("preset severe del paquete original; viento medio 23 m/s; "
                    "solo descriptivo, fuera de F1-F4 (REFERENCIAS_PROTOCOLO.md "
                    "9, punto 14)"),
}
