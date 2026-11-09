"""
Adaptador de gym clasico a Gymnasium para el entorno FixedWingAircraft, mas
inyeccion del modelo de turbulencia parametrizado para el MROC.

Toda la diferencia de API se resuelve aca por herencia. El fichero original
de fixed-wing-gym solo recibe el cambio de imports (ver
patches/apply_gymnasium_patch.sh), de modo que el diff sobre codigo de
terceros es de tres lineas.
"""

from pathlib import Path

import gym_fixed_wing
import gymnasium as gym
import numpy as np
from gym_fixed_wing.fixed_wing import FixedWingAircraft

from .dryden_mroc import MROCDrydenGustModel

# Configuracion del entorno del reentrenamiento: la del paquete de [P] con los
# cambios de REFERENCIAS_PROTOCOLO.md 3 (observacion con los errores y sin
# alpha ni beta). Detalle y diff en config/README.md.
CONFIG_ENTORNO = Path(__file__).resolve().parents[1] / "config" / "fixed_wing_config.json"

# La del paquete, sin tocar: con ella se entrenaron los agentes archivados.
CONFIG_PAQUETE = Path(gym_fixed_wing.__file__).parent / "fixed_wing_config.json"


def config_de_modelo(carpeta):
    """
    Configuracion con que se entreno el agente de `carpeta`: la copia que
    guarda entrenar_ppo.py, como [C-train] (train_rl_controller.py, lineas
    220-221) y [C-eval] (evaluate_controller.py, linea 209). Los agentes
    archivados no la tienen porque se entrenaron con la del paquete.
    """
    copia = Path(carpeta) / "fixed_wing_config.json"
    return copia if copia.exists() else CONFIG_PAQUETE


class MROCFixedWingEnv(FixedWingAircraft):
    """
    FixedWingAircraft con la API de Gymnasium.

    Diferencias que se traducen:
      - reset(state, target) -> reset(*, seed, options) devolviendo (obs, info)
      - step devolviendo 4 elementos -> 5 (terminated y truncated separados)
      - observaciones en float64 -> el dtype que declara observation_space
      - limites de observation_space mal derivados para las entradas de tipo
        "action" (ver _corregir_limites_de_acciones)
    """

    metadata = {"render_modes": ["plot"]}

    def __init__(self, config_path, w20_knots=None, nominal_altitude_m=100.0,
                 nominal_airspeed_mps=18.0, **kwargs):
        """
        :param config_path: ruta al fixed_wing_config.json del escenario
        :param w20_knots: si se indica, sustituye el modelo de turbulencia por
                          uno parametrizado con este W_20. Si es None se
                          conserva el del paquete original, util para
                          reproducir la linea base del paper.
        :param nominal_altitude_m: altitud nominal de los filtros de Dryden;
                          100 m, el valor por defecto de pyfly.dryden.
        :param nominal_airspeed_mps: velocidad nominal de los filtros de
                          Dryden. 18 m/s, la velocidad nominal del X8 segun
                          [P] IV.D; los filtros se implementan con una
                          velocidad nominal constante (Beard y McLain, 2012,
                          sec. 4.4). PyFly trae 25 por defecto sin fuente y el
                          codigo de [P] nunca la pasa (VERIFICACION.md 20).
        """
        super().__init__(config_path, **kwargs)

        self._corregir_limites_de_acciones()
        self._viento_medio_horizontal()

        self.w20_knots = w20_knots
        self.nominal_airspeed_mps = nominal_airspeed_mps
        if w20_knots is not None:
            self._inyectar_dryden_mroc(nominal_altitude_m, nominal_airspeed_mps)

    def _corregir_limites_de_acciones(self):
        """
        TERCER DEFECTO DEL PAQUETE ORIGINAL, encontrado al validar el entorno
        con `check_env` de Stable-Baselines3.

        El bucle que construye observation_space en fixed_wing.py (lineas
        62-100) toma los limites de `simulator.state[nombre]`, es decir del
        ESTADO FISICO del actuador, sin distinguir si la observacion es de tipo
        "action". Pero con `scale_space: true` esas entradas valen, en el
        reset, la posicion del actuador en la escala [scale_low, scale_high] =
        [-1, 1] (fixed_wing.py, lineas 814-820), y despues, la suma de los
        cambios absolutos de su consigna en los ultimos pasos (lineas 821-828),
        que es >= 0 y puede pasar de 1.

        El acelerador va de [0, 1] en el fisico, asi que en el reset se observa
        -1 y queda fuera del espacio declarado. El elevador va de -30 a 35 grados
        y el aleron de -32.5 a 32.5 (pyfly.py, 502-526): en el reset, -0.08 y 0.

        Consecuencia practica: el entorno no valida (`check_env` lo rechaza).
        El entrenamiento no cambia: ni SB3 (preprocessing.py, lineas 117-120,
        solo convierte a float) ni VecNormalize usan estos limites
        (VERIFICACION.md 26).

        Aca se reconstruye el Box con limites que contienen esos valores para
        las entradas de tipo accion, [scale_low - margen, +inf), sin tocar el
        codigo de terceros.
        """
        cfg_accion = self.cfg.get("action", {})
        if not cfg_accion.get("scale_space", False):
            return

        bajo = float(cfg_accion.get("scale_low", -1))

        # Con varios pasos (observation.length > 1), fixed_wing.py repite los
        # limites de cada paso (lineas 122-129): bloques seguidos de n
        # entradas con shape "vector", filas con "matrix". Se corrigen todos.
        n = len(self.cfg["observation"]["states"])
        forma = self.observation_space.shape
        low = self.observation_space.low.copy().reshape(-1, n)
        high = self.observation_space.high.copy().reshape(-1, n)

        # Con varios pasos, al reiniciar fixed_wing.py suma a cada entrada un
        # ruido uniforme de +-dt (lineas 792-795 y 831-832). El acelerador
        # parte del extremo -1 y, sin este margen, la observacion del reset
        # queda fuera del espacio declarado (VERIFICACION.md 26).
        margen = self.simulator.dt if self.cfg["observation"]["length"] > 1 else 0.0
        for i, obs_var in enumerate(self.cfg["observation"]["states"]):
            if obs_var.get("type") == "action":
                low[:, i], high[:, i] = bajo - margen, np.inf

        self.observation_space = gym.spaces.Box(
            low=low.reshape(forma), high=high.reshape(forma),
            dtype=self.observation_space.dtype)

    def _viento_medio_horizontal(self):
        """
        CUARTO DEFECTO, en el sorteo del viento medio de PyFly.

        Wind.reset (pyfly.py v0.1.2, lineas 678-684) sortea w_n y w_e y deja
        w_d = sqrt(M^2 - w_n^2 - w_e^2), que nunca es negativo: el viento medio
        siempre tiene una componente descendente, de media el 62 % del modulo
        (4.3 m/s con 7 m/s de viento). [P] no ejecuto ese camino (entrena sin
        viento y sus casos de prueba traen el viento en el estado, casi
        horizontal) y los METAR solo miden viento horizontal.

        Se sustituye por un sorteo horizontal: el modulo del escenario, una
        direccion uniforme en [0, 2*pi) y w_d = 0. Usa el generador sembrado
        de PyFly (Wind.np_random), asi que la semilla del caso fija tambien la
        direccion. Si el estado trae el viento explicito (casos del paper en
        mroc/replica_paper.py), se respeta tal cual. Decision propia del 23
        de septiembre de 2026; VERIFICACION.md seccion 18.
        """
        wind = self.simulator.wind
        reset_original = wind.reset

        def reset(value=None, noise=None):
            if value is None and wind.mag_min is not None and wind.mag_max is not None:
                modulo = wind.np_random.uniform(wind.mag_min, wind.mag_max)
                rumbo = wind.np_random.uniform(0.0, 2.0 * np.pi)
                reset_original([modulo * np.cos(rumbo), modulo * np.sin(rumbo), 0.0], noise)
                return _velocidad_respecto_al_aire(self.simulator)  # final del modulo
            return reset_original(value, noise)
        wind.reset = reset

    def _inyectar_dryden_mroc(self, h, V_a):
        """
        Reemplaza el DrydenGustModel de PyFly por la version del MROC, con los
        argumentos en el orden correcto (el original los pasa desplazados).
        """
        wind = self.simulator.wind
        if not wind.turbulence:
            raise RuntimeError(
                "La configuracion tiene turbulence=false. Activalo en el JSON "
                "antes de inyectar un modelo de turbulencia."
            )

        wind.dryden = MROCDrydenGustModel(
            dt=self.simulator.dt,
            b=self.simulator.params["b"],
            h=h,
            V_a=V_a,
            w20_knots=self.w20_knots,
        )

    # ------------------------------------------------------------------
    # API de Gymnasium
    # ------------------------------------------------------------------

    def _castear_obs(self, obs):
        """
        El entorno original construye las observaciones en float64, pero
        declara un observation_space en float32. Gymnasium lo considera un
        error: `check_env` de Stable-Baselines3 lo rechaza con
        "the observation returned by the reset() method does not match the
        data type of the given observation space".

        SB3 castea por su cuenta durante el entrenamiento, asi que PPO corre
        igual y el defecto pasa inadvertido. Se corrige aca para que el
        entorno cumpla la API de Gymnasium y `check_env` pase sin
        avisos.
        """
        return np.asarray(obs, dtype=self.observation_space.dtype)

    def reset(self, *, seed=None, options=None):
        """
        API de Gymnasium. Siembra si se pasa `seed` y entrega al entorno
        original el estado, el objetivo y los argumentos del simulador de
        `options` ("state", "target", "sim_reset_kw"). Devuelve la
        observacion y un info vacio.
        """
        if seed is not None:
            self.seed(seed)

        options = options or {}
        obs = super().reset(
            state=options.get("state"),
            target=options.get("target"),
            **options.get("sim_reset_kw", {}),
        )
        return self._castear_obs(obs), {}

    def step(self, action):
        """API de Gymnasium: el fin por limite de pasos es truncated; el resto, terminated."""
        obs, reward, done, info = super().step(action)

        # El original marca info["termination"] = "steps" al agotar el limite
        # del episodio: en Gymnasium es truncamiento. SB3 hace bootstrapping del
        # valor en los truncados y no en los terminados; mezclarlos sesga la
        # ventaja. El PPO2 de [C-train] no los distingue (ppo2.py, 517-523): es
        # una diferencia con [C-train] (REFERENCIAS_PROTOCOLO.md 3).
        truncated = done and info.get("termination") == "steps"
        terminated = done and not truncated

        return self._castear_obs(obs), reward, terminated, truncated, info


def crear_env(config_path, w20_knots=None, seed=None, **kwargs):
    """Fabrica para usar con make_vec_env de Stable-Baselines3."""

    def _init():
        env = MROCFixedWingEnv(config_path, w20_knots=w20_knots, **kwargs)
        if seed is not None:
            env.reset(seed=seed)
        return env

    return _init


def _velocidad_respecto_al_aire(sim):
    """
    VELOCIDAD INICIAL RESPECTO AL AIRE CON VIENTO SORTEADO (25 sep 2026, antes
    de la tanda 1; VERIFICACION.md 36).

    PyFly calcula Va = |v - R_bv w - turbulencia| (pyfly.py v0.1.2, lineas
    1376-1393), con v la velocidad respecto a TIERRA en ejes cuerpo. El
    muestreador del entorno (velocity_u, con los rangos del curriculo) y los
    casos de [C-test] dan esa velocidad para aire en calma, asi que al sumar el
    viento sorteado la Va inicial dejaba de ser la prevista: de 8 a 25 m/s en
    entrenamiento a nivel 0.25 con 7 m/s de viento (frente a 15-18) y de 5.6 a
    42.9 m/s en [C-test] con 15 m/s. Los conjuntos con viento de los autores
    (test_set_wind_{light,moderate,severe}) guardan la del caso: su Va es
    exactamente |v - R_bv w| y el objetivo esta a 2.75-3.25 m/s de ella, como
    pide [P] IV.D. Aqui se hace lo mismo: la velocidad del estado se toma como
    relativa al aire y se le suma el viento medio en ejes cuerpo,
    v_suelo = v_aire + R_bv w, antes de que PyFly calcule Va, alfa y beta. La
    turbulencia vale cero al empezar el episodio (pyfly/dryden.py), asi que no
    entra en la cuenta.

    Solo se aplica cuando el viento lo sortea el entorno; si el estado trae el
    viento explicito (mroc/replica_paper.py), se respeta tal cual. No consume
    numeros aleatorios: el viento y la turbulencia son los mismos que antes.
    """
    theta = sim.get_states_vector(["roll", "pitch", "yaw"])
    vel = np.array(sim.get_states_vector(["velocity_u", "velocity_v", "velocity_w"]))
    vel_suelo = vel + sim._rot_b_v(theta) @ np.asarray(sim.wind.steady, dtype=float)
    for nombre, valor in zip(("velocity_u", "velocity_v", "velocity_w"), vel_suelo, strict=True):
        sim.state[nombre].reset(valor)
