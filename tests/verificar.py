"""
Verificacion automatizada de las afirmaciones tecnicas del TFM.

    python -m tests.verificar              # todo lo que no necesita el CSV
    python -m tests.verificar --csv datos/MROC.csv   # ademas reproduce el analisis

Cada comprobacion imprime PASA o FALLA. El proceso sale con codigo 1 si
alguna falla. No es una suite de tests unitarios: es la evidencia de los
hallazgos que se citan en la memoria, en forma ejecutable.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

RESULTADOS = []


def check(nombre, condicion, detalle=""):
    RESULTADOS.append((nombre, bool(condicion)))
    print(f"[{'PASA' if condicion else 'FALLA'}] {nombre}" + (f"\n         {detalle}" if detalle else ""))


# ---------------------------------------------------------------------------
# 1. Defecto de orden de argumentos en el Dryden de pyfly-fixed-wing 0.1.2
# ---------------------------------------------------------------------------

def verificar_defecto_dryden():
    print("\n--- 1. Defecto de orden de argumentos (VERIFICACION.md 1.1) ---")
    import inspect
    from pyfly.dryden import DrydenGustModel

    firma = list(inspect.signature(DrydenGustModel.__init__).parameters)
    check("La firma declarada es (self, dt, b, h, V_a, intensity)",
          firma[:5] == ["self", "dt", "b", "h", "V_a"],
          f"firma real: {firma}")

    correcto = DrydenGustModel(dt=0.01, b=2.1, h=100, V_a=25, intensity="light")
    como_pyfly = DrydenGustModel(300, 0.01, 2.1, intensity="light")  # tal cual pyfly.py:648

    num_ok = float(np.atleast_1d(correcto.filters["H_u"].filter.num)[-1])
    num_mal = float(np.atleast_1d(como_pyfly.filters["H_u"].filter.num)[-1])
    factor = num_mal / num_ok

    check("Numerador de H_u correcto ~ 0.262",
          abs(num_ok - 0.262) < 0.001, f"valor medido: {num_ok:.6f}")
    check("Numerador de H_u como lo llama PyFly ~ 1.512",
          abs(num_mal - 1.512) < 0.001, f"valor medido: {num_mal:.6f}")
    check("El factor de error es ~5.8",
          abs(factor - 5.77) < 0.05, f"factor medido: {factor:.4f}")


# ---------------------------------------------------------------------------
# 2. Linealidad de los filtros en la intensidad
# ---------------------------------------------------------------------------

def verificar_linealidad():
    print("\n--- 2. Linealidad en la intensidad (VERIFICACION.md 1.2) ---")
    from pyfly.dryden import DrydenGustModel

    light = DrydenGustModel(dt=0.01, b=2.1, h=100, V_a=25, intensity="light")
    severe = DrydenGustModel(dt=0.01, b=2.1, h=100, V_a=25, intensity="severe")

    ratios_ok, dens_ok = True, True
    for k in light.filters:
        ln = np.atleast_1d(light.filters[k].filter.num)
        sn = np.atleast_1d(severe.filters[k].filter.num)
        # H_q y H_r tienen un coeficiente principal nulo: 0/0 se ignora.
        nz = ln != 0
        if not np.allclose(sn[nz] / ln[nz], 3.0, atol=1e-9):
            ratios_ok = False
        if not np.allclose(light.filters[k].filter.den, severe.filters[k].filter.den):
            dens_ok = False

    check("severe/light = 3.0 exacto en los numeradores de los 6 filtros", ratios_ok)
    check("Los denominadores son identicos entre presets", dens_ok)


# ---------------------------------------------------------------------------
# 3. El modelo del proyecto escala exactamente con W_20
# ---------------------------------------------------------------------------

def verificar_modelo_mroc():
    print("\n--- 3. MROCDrydenGustModel escala con W_20 (mroc/dryden_mroc.py) ---")
    from mroc.dryden_mroc import MROCDrydenGustModel, ESCENARIOS, w20_from_metar_wind

    # Misma realizacion de ruido para todos: asi la unica variable es W_20.
    rng = np.random.default_rng(0)
    N = 20000
    ruido = rng.standard_normal((4, N))

    razones = {}
    for nombre, esc in ESCENARIOS.items():
        m = MROCDrydenGustModel(dt=0.01, b=2.1, h=100, V_a=25,
                                w20_knots=esc["w20_knots"])
        m.reset(noise=ruido.copy())
        m.simulate(N)
        razones[nombre] = float(np.std(m.vel_lin[0])) / esc["w20_knots"]

    vals = np.array(list(razones.values()))
    check("std(u_g)/W_20 es constante en los 6 escenarios",
          np.allclose(vals, vals[0], rtol=1e-6),
          "std/W20 = " + ", ".join(f"{k}={v:.5f}" for k, v in razones.items()))

    check("W_20 desde un METAR de 20 kt da ~18.16 kt (perfil MIL-F-8785C 3.7.3.2, cat. C)",
          abs(w20_from_metar_wind(20.0) - 18.163) < 0.01,
          f"valor medido: {w20_from_metar_wind(20.0):.3f} kt")

    try:
        MROCDrydenGustModel(dt=0.01, b=2.1, w20_knots=0)
        check("w20_knots <= 0 lanza ValueError", False)
    except ValueError:
        check("w20_knots <= 0 lanza ValueError", True)

    # Rafagas angulares (FORMULARIO.md D12): q_g debe compartir el ruido de
    # w_g y r_g el de v_g (MIL-F-8785C, 3.7.5, p. 60). Con el ruido de v_g a
    # cero, en el modelo corregido r_g es nula y q_g no; en el original de
    # PyFly (pyfly/dryden.py, lineas 191-193) es al reves. u, v, w y p no
    # cambian: mismas salidas que el original con el mismo ruido.
    from pyfly.dryden import DrydenGustModel
    ruido_d12 = rng.standard_normal((4, 2000))
    ruido_d12[1] = 0.0
    corr = MROCDrydenGustModel(dt=0.01, b=2.1, h=100, V_a=18, w20_knots=15.0)
    orig = DrydenGustModel(dt=0.01, b=2.1, h=100, V_a=18, intensity="light")
    for m in (corr, orig):
        m.reset(noise=ruido_d12.copy())
        m.simulate(2000)
    q_c, r_c = np.abs(corr.vel_ang[1]).max(), np.abs(corr.vel_ang[2]).max()
    q_o, r_o = np.abs(orig.vel_ang[1]).max(), np.abs(orig.vel_ang[2]).max()
    check("Rafagas angulares: q_g con el ruido de w_g y r_g con el de v_g (MIL-F-8785C p. 60)",
          q_c > 0 and r_c == 0 and q_o == 0 and r_o > 0,
          f"corregido: max|q|={q_c:.2e}, max|r|={r_c:.1e}; original: max|q|={q_o:.1e}, max|r|={r_o:.2e}")
    check("La correccion no cambia u, v, w ni p",
          np.array_equal(corr.vel_lin, orig.vel_lin)
          and np.array_equal(corr.vel_ang[0], orig.vel_ang[0]))


# ---------------------------------------------------------------------------
# 4. Adaptador de Gymnasium e inyeccion de turbulencia
# ---------------------------------------------------------------------------

def verificar_entorno():
    print("\n--- 4. Adaptador Gymnasium e inyeccion (mroc/env.py) ---")
    import json
    from mroc.dryden_mroc import MROCDrydenGustModel
    from mroc.env import CONFIG_ENTORNO, CONFIG_PAQUETE, MROCFixedWingEnv, crear_env

    cfg = str(CONFIG_ENTORNO)

    env = MROCFixedWingEnv(cfg)
    r = env.reset(seed=0)
    check("reset() devuelve la tupla (obs, info) de Gymnasium",
          isinstance(r, tuple) and len(r) == 2)

    s = env.step(env.action_space.sample())
    check("step() devuelve 5 elementos (terminated y truncated separados)",
          isinstance(s, tuple) and len(s) == 5)

    try:
        MROCFixedWingEnv(cfg, w20_knots=13.7)
        check("Inyectar con turbulence=false lanza RuntimeError", False)
    except RuntimeError:
        check("Inyectar con turbulence=false lanza RuntimeError", True)

    kw = {"sim_config_kw": {"turbulence": True, "turbulence_sim_length": 300}}
    env_t = MROCFixedWingEnv(cfg, w20_knots=13.7, **kw)
    d = env_t.simulator.wind.dryden
    check("El modelo inyectado recibe dt = dt del simulador",
          d.dt == env_t.simulator.dt,
          f"dryden.dt={d.dt}  simulador.dt={env_t.simulator.dt}")

    # Velocidad nominal de los filtros: 18 m/s, la del X8 ([P] IV.D), no los
    # 25 m/s por defecto de PyFly. VERIFICACION.md 20.
    ref_18 = MROCDrydenGustModel(dt=env_t.simulator.dt, b=env_t.simulator.params["b"],
                                 h=100.0, V_a=18.0, w20_knots=13.7)
    ref_25 = MROCDrydenGustModel(dt=env_t.simulator.dt, b=env_t.simulator.params["b"],
                                 h=100.0, V_a=25.0, w20_knots=13.7)
    den = d.filters["H_u"].filter.den
    check("Los filtros de Dryden usan la velocidad nominal del X8 (18 m/s)",
          env_t.nominal_airspeed_mps == 18.0
          and np.allclose(den, ref_18.filters["H_u"].filter.den)
          and not np.allclose(den, ref_25.filters["H_u"].filter.den),
          f"nominal_airspeed_mps = {env_t.nominal_airspeed_mps}")

    # El mismo entorno SIN inyectar conserva el modelo defectuoso de PyFly.
    env_orig = MROCFixedWingEnv(cfg, **kw)
    dt_orig = env_orig.simulator.wind.dryden.dt
    check("Sin inyectar, PyFly deja dt corrompido (defecto reproducido en vivo)",
          dt_orig != env_orig.simulator.dt,
          f"PyFly deja dryden.dt={dt_orig} en lugar de {env_orig.simulator.dt}")

    env_t.reset(seed=1)
    for _ in range(50):
        env_t.step(env_t.action_space.sample())
    check("50 pasos de simulacion con turbulencia del MROC", True)

    check("crear_env() construye el entorno",
          isinstance(crear_env(cfg, w20_knots=7.6, **kw)(), MROCFixedWingEnv))

    # Viento medio horizontal (MROCFixedWingEnv._viento_medio_horizontal):
    # PyFly deja siempre una componente descendente; el adaptador la anula y
    # sortea la direccion con el generador sembrado. VERIFICACION.md 18.
    kw_v = {"sim_config_kw": {"wind_magnitude_min": 7.5, "wind_magnitude_max": 7.5}}
    env_v = MROCFixedWingEnv(cfg, **kw_v)
    vientos = []
    for semilla in range(400):
        env_v.reset(seed=semilla)
        vientos.append(np.array(env_v.simulator.wind.steady, dtype=float))
    vientos = np.array(vientos)
    rumbos = np.degrees(np.arctan2(vientos[:, 1], vientos[:, 0])) % 360
    check("Viento medio horizontal: w_d = 0 y modulo del escenario",
          np.allclose(vientos[:, 2], 0) and np.allclose(np.linalg.norm(vientos, axis=1), 7.5),
          f"max |w_d| = {np.abs(vientos[:, 2]).max():.3g}")
    check("Viento medio en las cuatro direcciones",
          (np.histogram(rumbos, bins=4, range=(0, 360))[0] > 0).all(),
          f"por cuadrante: {np.histogram(rumbos, bins=4, range=(0, 360))[0].tolist()}")
    env_v.reset(seed=7)
    w1 = list(env_v.simulator.wind.steady)
    env_v.reset(seed=7)
    check("Misma semilla, mismo viento medio", w1 == list(env_v.simulator.wind.steady))
    env_v.reset(seed=7, options={"state": {"wind_n": 1.0, "wind_e": 2.0, "wind_d": 0.5}})
    check("Un viento explicito en el estado se respeta",
          list(env_v.simulator.wind.steady) == [1.0, 2.0, 0.5])

    # El entorno original devuelve float64 contra un espacio float32. SB3 lo
    # castea en silencio, asi que el entrenamiento corre y el defecto pasa
    # inadvertido; check_env si lo rechaza. Ver _castear_obs en mroc/env.py.
    obs, _ = env.reset(seed=0)
    check("Las observaciones respetan el dtype de observation_space",
          np.asarray(obs).dtype == env.observation_space.dtype,
          f"obs={np.asarray(obs).dtype}  espacio={env.observation_space.dtype}")

    # Rangos del curriculo: los del codigo de [P] (fixed_wing_config.json de
    # [C-env]; la guinada, de pyfly_config.json), no los de su Tabla I
    # (alabeo inicial ±150, cabeceo objetivo ±30, Va 12-30 m/s). El nivel
    # escala cada rango, y el delta del objetivo, alrededor de su punto medio
    # (fixed_wing.py:242, 264 y 486-489). REFERENCIAS_PROTOCOLO.md 3,
    # VERIFICACION.md 24.
    def rangos(nivel, n):
        env.set_curriculum_level(nivel)
        f = {k: [] for k in ("roll", "pitch", "yaw", "roll_obj", "pitch_obj", "Va_obj")}
        for semilla in range(n):
            env.reset(seed=semilla)
            for k in ("roll", "pitch", "yaw"):
                f[k].append(abs(np.degrees(env.simulator.state[k].value)))
            f["roll_obj"].append(abs(np.degrees(env.target["roll"])))
            f["pitch_obj"].append(abs(np.degrees(env.target["pitch"])))
            f["Va_obj"].append(env.target["Va"])
        return {k: np.array(v) for k, v in f.items()}

    r = rangos(1.0, 500)
    check("En nivel 1.0 los rangos son los del codigo de [P], no los de su Tabla I",
          100 < r["roll"].max() <= 110 and 40 < r["pitch"].max() <= 45
          and r["yaw"].max() <= 30 and 55 < r["roll_obj"].max() <= 60
          and 22 < r["pitch_obj"].max() <= 25
          and 15 <= r["Va_obj"].min() and r["Va_obj"].max() <= 28,
          f"|alabeo| <= {r['roll'].max():.1f}, |cabeceo| <= {r['pitch'].max():.1f}, "
          f"|guinada| <= {r['yaw'].max():.1f}; objetivos |alabeo| <= {r['roll_obj'].max():.1f}, "
          f"|cabeceo| <= {r['pitch_obj'].max():.1f}, Va {r['Va_obj'].min():.1f}-{r['Va_obj'].max():.1f}")
    # Objetivo de Va en [15, 28]: punto medio 21.5, semiancho 6.5. En 0.25 el
    # rango es [19.875, 23.125] y el delta 6 * 0.25 = 1.5 m/s, pero la Va
    # inicial no pasa de 18.2 m/s: el objetivo queda siempre en el minimo.
    r = rangos(0.25, 200)
    check("En nivel 0.25 el objetivo de Va es siempre 19.875 m/s (delta escalado con el nivel)",
          np.allclose(r["Va_obj"], 21.5 - 0.25 * 6.5),
          f"Va objetivo {r['Va_obj'].min():.3f}-{r['Va_obj'].max():.3f} m/s")
    env.set_curriculum_level(1.0)

    # El conjunto de prueba [C-test] no cabe entero en esos rangos: la Va
    # inicial llega a 28 m/s (en entrenamiento, como mucho sqrt(23^2 + 5^2 +
    # 5^2) = 24.06) y el objetivo va de 14.0 a 30.8 (en entrenamiento, 15-28).
    # La mascara es la del analisis (mroc/analisis_resultados.py), que lee los
    # rangos de la configuracion.
    from mroc.analisis_resultados import casos_fuera_de_rango
    casos = np.load("datos/test_set_wind_none_step20-20-3.npy", allow_pickle=True)
    va0 = np.array([c["state"]["Va"] for c in casos])
    va_obj = np.array([c["target"]["Va"] for c in casos])
    fuera = casos_fuera_de_rango("datos/test_set_wind_none_step20-20-3.npy", CONFIG_ENTORNO)
    check("46 de los 100 casos de [C-test] tienen una Va fuera del rango de entrenamiento",
          fuera.sum() == 46,
          f"Va inicial {va0.min():.1f}-{va0.max():.1f}, objetivo {va_obj.min():.1f}-{va_obj.max():.1f} m/s")

    # Observacion del reentrenamiento: los estados esenciales, los errores y
    # las acciones, sin alpha ni beta ([P] V.A, p. 530, "the current airspeed
    # and roll and pitch angles, the current angular velocities of the UAV,
    # and the state errors", y su nota 6), en los 5 ultimos pasos ("five was
    # found to a good choice"), uno tras otro: 5 x 12 = 60 valores.
    # REFERENCIAS_PROTOCOLO.md 3, VERIFICACION.md 25 y 26.
    entradas = [(o["name"], o["type"], o.get("value")) for o in env.cfg["observation"]["states"]]
    esperadas = ([(n, "state", None) for n in ("roll", "pitch", "Va", "omega_p", "omega_q", "omega_r")]
                 + [(n, "target", "relative") for n in ("roll", "pitch", "Va")]
                 + [(n, "action", None) for n in ("elevator", "aileron", "throttle")])
    check("La observacion: 12 entradas (estados esenciales, errores y acciones, sin alpha ni beta) x 5 pasos",
          entradas == esperadas and env.cfg["observation"]["length"] == 5
          and env.observation_space.shape == (60,),
          f"forma {env.observation_space.shape}")

    # Los errores que ve el agente, frente a los calculados aqui tras 20 pasos
    # con acciones al azar. Convencion de [C-env] (fixed_wing.py:_get_error,
    # lineas 890-913): objetivo - estado, salvo en los angulos que dan la
    # vuelta (roll y yaw, "wrap" en pyfly_config.json), donde
    # _get_angle_dist(objetivo, estado) devuelve estado - objetivo llevado a
    # [-pi, pi). El signo no cambia la recompensa, que usa |error|
    # (fixed_wing.py:739). Se replica tal cual.
    env.reset(seed=3)
    historial = []
    for _ in range(20):
        obs, *_ = env.step(env.action_space.sample())
        historial.append(obs)
    idx = {n: k for k, (n, t, _) in enumerate(entradas) if t == "target"}
    s, t = env.simulator.state, env.target
    calculado = np.array([(s["roll"].value - t["roll"] + np.pi) % (2 * np.pi) - np.pi,
                          t["pitch"] - s["pitch"].value, t["Va"] - s["Va"].value])
    visto = np.array([obs[idx["roll"]], obs[idx["pitch"]], obs[idx["Va"]]])
    check("Los errores de la observacion: estado - objetivo en alabeo, objetivo - estado en cabeceo y Va",
          np.allclose(visto, calculado, atol=1e-5),
          f"observacion {np.round(visto, 4)}  calculado {np.round(calculado, 4)}")

    # El primer bloque es el paso actual (lo acaba de comprobar el control
    # anterior) y el bloque j es el de hace j pasos: en el paso t, el bloque j
    # coincide con el bloque 0 del paso t - j, en las 12 entradas.
    bloques = np.array(historial).reshape(len(historial), 5, 12)
    desplazado = all(np.array_equal(bloques[t, j], bloques[t - j, 0])
                     for t in range(5, len(historial)) for j in range(1, 5))
    check("Cada bloque de la observacion es el paso anterior, uno tras otro", desplazado)
    acciones = [k for k, (_, tipo, _) in enumerate(entradas) if tipo == "action"]
    bajo = env.observation_space.low.reshape(5, 12)[:, acciones]
    alto = env.observation_space.high.reshape(5, 12)[:, acciones]
    # [-1 - dt, +inf): en el reset, la posicion del actuador en [-1, 1] mas el
    # ruido de +-dt que fixed_wing.py suma con varios pasos; despues, la suma
    # de los cambios de la consigna, >= 0 y sin tope (mroc/env.py,
    # _corregir_limites_de_acciones).
    dt = env.simulator.dt
    check("Limites de las entradas de accion en los 5 bloques: [-1 - dt, +inf)",
          np.allclose(bajo, -1 - dt) and np.all(np.isinf(alto)), f"[{bajo.min():.3f}, {alto.max()}]")

    # El archivo del reentrenamiento es el del paquete (commit 877e4ba) con
    # esos tres cambios y ninguno mas (config/README.md).
    paquete = json.loads(CONFIG_PAQUETE.read_text())
    paquete["observation"]["length"] = 5
    obs_paquete = paquete["observation"]["states"]
    for o in obs_paquete:
        if o["type"] == "target":
            o["value"] = "relative"
    paquete["observation"]["states"] = [o for o in obs_paquete if o["name"] not in ("alpha", "beta")]
    check("config/fixed_wing_config.json es la del paquete con los tres cambios declarados y nada mas",
          json.loads(CONFIG_ENTORNO.read_text()) == paquete)

    # La recompensa por paso no tiene cota inferior (FORMULARIO.md ec. 5.5 y
    # D3). El espacio de acciones es +-float32 max y la recompensa usa la
    # accion sin recortar. Con acciones alternas +-A en los tres actuadores,
    # desde el paso 5 el termino de variacion vale 3 x 4 x 2A / 60 = 0.4A, el
    # de action_bound 3 (A - 1.5) si A > 1.5, y los tres de error entre 0 y 0.9.
    from mroc.escenarios import crear_env as crear_escenario

    def recompensa_alterna(amplitud):
        env_r = crear_escenario("sin_turbulencia", cfg, config_kw={"steps_max": 2000})
        env_r.set_curriculum_level(0.25)
        env_r.reset(seed=7)
        for k in range(1, 9):
            _, r_k, fin, corte, _ = env_r.step(np.full(3, amplitud if k % 2 else -amplitud, dtype=np.float32))
            if fin or corte:
                return np.nan, env_r.action_space.high
        return r_k, env_r.action_space.high

    r_1, alto = recompensa_alterna(1.0)
    r_10, _ = recompensa_alterna(10.0)
    check("Recompensa sin cota inferior: acciones +-1 dan r en [-1.3, -0.4]; +-10, en [-30.4, -29.5]",
          -1.3 <= r_1 <= -0.4 and -30.4 <= r_10 <= -29.5 and np.all(alto > 1e38),
          f"r(+-1) = {r_1:.3f}; r(+-10) = {r_10:.3f}; limite del espacio de acciones {alto[0]:.3g}")


def verificar_sb3():
    """Solo corre si stable_baselines3 y torch estan instalados."""
    print("\n--- 5. Integracion con Stable-Baselines3 ---")
    try:
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
    except ImportError as e:
        print(f"       OMITIDO: falta {e.name}. Instalar torch (CPU) y SB3.")
        return

    from mroc.env import CONFIG_ENTORNO, MROCFixedWingEnv

    cfg = str(CONFIG_ENTORNO)
    kw = {"sim_config_kw": {"turbulence": True, "turbulence_sim_length": 300}}

    try:
        check_env(MROCFixedWingEnv(cfg, w20_knots=13.7, **kw), warn=False)
        check("check_env de SB3 acepta el entorno", True)
    except Exception as e:
        check("check_env de SB3 acepta el entorno", False,
              f"{type(e).__name__}: {str(e)[:200]}")

    env = MROCFixedWingEnv(cfg, w20_knots=13.7, **kw)
    modelo = PPO("MlpPolicy", env, n_steps=256, batch_size=64, verbose=0)
    modelo.learn(total_timesteps=512)
    obs, _ = env.reset(seed=0)
    accion, _ = modelo.predict(obs, deterministic=True)
    check("PPO entrena 512 pasos y predice sobre el entorno del MROC",
          accion.shape == env.action_space.shape,
          f"torch {torch.__version__}, accion {np.round(accion, 3)}")

    # Semillas de los actores (VERIFICACION.md 31): 1000 * semilla + 100 *
    # actor, en lugar del semilla + actor de [C-train], con el que dos semillas
    # consecutivas compartian 5 de sus 6 simuladores.
    from mroc import entrenar_ppo as E
    from mroc.env import CONFIG_ENTORNO as CFG_E
    usadas = [E.semilla_de_actor(s, r) + i for s in range(10) for r in range(E.N_ACTORES)
              for i in range(29)]              # PyFly: variable i con semilla + i
    check("Semillas de los actores: ningun flujo de PyFly se repite entre los 60 simuladores",
          len(usadas) == len(set(usadas)) and max(usadas) < 10000,
          f"de {min(usadas)} a {max(usadas)}; evaluacion desde 10000")
    iniciales = []
    for s in (0, 1):
        for r in range(E.N_ACTORES):
            env_a = E.fabrica_env("sin_turbulencia", r, s, "scenarios", CFG_E)()
            o1, _ = env_a.reset(seed=s + r)          # la semilla que pasaria SB3
            o2, _ = env_a.reset(seed=987654)          # cualquier otra: se sustituye
            iniciales.append(o1)
    check("El actor usa su semilla y no la de SB3; 12 actores de dos semillas, 12 estados iniciales distintos",
          np.array_equal(o1, o2) and len({tuple(np.round(o, 6)) for o in iniciales}) == 12)

    # Curriculo: el enfriamiento solo baja en actualizaciones en que termino
    # algun episodio, como [C-train] (VERIFICACION.md 31). Llamadas simuladas al
    # callback, sin entrenar.
    import tempfile
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory() as tmp:
        cb = E.CallbackCurriculo(Path(tmp) / "entrenamiento.csv")
        cb.model = SimpleNamespace(get_env=lambda: SimpleNamespace(env_method=lambda *a, **k: None))
        cb.locals = {"dones": [True], "infos": [{"success": {"all": True}}]}
        cb._on_step()
        cb._on_rollout_end()                      # con episodio nuevo: baja
        tras_uno = cb.cooldown
        cb._on_rollout_end()                      # sin episodios nuevos: no baja
        filas = Path(tmp, "entrenamiento.csv").read_text().splitlines()
    check("Curriculo: el enfriamiento baja solo si termino algun episodio; entrenamiento.csv por actualizacion",
          tras_uno == E.CURRICULO_COOLDOWN_INICIAL - 1 and cb.cooldown == tras_uno and len(filas) == 3,
          f"enfriamiento {E.CURRICULO_COOLDOWN_INICIAL} -> {tras_uno} -> {cb.cooldown}; {len(filas) - 1} filas")

    # Perfiles de hiperparametros de entrenar_ppo (REFERENCIAS_PROTOCOLO.md 1):
    # "paper" replica SB PPO2, cuyo cliprange_vf=None significa recortar el
    # critico con cliprange; "sb3" son los defaults de SB3, sin recorte.
    from mroc import entrenar_ppo as E
    check("Perfil 'paper' = SB PPO2 (n_steps 128, batch 192, 4 epocas, lr 2.5e-4, ent 0.01, clip_vf 0.2)",
          E.PERFILES["paper"]["n_steps"] == 128 and E.PERFILES["paper"]["batch_size"] == 192
          and E.PERFILES["paper"]["n_epochs"] == 4 and E.PERFILES["paper"]["learning_rate"] == 2.5e-4
          and E.PERFILES["paper"]["ent_coef"] == 0.01 and E.PERFILES["paper"]["clip_range_vf"] == 0.2)
    check("Perfil 'sb3' = defaults de SB3 (n_steps 2048, batch 64, 10 epocas, lr 3e-4, ent 0, sin clip_vf)",
          E.PERFILES["sb3"]["n_steps"] == 2048 and E.PERFILES["sb3"]["batch_size"] == 64
          and E.PERFILES["sb3"]["n_epochs"] == 10 and E.PERFILES["sb3"]["learning_rate"] == 3e-4
          and E.PERFILES["sb3"]["ent_coef"] == 0.0 and "clip_range_vf" not in E.PERFILES["sb3"])

    # Perdida del critico del perfil paper = la de SB PPO2 (FORMULARIO.md D10,
    # mroc/critico_ppo2.py). 1) PPOCriticoPPO2.train es la copia de PPO.train
    # del SB3 instalado con una sola linea cambiada.
    import difflib
    import inspect
    from mroc.critico_ppo2 import PPOCriticoPPO2

    def codigo(f):
        lineas = (x.strip() for x in inspect.getsource(f).splitlines())
        return [x for x in lineas if x and not x.startswith("#")]

    dif = list(difflib.ndiff(codigo(PPO.train), codigo(PPOCriticoPPO2.train)))
    quitadas = [x[2:] for x in dif if x.startswith("- ")]
    puestas = [x[2:] for x in dif if x.startswith("+ ")]
    check("PPOCriticoPPO2.train = PPO.train del SB3 instalado salvo la perdida del critico",
          quitadas == ["value_loss = F.mse_loss(rollout_data.returns, values_pred)"]
          and puestas == ["value_losses_1 = th.square(values - rollout_data.returns)",
                          "value_losses_2 = th.square(values_pred - rollout_data.returns)",
                          "value_loss = 0.5 * th.mean(th.maximum(value_losses_1, value_losses_2))"],
          f"quitadas {quitadas}; puestas {puestas}")

    # 2) Su valor, en un minilote con el recorte activo: se desplaza V_old en
    # +-1 tras recoger los datos (los retornos ya estan calculados), una sola
    # epoca con un solo minilote, y se compara la perdida registrada con la de
    # PPO2 y la de SB3 calculadas aparte.
    import gymnasium
    from stable_baselines3.common.callbacks import BaseCallback

    class Desplazar(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            b = self.model.rollout_buffer
            b.values += np.random.default_rng(0).choice([-1.0, 1.0], b.values.shape).astype(np.float32)
            with torch.no_grad():
                obs = torch.as_tensor(b.observations.reshape(-1, *b.obs_shape))
                self.v = self.model.policy.predict_values(obs).numpy().ravel().astype(float)
            self.r, self.v_old = b.returns.ravel().astype(float), b.values.ravel().astype(float)

    perdidas = {}
    for clase in (PPOCriticoPPO2, PPO):
        cb_v = Desplazar()
        m = clase("MlpPolicy", gymnasium.make("Pendulum-v1"), n_steps=64, batch_size=64, n_epochs=1,
                  clip_range_vf=0.2, seed=0, device="cpu", verbose=0)
        m.learn(total_timesteps=64, callback=cb_v)
        v_clip = cb_v.v_old + np.clip(cb_v.v - cb_v.v_old, -0.2, 0.2)
        perdidas[clase.__name__] = (m.logger.name_to_value["train/value_loss"],
                                    0.5 * np.mean(np.maximum((cb_v.v - cb_v.r) ** 2, (v_clip - cb_v.r) ** 2)),
                                    np.mean((v_clip - cb_v.r) ** 2))
    reg, ppo2, sb3 = perdidas["PPOCriticoPPO2"]
    # Las tres alternativas se separan mucho mas que la tolerancia: la de SB3,
    # la de SB3 con el factor 1/2 pero sin el max, y la de PPO2.
    check("Perdida del critico del perfil paper = 0.5 * mean(max(sin recortar, recortado)), la de SB PPO2",
          np.isclose(reg, ppo2, rtol=1e-5) and not np.isclose(ppo2, sb3, rtol=1e-3)
          and not np.isclose(ppo2, 0.5 * sb3, rtol=1e-3)
          and np.isclose(perdidas["PPO"][0], perdidas["PPO"][2], rtol=1e-5),
          f"registrada {reg:.4f}; PPO2 {ppo2:.4f}; sin el max {0.5 * sb3:.4f}; la de SB3 {sb3:.4f} "
          f"(PPO de SB3 registra {perdidas['PPO'][0]:.4f})")
    check("entrenar_ppo: el perfil paper entrena y continua con PPOCriticoPPO2; el sb3, con PPO",
          E.CLASES_PPO == {"paper": PPOCriticoPPO2, "sb3": PPO})

    # 3) protocolo.json dice que actor y critico van separados, y es cierto:
    # dos MLP sin parametros en comun y un extractor compartido sin parametros.
    from argparse import Namespace
    pol = PPO("MlpPolicy", gymnasium.make("Pendulum-v1"), policy_kwargs=E.POLICY_KWARGS,
              device="cpu").policy
    ids_pi = {id(x) for x in pol.mlp_extractor.policy_net.parameters()}
    ids_vf = {id(x) for x in pol.mlp_extractor.value_net.parameters()}
    capas = [x.out_features for x in pol.mlp_extractor.policy_net if isinstance(x, torch.nn.Linear)]
    prot = E.protocolo(Namespace(perfil="paper", escenario="sin_turbulencia", pasos=5_000_000,
                                 semilla=0, curriculo="paper"), CFG_E)
    check("protocolo.json: actor y critico separados ([64, 64] cada uno, sin capas compartidas)",
          prot["politica"]["net_arch"] == {"pi": [64, 64], "vf": [64, 64]}
          and "separados" in prot["politica"]["actor_y_critico"] and prot["clase_ppo"] == "PPOCriticoPPO2"
          and not ids_pi & ids_vf and capas == [64, 64]
          and sum(x.numel() for x in pol.features_extractor.parameters()) == 0,
          f"pi {capas}, vf {[x.out_features for x in pol.mlp_extractor.value_net if isinstance(x, torch.nn.Linear)]}; "
          f"parametros en comun: {len(ids_pi & ids_vf)}")


# ---------------------------------------------------------------------------
# 6. Densidad del aire y escenarios
# ---------------------------------------------------------------------------

def verificar_densidad_y_escenarios():
    print("\n--- 6. Densidad del MROC y escenarios ---")
    import pandas as pd
    from mroc import densidad_mroc as D
    from mroc.escenarios import construir, RHO_MROC, RHO_ESTANDAR

    # Punto de control fisico: aire seco a 15 C y 1013.25 hPa da 1.225022
    # kg/m3; la atmosfera estandar da 1.2250 (la diferencia sale de R_d de la
    # CIPM-2007; FORMULARIO.md D18). Si esto no sale, la formula esta mal.
    rho_isa = D.densidad_aire_humedo(15.0, -100.0, 1013.25)
    check("La formula reproduce la densidad ISA al nivel del mar (1.225)",
          abs(rho_isa - 1.225) < 0.002, f"calculado: {rho_isa:.5f} kg/m3")

    # La presion de estacion a 929 m debe rondar los 908 hPa con QNH estandar.
    p = D.presion_estacion_hpa(1013.25, 929.0)
    check("La presion de estacion a 929 m es coherente (~908 hPa)",
          900 < p < 915, f"calculado: {p:.2f} hPa")

    # El aire humedo pesa menos que el seco a igual presion y temperatura.
    seco = D.densidad_aire_humedo(25.0, -100.0, 909.0)
    humedo = D.densidad_aire_humedo(25.0, 22.0, 909.0)
    check("El aire humedo es menos denso que el seco", humedo < seco,
          f"seco={seco:.4f}  humedo={humedo:.4f} kg/m3")

    check("La densidad del MROC esta un 12-16% por debajo de 1.225",
          -16 < 100 * (RHO_MROC - 1.225) / 1.225 < -12,
          f"rho={RHO_MROC} ({100*(RHO_MROC-1.225)/1.225:+.1f}%)")

    escs = construir(celda_control=True)
    check("Se construyen 8 escenarios (6 con turbulencia, control y sin turbulencia)",
          len(escs) == 8, f"generados: {sorted(escs)}")

    genericos_ok = all(e["sim_config_kw"]["rho"] == RHO_ESTANDAR
                       for n, e in escs.items() if n.startswith("generico"))
    mroc_ok = all(e["sim_config_kw"]["rho"] == RHO_MROC
                  for n, e in escs.items() if n.startswith("mroc"))
    check("Los escenarios genericos conservan rho=1.225 (como el paper)",
          genericos_ok)
    check("Los escenarios del MROC usan la densidad corregida", mroc_ok)
    den = pd.read_csv("datos/densidad.csv").set_index("metrica")["media"]
    check("RHO_MROC es la media de datos/densidad.csv a la altura de vuelo (4 decimales)",
          RHO_MROC == round(float(den["rho_altura_vuelo"]), 4),
          f"RHO_MROC={RHO_MROC}  densidad.csv={den['rho_altura_vuelo']:.6f}")

    # [P] IV.D: viento medio 7, 15 y 23 m/s en light, moderate y severe; 0 en el dominio
    # de entrenamiento ([P] IV.C). MROC: sostenido METAR en m/s.
    v = {n: e["sim_config_kw"]["wind_magnitude_max"] for n, e in escs.items()}
    check("Viento medio de los genericos = 7, 15 y 23 m/s (Bohn IV.D) y 0 sin turbulencia",
          v["generico_light"] == 7.0 and v["generico_moderate"] == 15.0 and v["generico_severe"] == 23.0
          and v["sin_turbulencia"] == 0.0)
    pct = pd.read_csv("datos/percentiles.csv").set_index("metrica")["media"]
    check("Viento medio del MROC = sostenido METAR (percentiles.csv) en m/s",
          abs(v["mroc_tipico"] - pct["viento_sostenido_kt"] * 0.5144) < 0.01
          and abs(v["mroc_severo"] - pct["WS_R07_sostenido_kt"] * 0.5144) < 0.01
          and abs(v["mroc_extremo"] - pct["WS_R07_racha_kt"] * 0.5144) < 0.01,
          f"tipico={v['mroc_tipico']}  severo={v['mroc_severo']}  extremo={v['mroc_extremo']}")
    check("Todos los escenarios fijan el modulo (min == max)",
          all(e["sim_config_kw"]["wind_magnitude_min"] == e["sim_config_kw"]["wind_magnitude_max"]
              for e in escs.values()))


# ---------------------------------------------------------------------------
# 7. Reproducibilidad del analisis METAR
# ---------------------------------------------------------------------------

def verificar_analisis(csv):
    print("\n--- 7. Reproducibilidad del analisis METAR (VERIFICACION.md 1.7) ---")
    import tempfile
    import pandas as pd
    from mroc import analisis_mroc as A

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        df = A.componentes(A.etiquetar(A.cargar(csv)))

        cob = A.cobertura(df)
        pct = A.percentiles(df)
        ws = df[df["ws_r07"] & (df["year"] >= 2012) & (df["year"] <= 2025)]

        ref = Path("datos")
        cob_ref = pd.read_csv(ref / "cobertura_por_anio.csv", index_col=0)
        pct_ref = pd.read_csv(ref / "percentiles.csv")

        check("cobertura_por_anio.csv se reproduce",
              np.allclose(cob.to_numpy(dtype=float),
                          cob_ref.to_numpy(dtype=float), equal_nan=True))
        check("percentiles.csv se reproduce",
              np.allclose(pct.drop(columns=["metrica"]).to_numpy(dtype=float),
                          pct_ref.drop(columns=["metrica"]).to_numpy(dtype=float)))
        check("Se detectan 299 reportes con cizalladura declarada en pista 07 (2012-2025)",
              len(ws) == 299, f"detectados: {len(ws)}")
        check("Los eventos WS empiezan en 2015",
              int(ws["year"].min()) == 2015, f"primer anio: {int(ws['year'].min())}")

        v = df[(df["year"] >= 2012) & (df["year"] <= 2025) & df["valido"]]
        check("La ventana limpia 2012-2025 tiene 119.326 observaciones validas",
              len(v) == 119326, f"n = {len(v)}")

        # Densidad: se reproduce datos/densidad.csv y no queda ningun QNH
        # fuera de los extremos mundiales de la OMM (FORMULARIO.md D19).
        from mroc import densidad_mroc as D
        dd = pd.read_csv(csv, low_memory=False, usecols=["valid", "tmpf", "dwpf", "alti"])
        dd["valid"] = pd.to_datetime(dd["valid"], utc=True)
        dd["year"] = dd["valid"].dt.year
        for c in ["tmpf", "dwpf", "alti"]:
            dd[c] = pd.to_numeric(dd[c], errors="coerce")
        dens = D.calcular(dd)
        den_ref = pd.read_csv(ref / "densidad.csv")
        check("densidad.csv se reproduce",
              np.allclose(D.resumen(dens).drop(columns=["metrica"]).to_numpy(dtype=float),
                          den_ref.drop(columns=["metrica"]).to_numpy(dtype=float),
                          equal_nan=True))
        check("Densidad sin QNH imposibles: 129.291 reportes, QNH entre 870 y 1083.8 hPa",
              len(dens) == 129291 and dens["qnh_hpa"].between(D.QNH_MIN_HPA, D.QNH_MAX_HPA).all(),
              f"n = {len(dens)}, QNH {dens['qnh_hpa'].min():.1f}-{dens['qnh_hpa'].max():.1f} hPa")

        # Con las fuentes consultadas, el rumbo verdadero de la pista mueve
        # el p95 alrededor de un 2 % (cabecera de mroc/analisis_mroc.py). El
        # valor es el de la AD 2.12 del AIP (fuente oficial, 069 GEO);
        # airportguide y la carta SID coinciden con el dentro de un 1 %.
        # skyvector (71.0) es un agregador, no una fuente oficial, y queda
        # fuera de esta comprobacion.
        #
        sens = A.sensibilidad_rumbo(df)
        creibles = sens[sens["fuente"].isin(
            ["airportguide", "aip_sid_nanjo", "aip_ad212"])]
        spread = creibles["dif_p95_pct"].abs().max()
        check("Entre las fuentes creibles el p95 varia menos del 2%",
              spread < 2.0, f"dispersion maxima: {spread:.2f}%")


# ---------------------------------------------------------------------------
# 8. Analisis estadistico segun el plan registrado
# ---------------------------------------------------------------------------

def verificar_analisis_estadistico():
    print("\n--- 8. Analisis estadistico del plan registrado (mroc/analisis_resultados.py) ---")
    import pandas as pd
    from scipy.stats import binom, t as dist_t, ttest_1samp, ttest_rel
    from mroc import analisis_resultados as A

    # McNemar mid-p: tabla 6 de Fagerland et al. (2013), p. 7.
    m1, m2 = A.mcnemar_midp(1, 7), A.mcnemar_midp(6, 16)
    check("McNemar mid-p reproduce la tabla 6 de Fagerland et al. (2013): 0.0391 y 0.0347",
          abs(m1 - 0.0391) < 5e-5 and abs(m2 - 0.0347) < 5e-5, f"{m1:.4f} y {m2:.4f}")
    check("McNemar mid-p con n12 = n21 sigue su ecuacion 6",
          abs(A.mcnemar_midp(3, 3) - (1 - 0.5 * binom.pmf(3, 6, 0.5))) < 1e-12)

    # Pruebas t frente a scipy y limite del intervalo de no inferioridad.
    d = np.array([-3.0, 1.0, 0.0, 2.0, -1.0, -2.0, 4.0, 1.0, 0.0, -1.0])
    r = A.t_una_muestra(d, -5.0, "greater", 0.90)
    check("t de no inferioridad (unilateral frente a -5) coincide con scipy",
          abs(r["p"] - ttest_1samp(d, popmean=-5.0, alternative="greater").pvalue) < 1e-12)
    limite = d.mean() - dist_t.ppf(0.95, 9) * d.std(ddof=1) / np.sqrt(10)
    check("Limite inferior del intervalo al 90 % (Walker y Nowacki: 1 - 2 alfa)",
          abs(r["ic_inf"] - limite) < 1e-12)
    check("Desviacion cero: p = 0 si todas las semillas cumplen y p = 1 si no (convencion del plan)",
          A.t_una_muestra(np.zeros(10), -5.0, "greater", 0.90)["p"] == 0.0
          and A.t_una_muestra(np.full(10, -6.0), -5.0, "greater", 0.90)["p"] == 1.0)
    # Diferencias iguales salvo el redondeo: la media de 7 porcentajes enteros.
    casi = np.array([(k + 12) / 7 - k / 7 for k in range(10)])
    check("Desviacion cero tambien con diferencias iguales salvo el redondeo en coma flotante",
          A.t_una_muestra(casi, 0.0, "greater", 0.90)["de"] == 0.0, f"ptp {np.ptp(casi):.1e}")
    # Media en el umbral salvo el redondeo: todas las semillas exactamente 5
    # puntos por debajo del PID dan -4.999999999999993 (FORMULARIO.md D22).
    en_margen = np.full(10, np.mean([84, 39, 53, 79, 44, 56, 91]) - np.mean([86, 47, 59, 83, 52, 56, 98]))
    check("Desviacion cero con la media en el umbral salvo el redondeo: p = 1 (misma tolerancia que la desviacion)",
          A.t_una_muestra(en_margen, -5.0, "greater", 0.90)["p"] == 1.0
          and A.t_una_muestra(np.full(10, 1e-15), 0.0, "two-sided", 0.95)["p"] == 1.0,
          f"media {en_margen.mean()!r}")

    # Extremo a extremo con datos inventados de resultado conocido.
    rng = np.random.default_rng(0)
    filas = []

    def agregar(ctrl, esc, p_exito):
        exito = rng.random(100) < p_exito
        variacion = 1.0 + 0.1 * rng.random(100)
        for caso in range(100):
            filas.append({"controlador": ctrl, "escenario": esc, "caso": caso,
                          "success_all": bool(exito[caso]),
                          "control_variation_all": variacion[caso]})

    for esc in ("sin_turbulencia", "mroc_severo"):
        agregar("PID", esc, 0.80)
        for s in range(10):
            agregar(f"ppo_sin_turbulencia_s{s}", esc, 0.99)   # claramente mejor
            agregar(f"ppo_mroc_severo_s{s}", esc, 0.40)       # claramente peor
    df = pd.DataFrame(filas)
    principal = A.corregir_holm(A.analisis_principal(df))
    concl = A.conclusiones_f1(principal).set_index("agente")
    por_familia = principal.groupby(["familia", "criterio"]).size().to_dict()
    esperado = {("F1_ppo_vs_pid", "exito"): 4, ("F1_ppo_vs_pid", "suavidad"): 2,
                ("F2_mroc_vs_otros_ppo", "exito"): 2, ("F2_mroc_vs_otros_ppo", "suavidad"): 2,
                ("F3_dentro_vs_fuera_dominio", "exito"): 2, ("F3_dentro_vs_fuera_dominio", "suavidad"): 2}
    check("Analisis principal: F1 con un contraste por tipo (media en los escenarios), F2 y F3 por escenario",
          por_familia == esperado and set(principal[principal.familia == "F1_ppo_vs_pid"].escenario) == {"todos"},
          f"{por_familia}")
    check("Holm corrige dentro de cada (analisis, familia, criterio): en F1 exito, 4 contrastes",
          (principal[(principal.familia == "F1_ppo_vs_pid") & (principal.criterio == "exito")].p_holm
           == np.minimum(1, np.sort(principal[(principal.familia == "F1_ppo_vs_pid")
                                             & (principal.criterio == "exito")].p.values)[0] * 4)).any())
    check("Un agente claramente mejor que el PID sale 'supera'",
          concl.loc["ppo_sin_turbulencia", "conclusion"] == "supera")
    check("Un agente claramente peor sale 'no concluyente', no 'iguala'",
          concl.loc["ppo_mroc_severo", "conclusion"] == "no concluyente")
    por_esc = A.f1_por_escenario(df)
    check("F1 por escenario: descriptivo, una fila por tipo y escenario, sin p",
          len(por_esc) == 4 and "p" not in por_esc.columns)
    secundario = A.corregir_holm(A.analisis_secundario(df))
    check("Analisis secundario: 160 contrastes, con intervalo por bootstrap en exito y suavidad",
          len(secundario) == 160 and secundario[["ic_inf", "ic_sup"]].notna().all().all(),
          f"{len(secundario)}")
    # El intervalo de un contraste calculado solo coincide con el de la corrida
    # entera: la semilla del bootstrap depende del contraste, no del orden.
    solo = A.contraste_por_casos(A._casos(df, "ppo_mroc_severo_s3", "mroc_severo"),
                                 A._casos(df, "PID", "mroc_severo"), "F1_ppo_vs_pid",
                                 "mroc_severo", "ppo_mroc_severo_s3", "PID")
    fila = secundario[(secundario.a == "ppo_mroc_severo_s3") & (secundario.escenario == "mroc_severo")
                      & (secundario.familia == "F1_ppo_vs_pid")].set_index("criterio")
    check("El bootstrap no depende del orden de calculo (semilla fija por contraste)",
          all(abs(fila.loc[f["criterio"], "ic_inf"] - f["ic_inf"]) < 1e-12 for f in solo))

    # Plan 11: el analisis exige los 60 agentes. Datos inventados con los 60
    # y el PID en dos escenarios; se quita uno.
    import tempfile
    filas = [{"controlador": c, "escenario": e, "caso": k, "success_all": True,
              "control_variation_all": 1.0}
             for c in ["PID", *A.agentes_esperados()] for e in ("sin_turbulencia", "mroc_severo")
             for k in range(100)]
    completo = pd.DataFrame(filas)
    falta = "ppo_prog_mroc_severo_s7"
    incompleto = completo[completo.controlador != falta]
    try:
        A.completar_agentes(incompleto, {})
        check("Sin fallo declarado, un agente que falta impide el analisis", False)
    except SystemExit as e:
        check("Sin fallo declarado, un agente que falta impide el analisis", falta in str(e))
    with tempfile.TemporaryDirectory() as modelos:
        (Path(modelos) / falta).mkdir()
        (Path(modelos) / falta / "FALLO").write_text("Fallo declarado de prueba\n")
        fallos = A.fallos_declarados(modelos)
        relleno = A.completar_agentes(incompleto, fallos)
    g = relleno[relleno.controlador == falta]
    check("Un fallo declarado cuenta con 0 % de exito en todos los casos y escenarios",
          list(fallos) == [falta] and len(g) == 200 and not g.success_all.any()
          and g.control_variation_all.isna().all() and relleno.controlador.nunique() == 61,
          f"{len(g)} filas, exito {100 * g.success_all.mean():.0f} %")

    def rechaza(datos):
        try:
            A.completar_agentes(datos, {})
            return False
        except SystemExit:
            return True
    sobra = completo[completo.controlador == "PID"].assign(controlador="ppo_mroc_severo")
    sin_escenario = completo[~((completo.controlador == "ppo_mroc_severo_s3")
                               & (completo.escenario == "sin_turbulencia"))]
    check("El analisis no arranca con un controlador de mas, un escenario incompleto o filas repetidas",
          rechaza(pd.concat([completo, sobra])) and rechaza(sin_escenario)
          and rechaza(pd.concat([completo, completo.iloc[:1]])))

    # F4 (OE5): regla progresiva frente a la del paper por dominio, con la
    # media de cada semilla en los escenarios, emparejadas por semilla. Datos
    # inventados deterministas: en mroc_severo la progresiva acierta unos 40
    # puntos mas; en generico_light, lo mismo +-1 punto.
    exitos = {}
    for s in range(10):
        exitos[("ppo", "mroc_severo", s)] = 45 + 2 * (s % 5)
        exitos[("ppo_prog", "mroc_severo", s)] = 85 + (s % 3)
        exitos[("ppo", "generico_light", s)] = 60 + 2 * (s % 5)
        exitos[("ppo_prog", "generico_light", s)] = 60 + 2 * (s % 5) + (1 if s % 2 else -1)
    filas = [{"controlador": f"{pref}_{dom}_s{s}", "escenario": esc, "caso": k,
              "success_all": k < n_exitos, "control_variation_all": 1.0}
             for (pref, dom, s), n_exitos in exitos.items()
             for esc in ("sin_turbulencia", "mroc_severo") for k in range(100)]
    for esc in ("sin_turbulencia", "mroc_severo"):
        filas += [{"controlador": "PID", "escenario": esc, "caso": k, "success_all": True,
                   "control_variation_all": 1.0} for k in range(100)]
    reglas = pd.DataFrame(filas)
    f4 = A.corregir_holm(A.analisis_principal(reglas))
    f4 = f4[(f4.familia == "F4_regla_progresiva_vs_paper") & (f4.criterio == "exito")].set_index("a")
    # Referencia calculada aparte, directamente de los datos inventados (el
    # exito es el mismo en los dos escenarios, asi que la media es ese valor).
    x = np.array([exitos[("ppo_prog", "mroc_severo", s)] for s in range(10)], dtype=float)
    y = np.array([exitos[("ppo", "mroc_severo", s)] for s in range(10)], dtype=float)
    check("F4: una regla ~40 puntos mejor sale significativa tras Holm, dos reglas iguales no",
          len(f4) == 2 and f4.loc["ppo_prog_mroc_severo"].rechaza_holm
          and abs(f4.loc["ppo_prog_mroc_severo"].estimacion - (x - y).mean()) < 1e-9
          and not f4.loc["ppo_prog_generico_light"].rechaza_holm,
          f"diferencias {f4.estimacion.round(1).to_dict()}")
    check("F4 coincide con la t pareada de scipy (ttest_rel) sobre las semillas",
          abs(f4.loc["ppo_prog_mroc_severo"].p - ttest_rel(x, y).pvalue) < 1e-12)
    var = A.variabilidad_por_regla(reglas).set_index("dominio")
    check("Variabilidad por regla: la razon de desviaciones es progresiva / paper",
          abs(var.loc["mroc_severo", "exito_razon_de"] - x.std(ddof=1) / y.std(ddof=1)) < 1e-12)

    # Plan 9: exito dentro y fuera del rango de Va del entrenamiento. Datos
    # inventados: el PID acierta solo los casos dentro de rango.
    mascara = np.zeros(100, dtype=bool)
    mascara[:46] = True
    pid = pd.DataFrame({"controlador": "PID", "escenario": "sin_turbulencia", "caso": range(100),
                        "success_all": ~mascara, "control_variation_all": 1.0})
    r = A.exito_por_rango(pid, mascara).iloc[0]
    check("Exito por rango: 100 % dentro y 0 % fuera con datos de resultado conocido",
          r.exito_dentro_pct == 100 and r.exito_fuera_pct == 0
          and r.n_casos_dentro == 54 and r.n_casos_fuera == 46)

    # Potencia (mroc/potencia.py, VERIFICACION.md 31): la formula de la t no
    # central frente a statsmodels (TTestPower) y frente a una simulacion.
    from statsmodels.stats.power import TTestPower
    from mroc import potencia as P
    casos = [(0, -5, 15, 10, 0.05, "mayor"), (0, -5, 15, 10, 0.05 / 12, "mayor"),
             (20, 0, 15, 10, 0.05 / 12, "mayor"), (20, 0, 15, 10, 0.05 / 3, "bilateral")]
    formula = [P.potencia_t(*c) for c in casos]
    sm = [TTestPower().power(effect_size=(mu - d0) / s, nobs=n, alpha=a,
                             alternative="larger" if alt == "mayor" else "two-sided")
          for mu, d0, s, n, a, alt in casos]
    sim = [P.potencia_t_simulada(*c, repeticiones=20_000) for c in casos]
    check("Potencia: la formula de la t no central coincide con statsmodels y con la simulacion",
          np.allclose(formula, sm, atol=1e-6) and np.allclose(formula, sim, atol=0.015),
          "formula " + " / ".join(f"{100 * x:.1f}" for x in formula) + " %; "
          "simulacion " + " / ".join(f"{100 * x:.1f}" for x in sim) + " %")
    check("Potencia de F1 'iguala' con 10 semillas y sigma 15: 25.2 % sin corregir y 3.8 % con Holm 12",
          abs(formula[0] - 0.252) < 0.001 and abs(formula[1] - 0.038) < 0.001)


# ---------------------------------------------------------------------------
# 9. Velocidad inicial respecto al aire con viento sorteado (mroc/env.py,
#    _velocidad_respecto_al_aire; 25 sep 2026, VERIFICACION.md 36)
# ---------------------------------------------------------------------------

def verificar_velocidad_respecto_al_aire():
    print("\n--- 9. Velocidad inicial respecto al aire con viento (mroc/env.py) ---")
    from mroc import entrenar_ppo as T
    from mroc import evaluar as E
    from mroc.env import CONFIG_ENTORNO

    # Entrenamiento a nivel 0.25: los rangos de REFERENCIAS_PROTOCOLO.md 3
    # (Va inicial 14.9-18.2 m/s y objetivo de Va 19.875) tambien con viento.
    for esc in ("generico_light", "mroc_severo"):
        env = T.fabrica_env(esc, 0, 0, "scenarios", CONFIG_ENTORNO, 0.25)().unwrapped
        va, obj, viento = [], [], []
        for _ in range(200):
            env.reset()
            va.append(env.simulator.state["Va"].value)
            obj.append(env.target["Va"])
            viento.append(np.linalg.norm(env.simulator.wind.steady))
        check(f"{esc}, entrenamiento a nivel 0.25: Va inicial en 14.9-18.2 m/s y objetivo "
              "de Va 19.875 con el viento del escenario",
              14.9 <= min(va) and max(va) <= 18.2 and np.allclose(obj, 19.875)
              and np.allclose(viento, env.simulator.wind.mag_max),
              f"Va {min(va):.2f}-{max(va):.2f}; |viento| {np.mean(viento):.2f} m/s")

    # Evaluacion: la Va inicial es la del caso (|v| del caso, sin viento) en
    # todos los escenarios, como en los conjuntos con viento de los autores.
    casos = list(np.load(E.RUTA_TEST_SET, allow_pickle=True))
    for esc in ("sin_turbulencia", "generico_moderate", "mroc_extremo"):
        env = E._env_evaluacion(esc, "scenarios", use_pid=True)
        dif, err = [], []
        for i, caso in enumerate(casos):
            env.reset(seed=E.SEMILLA_EVALUACION + i,
                      options={"state": E._estado_del_caso(caso), "target": caso["target"]})
            v = np.array([caso["state"][k] for k in ("velocity_u", "velocity_v", "velocity_w")])
            va = env.simulator.state["Va"].value
            dif.append(abs(va - np.linalg.norm(v)))
            err.append(abs(env.target["Va"] - va))
        check(f"{esc}, evaluacion: Va inicial = la del caso en los 100 casos y error de Va "
              "del objetivo <= 3.25 m/s",
              max(dif) < 1e-9 and max(err) <= 3.25 + 1e-9,
              f"max |Va - Va del caso| {max(dif):.1e}; error de Va {min(err):.2f}-{max(err):.2f}")

    # Viento explicito en el estado (camino de mroc/replica_paper.py): no se toca.
    env = E._env_evaluacion("generico_light", "scenarios", use_pid=True)
    caso = casos[0]
    env.reset(seed=1, options={"state": {**caso["state"], "wind_n": 3.0, "wind_e": 4.0,
                                         "wind_d": 0.0}, "target": caso["target"]})
    check("Con el viento explicito en el estado, la velocidad del caso se respeta tal cual",
          all(env.simulator.state[k].value == caso["state"][k]
              for k in ("velocity_u", "velocity_v", "velocity_w"))
          and np.allclose(env.simulator.wind.steady, [3.0, 4.0, 0.0]))

    # No consume numeros aleatorios: con la correccion desactivada, el mismo
    # reset da el mismo viento y la misma turbulencia; solo cambia v.
    import mroc.env as M

    def sorteo(corregir):
        original = M._velocidad_respecto_al_aire
        if not corregir:
            M._velocidad_respecto_al_aire = lambda sim: None
        try:
            env = E._env_evaluacion("mroc_severo", "scenarios", use_pid=True)
            env.reset(seed=E.SEMILLA_EVALUACION, options={
                "state": E._estado_del_caso(casos[0]), "target": casos[0]["target"]})
            sim = env.simulator
            turb = np.array([sim.wind.get_turbulence_linear(k) for k in range(0, 1500, 50)])
            vel = sim.get_states_vector(["velocity_u", "velocity_v", "velocity_w"])
            return np.array(sim.wind.steady, dtype=float), turb, np.array(vel)
        finally:
            M._velocidad_respecto_al_aire = original
    w0, t0, v0 = sorteo(False)
    w1, t1, v1 = sorteo(True)
    check("La correccion no cambia el viento ni la turbulencia sorteados; solo la velocidad",
          np.array_equal(w0, w1) and np.array_equal(t0, t1) and not np.allclose(v0, v1),
          f"viento {np.round(w1, 3)}; v {np.round(v0, 2)} -> {np.round(v1, 2)}")


# ---------------------------------------------------------------------------
# 10. La condicion severa de [P], solo descriptiva (REFERENCIAS_PROTOCOLO.md
#     9, punto 14; 25 sep 2026, antes de la tanda 1)
# ---------------------------------------------------------------------------
def verificar_escenario_descriptivo():
    print("\n--- 10. Condicion severa de [P], solo descriptiva (plan 14) ---")
    import json
    import re
    import pandas as pd
    from pyfly.dryden import DrydenGustModel
    from mroc import analisis_resultados as A
    from mroc.dryden_mroc import MROCDrydenGustModel
    from mroc.escenarios import construir, RHO_ESTANDAR

    esc = construir(celda_control=True)["generico_severe"]
    kw = esc["sim_config_kw"]
    check("generico_severe: W_20 45 kt, 23 m/s de viento medio ([P] IV.D), rho 1.225 y turbulencia",
          esc["w20_knots"] == 45.0 and kw["wind_magnitude_min"] == kw["wind_magnitude_max"] == 23.0
          and kw["rho"] == RHO_ESTANDAR and kw["turbulence"] is True, f"{kw}")
    versionado = json.loads(Path("scenarios/generico_severe.json").read_text())
    check("scenarios/generico_severe.json es el que genera mroc.escenarios", versionado == esc)

    # W_20 = 45 kt es el preset severe de PyFly: mismas u, v, w y p con el mismo
    # ruido (q y r difieren por la correccion D12, bloque 3).
    ruido = np.random.default_rng(1).standard_normal((4, 2000))
    mroc_45 = MROCDrydenGustModel(dt=0.01, b=2.1, h=100, V_a=18, w20_knots=45.0)
    preset = DrydenGustModel(dt=0.01, b=2.1, h=100, V_a=18, intensity="severe")
    for m in (mroc_45, preset):
        m.reset(noise=ruido.copy())
        m.simulate(2000)
    check("W_20 = 45 kt reproduce el preset severe de PyFly en u, v, w y p",
          np.allclose(mroc_45.vel_lin, preset.vel_lin, rtol=1e-9, atol=1e-12)
          and np.allclose(mroc_45.vel_ang[0], preset.vel_ang[0], rtol=1e-9, atol=1e-12))

    # scripts/evaluar_tanda.sh evalua todos los escenarios versionados.
    linea = re.search(r'ESCENARIOS="([^"]+)"', Path("scripts/evaluar_tanda.sh").read_text()).group(1)
    en_disco = {p.stem for p in Path("scenarios").glob("*.json")}
    check("scripts/evaluar_tanda.sh evalua los 8 escenarios de scenarios/, generico_severe incluido",
          set(linea.split()) == en_disco and len(en_disco) == 8, f"{sorted(set(linea.split()) ^ en_disco)}")

    # Datos inventados: con generico_severe muy distinto de los demas, las
    # familias salen identicas a las calculadas sin el, y las tablas por
    # escenario lo incluyen.
    rng = np.random.default_rng(2)
    filas = []

    def agregar(ctrl, esc, p_exito):
        exito = rng.random(100) < p_exito
        variacion = 1.0 + 0.1 * rng.random(100)
        for caso in range(100):
            filas.append({"controlador": ctrl, "escenario": esc, "caso": caso,
                          "success_all": bool(exito[caso]),
                          "control_variation_all": variacion[caso]})
    for esc in ("sin_turbulencia", "mroc_severo", "generico_severe"):
        agregar("PID", esc, 0.05 if esc == "generico_severe" else 0.80)
        for s in range(10):
            for prefijo in ("ppo", "ppo_prog"):
                agregar(f"{prefijo}_sin_turbulencia_s{s}", esc, 0.99 if esc == "generico_severe" else 0.70)
                agregar(f"{prefijo}_mroc_severo_s{s}", esc, 0.99 if esc == "generico_severe" else 0.60)
    con = pd.DataFrame(filas)
    sin = con[con.escenario != "generico_severe"]
    principal = A.analisis_principal(con)
    check("F1-F4 no cambian al anadir generico_severe (mismos contrastes y resultados)",
          principal.equals(A.analisis_principal(sin))
          and not principal.escenario.str.contains("generico_severe").any(),
          f"{len(principal)} contrastes")
    secundario = A.analisis_secundario(con)
    check("El analisis secundario tampoco cambia ni lo incluye",
          secundario.equals(A.analisis_secundario(sin))
          and not secundario.escenario.str.contains("generico_severe").any(),
          f"{len(secundario)} contrastes")
    check("Las medias de variabilidad_reglas no lo incluyen",
          A.variabilidad_por_regla(con).equals(A.variabilidad_por_regla(sin)))
    check("Sale en las tablas por escenario (f1_por_escenario y resumen_semillas)",
          "generico_severe" in set(A.f1_por_escenario(con).escenario)
          and "generico_severe" in set(A.resumen_semillas(con).escenario))


# ---------------------------------------------------------------------------
# 11. Evaluacion descriptiva con los casos de los autores
#     (REFERENCIAS_PROTOCOLO.md 9, punto 15; VERIFICACION.md 40)
# ---------------------------------------------------------------------------
def verificar_casos_autores():
    print("\n--- 11. Evaluacion con los casos de los autores (plan 15) ---")
    import tempfile
    import pandas as pd
    from mroc import analisis_casos_autores as AC
    from mroc import evaluar_casos_autores as EC
    from mroc.analisis_resultados import agentes_esperados
    from mroc.replica_paper import cargar_conjunto, crear_env, opciones_reset

    # Alfa y beta calculados del caso = los del simulador al reiniciar.
    dif = 0.0
    for cond in EC.CONDICIONES:
        env = crear_env(cond, "corregido", use_pid=True)
        for caso in cargar_conjunto(cond):
            env.reset(options=opciones_reset(caso))
            s = env.simulator.state
            alfa, beta = EC.angulos_iniciales(caso)
            dif = max(dif, abs(alfa - np.degrees(s["alpha"].value)), abs(beta - np.degrees(s["beta"].value)))
    check("Alfa y beta al arrancar, calculados del caso, son los del simulador (300 casos)",
          dif < 1e-6, f"diferencia maxima {dif:.1e} grados")

    # El PID con esta evaluacion reproduce la combinacion AAAA del diagnostico
    # (VERIFICACION.md 39) caso a caso; los 8 primeros casos de cada condicion.
    filas = pd.DataFrame(EC.evaluar("pid", n_casos=8))
    diag = pd.read_csv("datos/diagnostico_pid/casos.csv")
    iguales = True
    for cond in ("moderate", "severe"):
        a = filas[filas.condicion == cond].set_index("caso")
        b = diag[(diag.condicion == cond) & (diag.combinacion == "AAAA")].set_index("caso").loc[a.index]
        iguales &= bool((a.success_all.astype(bool) == b.success_all.astype(bool)).all()
                        and (a.pasos == b.pasos).all())
    check("El PID reproduce caso a caso la combinacion AAAA de datos/diagnostico_pid (moderada y severa)",
          iguales)

    # Analisis con datos inventados: exige los 60 agentes o su fallo declarado.
    rng = np.random.default_rng(3)
    base = filas[["condicion", "caso", "alfa0_deg", "beta0_deg", "fuera_tabla_I"]]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for ctrl in ["PID", *agentes_esperados()[:-1]]:
            ok = rng.random(len(base)) < 0.8
            base.assign(controlador=ctrl, success_all=ok, success_roll=True, success_pitch=True,
                        success_Va=ok, control_variation_all=1.0).to_csv(
                d / f"eval_{ctrl.lower()}_casos.csv", index=False)
        df = AC.cargar(d)
        falta = agentes_esperados()[-1]
        try:
            AC.completar(df, {})
            rechaza = False
        except SystemExit as e:
            rechaza = falta in str(e)
        (d / "modelos" / falta).mkdir(parents=True)
        (d / "modelos" / falta / "FALLO").write_text("Fallo declarado de prueba\n")
        from mroc.analisis_resultados import fallos_declarados
        t = AC.tabla(AC.completar(df, fallos_declarados(d / "modelos")))
    check("Sin fallo declarado, un agente que falta impide el analisis", rechaza)
    from mroc.analisis_resultados import agente_de
    fila_fallo = t[(t.agente == agente_de(falta)) & (t.condicion == "severe")]
    check("La tabla tiene el PID y los 6 tipos en las 3 condiciones, 10 semillas por tipo y las referencias",
          len(t) == 21 and set(t[t.agente != "PID"].n_semillas) == {10}
          and {"c_res_pid_pct", "tabla_iii_rl_pct", "exito_fuera_tabla_I_pct_mean"} <= set(t.columns)
          and t[t.condicion == "severe"].c_res_pid_pct.iloc[0] == 83.0,
          f"{len(t)} filas")
    check("El agente con fallo declarado entra con 0 % (su minimo)",
          len(fila_fallo) == 1 and float(fila_fallo.exito_all_pct_min.iloc[0]) == 0.0)

    congelados = Path("config/congelados.txt").read_text().split()
    check("Los scripts de esta evaluacion estan congelados",
          {"mroc/evaluar_casos_autores.py", "mroc/replica_paper.py", "mroc/diagnostico_pid.py",
           "scripts/evaluar_casos_autores.sh"} <= set(congelados))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path,
                    help="MROC.csv de IEM. Si se omite se salta la seccion 7.")
    args = ap.parse_args()

    verificar_defecto_dryden()
    verificar_linealidad()
    verificar_modelo_mroc()
    verificar_entorno()
    verificar_sb3()
    verificar_densidad_y_escenarios()
    verificar_analisis_estadistico()
    verificar_velocidad_respecto_al_aire()
    verificar_escenario_descriptivo()
    verificar_casos_autores()

    if args.csv:
        verificar_analisis(args.csv)
    else:
        print("\n--- 7. Analisis METAR: OMITIDO (pasa --csv datos/MROC.csv) ---")

    fallos = [n for n, ok in RESULTADOS if not ok]
    print(f"\n{'='*60}\n{len(RESULTADOS) - len(fallos)}/{len(RESULTADOS)} comprobaciones pasan")
    if fallos:
        print("FALLAN:", *fallos, sep="\n  - ")
        sys.exit(1)
    print("Todo correcto.")


if __name__ == "__main__":
    main()
