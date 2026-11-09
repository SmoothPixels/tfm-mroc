"""
Entrenamiento de un agente PPO sobre un escenario, siguiendo el protocolo de
Bøhn et al. (2019) traducido a Stable-Baselines3.

    python -m mroc.entrenar_ppo --escenario sin_turbulencia --pasos 5000000 --perfil paper
    python -m mroc.entrenar_ppo --escenario generico_light  --pasos 5000000 --perfil paper
    python -m mroc.entrenar_ppo --escenario mroc_severo     --pasos 5000000 --perfil paper

Las fuentes de los valores de este archivo estan en REFERENCIAS_PROTOCOLO.md.
Las claves entre corchetes ([P], [C-train], [SB-PPO2], ...) remiten a la
tabla de fuentes de ese documento. Donde hay una decision propia se dice.

Continuar un entrenamiento guardado hasta un presupuesto mayor queda FUERA
del plan (el reentrenamiento no reanuda: un agente cortado se repite desde
cero, REFERENCIAS_PROTOCOLO.md 9, punto 11). Si se usa, el contador de pasos
sigue donde estaba (SB3 guia Examples, "Advanced Saving and Loading":
`PPO.load(ruta, env=env)` + `learn(..., reset_num_timesteps=False)`,
base_class.py:387-411), con los mismos escenario, semilla, perfil y regla que
el entrenamiento original (si no coinciden, no arranca):

    python -m mroc.entrenar_ppo --escenario mroc_severo --pasos 6000000 --perfil paper \
        --semilla 0 --nombre prueba --continuar

Salida, en modelos/<nombre>/:
    modelo.zip            politica entrenada
    vecnormalize.pkl      estadisticas de normalizacion, necesarias en evaluacion
    curriculo.json        estado del curriculo, para poder continuar
    protocolo.json        todos los hiperparametros y fuentes, para la memoria;
                          al continuar, protocolo_desde_<pasos>.json
    fixed_wing_config.json  la configuracion del entorno con que se entreno
    entrenamiento.csv     tasa de exito y nivel de curriculo por actualizacion
    metricas_ppo/         metricas internas de PPO por actualizacion (progress.csv);
                          al continuar, metricas_ppo_desde_<pasos>/
    tiempo.csv            una fila por sesion: inicio, fin, duracion, pasos y pasos/s
    checkpoints/          copias periodicas (modelo + VecNormalize + curriculo)
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from .critico_ppo2 import PPOCriticoPPO2
from .env import CONFIG_ENTORNO, config_de_modelo

# ---------------------------------------------------------------------------
# HIPERPARAMETROS. Defaults de stable_baselines.PPO2, que es lo que usa el
# codigo publicado del paper: [C-train] `PPO2(policy, env, verbose=1, ...)`
# y [P] IV.C "initialized with the default hyperparameters in the OpenAI
# Baselines implementation [52]", donde [52] es Stable Baselines
# (REFERENCIAS_PROTOCOLO.md, nota sobre [52]). Valores tomados de [SB-PPO2].
#
# La traduccion a los nombres de SB3 esta en REFERENCIAS_PROTOCOLO.md
# seccion 1. Cinco de los diez difieren de los defaults de SB3 (seis con
# clip_range_vf), asi que dejarlos sin fijar no seria "entrenar como el paper".
# ---------------------------------------------------------------------------
N_ACTORES = 6            # [P] IV.C: "ran with 6 parallel actors"
N_STEPS = 128            # [SB-PPO2] n_steps
N_MINIBATCHES = 4        # [SB-PPO2] nminibatches
N_EPOCHS = 4             # [SB-PPO2] noptepochs
LEARNING_RATE = 2.5e-4   # [SB-PPO2] learning_rate
ENT_COEF = 0.01          # [SB-PPO2] ent_coef
CLIP_RANGE = 0.2         # [SB-PPO2] cliprange
GAE_LAMBDA = 0.95        # [SB-PPO2] lam
GAMMA = 0.99             # [SB-PPO2] gamma
VF_COEF = 0.5            # [SB-PPO2] vf_coef
MAX_GRAD_NORM = 0.5      # [SB-PPO2] max_grad_norm
# [SB-PPO2] cliprange_vf: "If None is passed (default), then cliprange (that
# is used for the policy) will be used". Es decir, SB PPO2 RECORTA la funcion
# de valor por defecto con 0.2. En SB3, clip_range_vf=None significa SIN
# recorte, asi que hay que fijarlo explicitamente. Omision detectada el 17 de
# septiembre de 2026 durante la ablacion (VERIFICACION.md 8).
CLIP_RANGE_VF = 0.2

# SB3 no tiene nminibatches: el rollout de N_ACTORES * N_STEPS muestras se
# divide en N_MINIBATCHES lotes.
BATCH_SIZE = (N_ACTORES * N_STEPS) // N_MINIBATCHES   # 768 / 4 = 192

# ---------------------------------------------------------------------------
# PERFILES DE HIPERPARAMETROS.
#   "paper": los de arriba, defaults de Stable Baselines PPO2 [SB-PPO2].
#   "sb3":   defaults de stable_baselines3.PPO [SB3-PPO]: n_steps 2048,
#            batch_size 64, n_epochs 10, learning_rate 3e-4, ent_coef 0.0,
#            clip_range 0.2, clip_range_vf None, gae_lambda 0.95, gamma 0.99,
#            vf_coef 0.5, max_grad_norm 0.5.
# El perfil "sb3" fue una DESVIACION del paper del 17 al 25 sep 2026, por la
# ablacion de VERIFICACION.md 8 (el perfil paper se hundia al llegar a 1.0).
# Con la observacion del paper y la D10 corregidas ya no se hunde (prueba 1.d,
# REFERENCIAS_PROTOCOLO.md 1; VERIFICACION.md 34) y el reentrenamiento usa el
# perfil paper (decision propia, 25 sep 2026). "sb3" se conserva para
# reproducir la matriz archivada y la prueba 1.d.
# ---------------------------------------------------------------------------
PERFILES = {
    "paper": dict(n_steps=N_STEPS, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
                  learning_rate=LEARNING_RATE, ent_coef=ENT_COEF,
                  clip_range=CLIP_RANGE, gae_lambda=GAE_LAMBDA, gamma=GAMMA,
                  vf_coef=VF_COEF, max_grad_norm=MAX_GRAD_NORM),
    "sb3": dict(n_steps=2048, batch_size=64, n_epochs=10, learning_rate=3e-4,
                ent_coef=0.0, clip_range=0.2, gae_lambda=0.95, gamma=0.99,
                vf_coef=0.5, max_grad_norm=0.5),
}
# Solo el perfil del paper recorta la funcion de valor ([SB-PPO2]
# cliprange_vf=None -> usa cliprange); el default de SB3 es sin recorte.
PERFILES["paper"]["clip_range_vf"] = CLIP_RANGE_VF

# PERDIDA DEL CRITICO. El perfil paper entrena con PPOCriticoPPO2, que usa la
# de SB PPO2, 0.5 * mean(max((V - R)^2, (V_clip - R)^2)) (fork de Bøhn,
# ppo2.py, lineas 180-182); PPO de SB3 usaria mean((V_clip - R)^2). Hasta el
# 24 sep 2026 el perfil paper usaba la de SB3 (FORMULARIO.md D10). El perfil
# sb3 sigue con la de SB3, sin recorte: la de sus defaults. mroc/critico_ppo2.py.
CLASES_PPO = {"paper": PPOCriticoPPO2, "sb3": PPO}
PERDIDA_CRITICO = {
    "paper": "0.5 * mean(max((V - R)^2, (V_clip - R)^2)), V_clip = V_old + clip(V - V_old, "
             "-0.2, 0.2): la de SB PPO2 (fork de Bøhn, stable_baselines/ppo2/ppo2.py, "
             "lineas 180-182), mroc/critico_ppo2.py",
    "sb3": "mean((V - R)^2), sin recorte: la de stable_baselines3 PPO (ppo/ppo.py, linea 244)",
}

# ---------------------------------------------------------------------------
# POLITICA. MLP de dos capas ocultas de 64 con tanh.
#   [P] IV.C: "the default two hidden layer, 64 nodes multi layer
#   perceptron (MLP) policy"
#   [SB-pol]: MlpPolicy = "MLP (2 layers of 64)"
#   [SB3-src] policies.py:500: net_arch = dict(pi=[64, 64], vf=[64, 64])
#   [SB3-PPO]: activation_fn = Tanh
#
# DECISION PROPIA: el paper anade una capa convolucional sobre la dimension
# temporal que solo existe en el fork de SB de Bøhn (TF1). Se usa la MLP,
# que es la alternativa que el repo del paper documenta (--policy MLP).
# Justificacion en REFERENCIAS_PROTOCOLO.md seccion 2.
# ---------------------------------------------------------------------------
POLICY_KWARGS = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),
                     activation_fn=torch.nn.Tanh)

# ---------------------------------------------------------------------------
# CURRICULO. [P] IV.C lo describe cualitativamente ("beginning close to
# target setpoints and in stable conditions, until finally spanning the
# entirety of Table I"). Los rangos que se recorren son los de [C-env], no
# los de la Tabla I de [P] (REFERENCIAS_PROTOCOLO.md 3). Los numeros del
# curriculo salen del codigo [C-train]:
#   curriculum_level = 0.25       nivel inicial
#   curriculum_cooldown = 25      el comentario de [C-train] dice "episodios",
#                                 pero cuenta actualizaciones con episodios
#                                 nuevos: el callback corre en cada paso (fork
#                                 de SB, ppo2.py, linea 513) y ep_info_buf solo
#                                 crece tras cada rollout (352; [C-train] 45, 80-87)
#   if mean(success) > level:     level = min(mean(success) * 2, 1)
#   tras cada ajuste, cooldown = 15
# La tasa de exito se promedia sobre el ep_info_buf de SB, que es un deque
# de los ultimos 100 episodios: [SB] base_class.py:230 `deque(maxlen=100)`.
# ---------------------------------------------------------------------------
CURRICULO_INICIAL = 0.25
CURRICULO_COOLDOWN_INICIAL = 25
CURRICULO_COOLDOWN_TRAS_AJUSTE = 15
EP_INFO_BUF_MAXLEN = 100

# REGLAS DE AVANCE DEL CURRICULO (VERIFICACION.md 10-11).
#   "paper":      nivel = min(2 * tasa_exito, 1), la de [C-train]. Permite
#                 pasar de ~0.5 a 1.0 en una sola actualizacion; en las nueve
#                 realizaciones con perfil sb3 ese salto va seguido de un
#                 hundimiento del exito (0.01-0.21) y una recuperacion que
#                 depende de la semilla (0.04 a 0.76 a 2M).
#   "progresivo": nivel = min(nivel + CURRICULO_INCREMENTO, 1). Mismo
#                 disparador (tasa_exito > nivel) y mismos enfriamientos;
#                 solo se acota el tamano del paso. DESVIACION DECLARADA del
#                 codigo publicado; compatible con [P] IV.C ("Episode
#                 conditions are progressively made more difficult"). El
#                 incremento 0.25 es el nivel inicial de [C-train], para no
#                 introducir un numero nuevo. Decision propia, 18 sep 2026.
CURRICULO_INCREMENTO = 0.25
REGLAS_CURRICULO = ("paper", "progresivo")

# Checkpoint cada CHECKPOINT_CADA pasos de entorno: 20 por agente a 5M.
# DECISION OPERATIVA PROPIA, sin referencia. Sirven para describir la curva de
# aprendizaje (REFERENCIAS_PROTOCOLO.md 9, punto 12), no para reanudar: un
# agente cortado se repite desde cero (punto 11).
# CheckpointCallback cuenta LLAMADAS del callback, y con N_ACTORES entornos
# cada llamada son N_ACTORES pasos; SB3 (callbacks.py:245-264 y guia de
# callbacks) indica usar save_freq = max(save_freq // n_envs, 1).
# save_vecnormalize=True guarda tambien las estadisticas de normalizacion
# (callbacks.py:264, 314), sin las cuales el modelo no es utilizable.
CHECKPOINT_CADA = 250_000

# [P] IV.C: episodio maximo de 2000 pasos = 20 s a 100 Hz. Es el steps_max
# que ya trae [C-env] fixed_wing_config.json; se deja explicito.
STEPS_MAX_ENTRENAMIENTO = 2000


def semilla_de_actor(semilla, rank):
    """
    Semilla del simulador del actor `rank` del agente de semilla `semilla`:
    1000 * semilla + 100 * rank (REFERENCIAS_PROTOCOLO.md 3; VERIFICACION.md
    31). [C-train] usa semilla + rank (make_env), que con varias semillas hace
    que dos consecutivas compartan 5 de sus 6 simuladores; y PyFly siembra su
    variable de estado i con semilla + i (pyfly.py, lineas 984-993, 29
    variables), asi que tambien dos actores contiguos compartian flujos. Con
    saltos de 100 entre actores y de 1000 entre semillas no se solapan, y la
    mayor (9528) queda por debajo de las de evaluacion (10000 + caso).
    """
    return 1000 * semilla + 100 * rank


class SemillaDeActor(gym.Wrapper):
    """
    Sustituye la semilla que SB3 pasa en el primer reset (semilla + indice,
    base_vec_env.py, linea 308) por semilla_de_actor. Los reset siguientes no
    llevan semilla y continuan el mismo generador.
    """

    def __init__(self, env, semilla):
        super().__init__(env)
        self.semilla = semilla

    def reset(self, *, seed=None, options=None):
        """reset de Gymnasium con la semilla del actor en lugar de la de SB3."""
        return self.env.reset(seed=self.semilla if seed is not None else None, options=options)


def fabrica_env(escenario, rank, semilla, directorio_escenarios, config_path,
                nivel=CURRICULO_INICIAL):
    """
    Un entorno por proceso, sembrado con semilla_de_actor(semilla, rank).
    `config_path` es la configuracion del entorno (mroc.env.CONFIG_ENTORNO, o
    la copia del agente al continuar); `nivel`, el nivel de curriculo con que
    arranca (el guardado, al continuar).
    """
    from .escenarios import crear_env

    def _init():
        env = crear_env(escenario, str(config_path), directorio=directorio_escenarios,
                        config_kw={"steps_max": STEPS_MAX_ENTRENAMIENTO})
        # El nivel inicial se fija ANTES del primer reset. Si solo se fijara en
        # el callback (_on_training_start), los primeros episodios correrian a
        # dificultad completa: fixed-wing-gym 6af7cc7 (2019-11-20) "set default
        # curriculum level to 1".
        env.set_curriculum_level(nivel)
        env.reset(seed=semilla_de_actor(semilla, rank))
        # Monitor, como [C-train] (make_env, linea 153): anota la recompensa y
        # la duracion de cada episodio, de donde SB3 saca rollout/ep_rew_mean
        # y rollout/ep_len_mean (on_policy_algorithm.py, lineas 290-292). No
        # cambia observaciones, recompensas ni semillas.
        return Monitor(SemillaDeActor(env, semilla_de_actor(semilla, rank)))

    return _init


class CallbackCurriculo(BaseCallback):
    """
    Replica el bloque de curriculo de [C-train] monitor_training().

    El exito de un episodio es que las TRES variables (roll, pitch, Va)
    hayan cumplido el criterio: es la columna "All" de la Tabla III de [P].
    El entorno devuelve info["success"] como dict por estado mas la clave
    "all" ([C-env] get_metric itera history["goal"], que incluye "all";
    fixed_wing.py:379 usa history["goal"]["all"] para el criterio de exito).
    Aqui se lee "all" y, si faltara, se reduce con all() sobre los estados.
    """

    def __init__(self, ruta_csv, verbose=0, regla="paper"):
        super().__init__(verbose)
        assert regla in REGLAS_CURRICULO, regla
        self.regla = regla
        self.nivel = CURRICULO_INICIAL
        self.cooldown = CURRICULO_COOLDOWN_INICIAL
        self.exitos = deque(maxlen=EP_INFO_BUF_MAXLEN)
        self.episodios_nuevos = 0
        self.ruta_csv = Path(ruta_csv)
        self.filas = []
        self.t0 = time.time()

    # SB3 no guarda el estado de los callbacks. Para que continuar un
    # entrenamiento sea equivalente a no haberlo interrumpido, el nivel, el
    # enfriamiento y la ventana de exitos se guardan y se recargan aqui.
    def guardar(self, ruta):
        """Escribe en `ruta` (JSON) la regla, el nivel, el enfriamiento y los exitos."""
        Path(ruta).write_text(json.dumps({
            "regla": self.regla,
            "nivel": self.nivel, "cooldown": self.cooldown,
            "exitos": [bool(x) for x in self.exitos],
        }))

    def cargar(self, ruta):
        """Recupera el nivel, el enfriamiento y los exitos que escribio guardar()."""
        d = json.loads(Path(ruta).read_text())
        self.nivel, self.cooldown = d["nivel"], d["cooldown"]
        self.exitos = deque(d["exitos"], maxlen=EP_INFO_BUF_MAXLEN)

    def _on_training_start(self):
        self.training_env.env_method("set_curriculum_level", self.nivel)

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done and "success" in info:
                s = info["success"]
                todos = s["all"] if "all" in s else all(
                    bool(v) for v in s.values())
                self.exitos.append(bool(todos))
                self.episodios_nuevos += 1
        return True

    def _on_rollout_end(self):
        # [C-train] evalua el curriculo como mucho una vez por actualizacion, si
        # desde la anterior termino algun episodio (train_rl_controller.py,
        # lineas 45 y 80-87): el enfriamiento no baja en una actualizacion sin
        # episodios nuevos. Con el perfil sb3 (2048 pasos por actor y episodios
        # de 2000 como mucho) siempre termina alguno; con el del paper (128)
        # no. VERIFICACION.md 31.
        tasa = float(np.mean(self.exitos)) if self.exitos else np.nan
        hubo_episodios, self.episodios_nuevos = self.episodios_nuevos > 0, 0
        if self.nivel < 1 and self.exitos and hubo_episodios:
            if self.cooldown <= 0:
                if tasa > self.nivel:
                    if self.regla == "paper":
                        self.nivel = min(tasa * 2, 1.0)
                    else:
                        self.nivel = min(self.nivel + CURRICULO_INCREMENTO, 1.0)
                    self.training_env.env_method("set_curriculum_level",
                                                 self.nivel)
                    self.cooldown = CURRICULO_COOLDOWN_TRAS_AJUSTE
            else:
                self.cooldown -= 1

        fila = {
            "pasos": self.num_timesteps,
            "segundos": round(time.time() - self.t0, 1),
            "tasa_exito_100ep": tasa,
            "nivel_curriculo": self.nivel,
            "n_episodios_buf": len(self.exitos),
        }
        self.filas.append(fila)
        # Una fila por actualizacion, escrita en el momento: se ve durante el
        # entrenamiento y no se pierde si se corta. Al continuar se anade.
        nueva = not self.ruta_csv.exists()
        with open(self.ruta_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(fila))
            if nueva:
                w.writeheader()
            w.writerow(fila)
        if self.verbose and len(self.filas) % 20 == 0:
            print(f"  {fila['pasos']:>9d} pasos  {fila['segundos']:>7.0f} s  "
                  f"exito={tasa:.2f}  curriculo={self.nivel:.2f}")


class CheckpointConCurriculo(CheckpointCallback):
    """CheckpointCallback de SB3 que ademas guarda el estado del curriculo."""

    def __init__(self, curriculo, **kw):
        super().__init__(**kw)
        self.curriculo = curriculo

    def _on_step(self):
        if self.n_calls % self.save_freq == 0:
            self.curriculo.guardar(
                self._checkpoint_path("curriculo_", extension="json"))
        return super()._on_step()


def archivos_congelados(raiz=None):
    """
    Rutas de config/congelados.txt: lo que determina como se entrena y se
    evalua cada agente (REFERENCIAS_PROTOCOLO.md 9, punto 12).
    """
    raiz = Path(raiz) if raiz else Path(__file__).resolve().parent.parent
    lineas = (raiz / "config" / "congelados.txt").read_text().splitlines()
    return [x.strip() for x in lineas if x.strip() and not x.strip().startswith("#")]


def version_del_codigo():
    """
    Commit de git con el que se entrena y si alguno de los archivos congelados
    (config/congelados.txt) tenia cambios sin guardar, para ligar cada modelo
    al codigo exacto que lo produjo. Los demas archivos, como la memoria, no
    cuentan: se pueden editar mientras se entrena. Devuelve None si no hay git
    (por ejemplo, en una copia del repositorio sin la carpeta .git).
    """
    raiz = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=raiz,
                                capture_output=True, text=True, check=True).stdout.strip()
        cambios = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--",
                                  *archivos_congelados(raiz)],
                                 cwd=raiz, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "cambios_sin_commit_en_congelados": bool(cambios),
            "archivos_congelados": "config/congelados.txt"}


def registrar_tiempo(ruta, inicio, duracion_s, pasos_desde, pasos_hasta):
    """
    Anade a `ruta` (CSV) una fila por sesion de entrenamiento: inicio, fin,
    duracion, pasos y pasos/s, con la maquina y sus CPUs. Al continuar un
    agente se anade otra fila, sin tocar las anteriores.
    """
    nueva = not Path(ruta).exists()
    with open(ruta, "a", newline="") as f:
        w = csv.writer(f)
        if nueva:
            w.writerow(["inicio", "fin", "duracion_s", "pasos_desde", "pasos_hasta",
                        "pasos_por_s", "maquina", "cpus"])
        w.writerow([inicio, datetime.now().astimezone().isoformat(timespec="seconds"),
                    round(duracion_s, 1), pasos_desde, pasos_hasta,
                    round((pasos_hasta - pasos_desde) / duracion_s, 1),
                    platform.node(), os.cpu_count()])


def huella_del_simulador():
    """
    sha256 de los archivos del simulador que no estan en el repositorio (el
    clon de fixed-wing-gym y PyFly en .venv): la evaluacion de cada agente
    puede comprobar despues que se entreno con los mismos.
    """
    import gym_fixed_wing
    import pyfly
    archivos = {
        "gym_fixed_wing/fixed_wing.py": Path(gym_fixed_wing.__file__).parent / "fixed_wing.py",
        "pyfly/pyfly.py": Path(pyfly.__file__).parent / "pyfly.py",
        "pyfly/dryden.py": Path(pyfly.__file__).parent / "dryden.py",
        "pyfly/pyfly_config.json": Path(pyfly.__file__).parent / "pyfly_config.json",
    }
    return {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in archivos.items()}


def protocolo(args, config_path):
    """Todo lo que hace falta para reproducir el entrenamiento, con fuentes."""
    return {
        "codigo": version_del_codigo(),
        "configuracion_entorno": {
            "archivo": str(config_path),
            "sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        },
        "simulador_sha256": huella_del_simulador(),
        "perfil_hiperparametros": args.perfil,
        "escenario": args.escenario,
        "pasos_totales": args.pasos,
        "semilla": args.semilla,
        "semillas_actores": [semilla_de_actor(args.semilla, r) for r in range(N_ACTORES)],
        "algoritmo": "PPO (stable-baselines3)",
        # Los del perfil usado (antes de 24 sep 2026 aqui se escribian siempre
        # los del perfil paper, aunque el agente fuera sb3).
        "hiperparametros": {"n_actores": N_ACTORES, "clip_range_vf": None,
                            **PERFILES[args.perfil]},
        "clase_ppo": CLASES_PPO[args.perfil].__name__,
        "perdida_critico": PERDIDA_CRITICO[args.perfil],
        # Actor y critico SEPARADOS, como la MlpPolicy de SB que uso el paper
        # ([SB-src] policies.py, lineas 553-555, net_arch = [dict(vf=[64, 64],
        # pi=[64, 64])]). En SB3 net_arch=dict(pi, vf) crea dos redes
        # (torch_layers.py, MlpExtractor, lineas 247-248); lo unico compartido
        # es el extractor de caracteristicas, FlattenExtractor, que no tiene
        # parametros (torch_layers.py, lineas 31-41; policies.py, 509-511).
        "politica": {"net_arch": POLICY_KWARGS["net_arch"], "activacion": "tanh",
                     "actor_y_critico": "separados: dos MLP [64, 64] sin capas compartidas; "
                                        "el extractor compartido (FlattenExtractor) no tiene parametros"},
        "normalizacion": {"clase": "VecNormalize, como [C-train]", "norm_obs": True,
                          "norm_reward": True, "clip_obs": 10.0, "clip_reward": 10.0,
                          "gamma": GAMMA},
        "curriculo": {
            "regla": args.curriculo,
            "incremento_si_progresivo": CURRICULO_INCREMENTO,
            "inicial": CURRICULO_INICIAL,
            "cooldown_inicial": CURRICULO_COOLDOWN_INICIAL,
            "cooldown_tras_ajuste": CURRICULO_COOLDOWN_TRAS_AJUSTE,
            "ventana_episodios": EP_INFO_BUF_MAXLEN,
            "regla_paper": "si tasa_exito > nivel: nivel = min(2*tasa_exito, 1)",
            "regla_progresivo": "si tasa_exito > nivel: nivel = min(nivel + 0.25, 1)",
        },
        "episodio_max_pasos": STEPS_MAX_ENTRENAMIENTO,
        "fuentes": "REFERENCIAS_PROTOCOLO.md secciones 1-4",
        "versiones": {
            "stable_baselines3": __import__("stable_baselines3").__version__,
            "torch": torch.__version__,
        },
    }


def main():
    """
    Linea de comandos: entrena un agente, o lo continua con --continuar, y
    escribe en --salida/<nombre>/ los archivos del docstring del modulo.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--escenario", required=True,
                    help="sin_turbulencia | generico_light | mroc_severo | ...")
    ap.add_argument("--pasos", type=int, required=True,
                    help="presupuesto total, identico para todos los agentes")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--nombre", default=None,
                    help="carpeta en modelos/; por defecto ppo_<escenario>")
    ap.add_argument("--directorio-escenarios", default="scenarios")
    ap.add_argument("--salida", type=Path, default=Path("modelos"))
    ap.add_argument("--continuar", action="store_true",
                    help="cargar modelos/<nombre>/ y seguir hasta --pasos")
    ap.add_argument("--checkpoint-cada", type=int, default=CHECKPOINT_CADA,
                    help="pasos de entorno entre checkpoints")
    ap.add_argument("--perfil", choices=sorted(PERFILES), default="paper",
                    help="paper = defaults de SB PPO2 (fiel, el del plan); sb3 = defaults de SB3")
    ap.add_argument("--curriculo", choices=REGLAS_CURRICULO, default="paper",
                    help="paper = min(2*exito, 1) de train_rl_controller.py; "
                         "progresivo = incrementos de +0.25 (desviacion declarada)")
    args = ap.parse_args()

    nombre = args.nombre or f"ppo_{args.escenario}"
    carpeta = args.salida / nombre
    carpeta.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)  # la CPU va a los 6 actores, no a torch

    if args.continuar:
        # Continuar solo tiene sentido con los mismos parametros que el
        # entrenamiento guardado; si no, el resultado mezclaria dos protocolos.
        guardado = json.loads((carpeta / "protocolo.json").read_text())
        estado = json.loads((carpeta / "curriculo.json").read_text())
        pedidos = {"escenario": args.escenario, "semilla": args.semilla,
                   "perfil_hiperparametros": args.perfil}
        distintos = {k: (guardado.get(k), v) for k, v in pedidos.items() if guardado.get(k) != v}
        if estado.get("regla", "paper") != args.curriculo:
            distintos["regla del curriculo"] = (estado.get("regla", "paper"), args.curriculo)
        if distintos:
            raise SystemExit(f"--continuar con parametros distintos de los de {carpeta} "
                             f"(guardado, pedido): {distintos}")
        nivel = estado["nivel"]
    else:
        restos = [x for x in ("modelo.zip", "entrenamiento.csv", "tiempo.csv", "checkpoints",
                              "metricas_ppo") if (carpeta / x).exists()]
        if restos:
            raise SystemExit(f"{carpeta} ya tiene {', '.join(restos)}: usar otra carpeta, moverla "
                             "o, fuera del plan, --continuar")
        nivel = CURRICULO_INICIAL

    # Configuracion del entorno: la del reentrenamiento (config/, REFERENCIAS_
    # PROTOCOLO.md 3), copiada a la carpeta del agente como hace [C-train]
    # (train_rl_controller.py, lineas 220-221) para que la evaluacion use la
    # misma. Al continuar, la copia del propio agente.
    if args.continuar:
        config_path = config_de_modelo(carpeta)
    else:
        config_path = carpeta / "fixed_wing_config.json"
        shutil.copy2(CONFIG_ENTORNO, config_path)

    env = SubprocVecEnv([fabrica_env(args.escenario, i, args.semilla,
                                     args.directorio_escenarios, config_path, nivel)
                         for i in range(N_ACTORES)])
    # [C-train]: VecNormalize(SubprocVecEnv(...)) con los defaults de SB
    # (vec_normalize.py:28-29): norm_obs=True, norm_reward=True,
    # clip_obs=10, clip_reward=10, gamma=0.99. Se fijan explicitamente.
    env = VecNormalize(env, norm_obs=True, norm_reward=True,
                       clip_obs=10.0, clip_reward=10.0, gamma=GAMMA)

    cb = CallbackCurriculo(carpeta / "entrenamiento.csv", verbose=1,
                           regla=args.curriculo)

    if args.continuar:
        # Reanudar: estadisticas de VecNormalize guardadas + modelo + curriculo.
        env = VecNormalize.load(str(carpeta / "vecnormalize.pkl"), env.venv)
        env.training = True
        # Con la clase del perfil: PPO.load devolveria un PPO de SB3 y el perfil
        # paper seguiria con la perdida del critico de SB3 (D10).
        modelo = CLASES_PPO[args.perfil].load(str(carpeta / "modelo.zip"), env=env, device="cpu")
        cb.cargar(carpeta / "curriculo.json")
        ya = modelo.num_timesteps
        restantes = args.pasos - ya
        if restantes <= 0:
            raise SystemExit(f"{nombre} ya tiene {ya:,} pasos >= {args.pasos:,}")
        print(f"Continuando {nombre} desde {ya:,} hasta {args.pasos:,} pasos "
              f"(curriculo {cb.nivel:.2f})")
    else:
        modelo = CLASES_PPO[args.perfil](
            "MlpPolicy", env, **PERFILES[args.perfil],
            policy_kwargs=POLICY_KWARGS, seed=args.semilla, device="cpu",
            verbose=0,
        )
        restantes = args.pasos
        print(f"Entrenando {nombre}: {args.pasos:,} pasos, {N_ACTORES} actores, "
              f"semilla {args.semilla}, perfil {args.perfil}, curriculo {args.curriculo}")

    # Metricas internas de PPO en CSV, una fila por actualizacion: las de
    # train/ que registra PPO.train (ppo.py, lineas 287-300: perdidas,
    # entropia, KL, fraccion recortada, varianza explicada, std...; con el
    # perfil sb3 no hay clip_range_vf) mas learning_rate, las de rollout/ y
    # las de time/. [C-train] las registraba en TensorBoard
    # (tensorboard_log, linea 230). El CSV de SB3 se abre en modo "w+"
    # (logger.py, linea 333): al continuar se escribe en otra carpeta para no
    # perder el registro anterior.
    carpeta_metricas = carpeta / ("metricas_ppo" if not args.continuar
                                  else f"metricas_ppo_desde_{ya}")
    modelo.set_logger(configure(str(carpeta_metricas), ["csv"]))

    # Al continuar, el protocolo del entrenamiento original se conserva.
    nombre_protocolo = f"protocolo_desde_{ya}.json" if args.continuar else "protocolo.json"
    (carpeta / nombre_protocolo).write_text(
        json.dumps(protocolo(args, config_path), indent=2, ensure_ascii=False) + "\n")

    ckpt = CheckpointConCurriculo(
        cb, save_freq=max(args.checkpoint_cada // N_ACTORES, 1),
        save_path=str(carpeta / "checkpoints"), name_prefix="ckpt",
        save_vecnormalize=True, verbose=0)

    t0 = time.time()
    inicio = datetime.now().astimezone().isoformat(timespec="seconds")
    pasos_desde = modelo.num_timesteps
    # reset_num_timesteps=False al continuar: el contador sigue donde estaba
    # (SB3 base_class.py:387-411).
    modelo.learn(total_timesteps=restantes, callback=[cb, ckpt],
                 reset_num_timesteps=not args.continuar)
    dur = time.time() - t0
    # SB3 vuelca el registro antes de cada actualizacion (on_policy_algorithm.py,
    # learn): la fila de la iteracion k lleva las metricas de train/ de la
    # actualizacion k - 1. Sin este volcado final, las de la ultima se perderian.
    modelo.logger.dump(step=modelo.num_timesteps)
    modelo.logger.close()

    env.save(str(carpeta / "vecnormalize.pkl"))
    cb.guardar(carpeta / "curriculo.json")
    env.close()
    registrar_tiempo(carpeta / "tiempo.csv", inicio, dur, pasos_desde, modelo.num_timesteps)
    # modelo.zip, el ULTIMO y de una vez (escrito aparte y renombrado): el lote
    # y la evaluacion dan el agente por terminado en cuanto existe, asi que un
    # corte durante el guardado no deja un agente a medias que parezca hecho
    # (25 sep 2026, VERIFICACION.md 37).
    modelo.save(carpeta / "modelo_parcial.zip")
    (carpeta / "modelo_parcial.zip").replace(carpeta / "modelo.zip")

    print(f"\nListo en {dur/60:.1f} min ({restantes/dur:,.0f} pasos/s). "
          f"Total {modelo.num_timesteps:,} pasos. Nivel de curriculo final: "
          f"{cb.nivel:.2f}. Guardado en {carpeta}/")


if __name__ == "__main__":
    main()
