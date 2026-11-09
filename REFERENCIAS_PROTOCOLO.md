# Referencias del protocolo de entrenamiento y evaluacion

Este documento recoge las decisiones del protocolo experimental y la fuente
de cada una. Todos los valores del codigo tienen aqui su fuente; cuando no
la hay, o cuando el codigo se aparta de ella, se indica como decision
propia.
«Los autores» son los del articulo y del codigo de referencia ([P] y [C-*]).

Fecha: 17 de septiembre de 2026 (ultimas entradas del plan de analisis anadidas el 25 de septiembre: seccion 9, puntos 14 y 15).

## Fuentes primarias

| Clave | Referencia |
|---|---|
| [P] | Bøhn, E., Coates, E. M., Moe, S., Johansen, T. A. (2019). *Deep Reinforcement Learning Attitude Control of Fixed-Wing UAVs Using Proximal Policy Optimization*. ICUAS 2019, pp. 523-533. arXiv:1911.05478v1 (13 nov 2019). https://arxiv.org/abs/1911.05478. Paginas: se citan las impresas de ICUAS, la version de la bibliografia de la memoria (en el PDF de ICUAS, pagina del PDF = impresa - 522). |
| [C-train] | `train_rl_controller.py` del repositorio oficial del paper. https://github.com/eivindeb/fixed-wing-gym/blob/master/gym_fixed_wing/examples/train_rl_controller.py |
| [C-eval] | `evaluate_controller.py`, mismo repositorio. https://github.com/eivindeb/fixed-wing-gym/blob/master/gym_fixed_wing/examples/evaluate_controller.py |
| [C-env] | `fixed_wing.py`, mismo repositorio. https://github.com/eivindeb/fixed-wing-gym/blob/master/gym_fixed_wing/fixed_wing.py |
| [C-test] | `test_sets/test_set_wind_none_step20-20-3.npy`, mismo repositorio. Copiado a `datos/`. |
| [C-test-cond] | `test_sets/test_set_wind_{light,moderate,severe}_step20-20-3.npy`, mismo repositorio, publicados con los ejemplos en `b00938c` (22-04-2020) y reescritos en `cd691e1` (23-04-2020, "add turbuluence noise data to test set for reproducible behaviour"), que les anadio `turbulence_noise`. Cada condicion tiene sus propios 100 casos, distintos de los de [C-test]; cada caso trae el viento medio en `state` (`wind_n/e/d`, modulo 7 / 15 / 23 m/s, componente vertical descendente entre 0 y 0.25 del modulo) y el ruido de entrada de Dryden en `turbulence_noise` (4 x 1500). Los usa `mroc/replica_paper.py` desde la ruta del paquete instalado; no se copian a `datos/`. |
| [C-res] | `evaluations/eval_res_{PID,RL_MLP,RL_CNN}_{none,light,moderate,severe}.npy`, mismo repositorio: los de `none` se publicaron en `b00938c` (22-04-2020) y los de light, moderate y severe se reescribieron en `cd691e1`; resultados crudos de los autores por episodio sobre [C-test] y [C-test-cond]. Posteriores al paper y distintos de su Tabla III. Las metricas estan en el orden en que terminan los episodios de seis entornos en paralelo; solo `rewards` va por caso. `mroc/analisis_replica.py` reconstruye el orden (`VERIFICACION.md` §15 y §16). |
| [SB] | Hill, A., Raffin, A. et al. (2018). *Stable Baselines*. https://github.com/hill-a/stable-baselines - es la referencia [52] de [P] |
| [SB-PPO2] | Documentacion de `stable_baselines.PPO2`. https://stable-baselines.readthedocs.io/en/master/modules/ppo2.html |
| [SB-pol] | Documentacion de politicas de Stable Baselines. https://stable-baselines.readthedocs.io/en/master/modules/policies.html |
| [SB-src] | Codigo de Stable Baselines: `common/policies.py` lineas 553-555 (`FeedForwardPolicy`, default `net_arch = [dict(vf=[64, 64], pi=[64, 64])]`), `common/base_class.py` linea 230 (`ep_info_buf = deque(maxlen=100)`) y `common/vec_env/vec_normalize.py` lineas 28-29 (firma de `VecNormalize`). https://github.com/hill-a/stable-baselines |
| [SB3-PPO] | Documentacion de `stable_baselines3.PPO`. https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html |
| [SB3-src] | `stable_baselines3/common/policies.py` v2.9.0, linea 500 (en `.venv/`) |
| [MIL] | U.S. Department of Defense (1980). *MIL-F-8785C, Flying Qualities of Piloted Airplanes* - referencia [45] de [P] |
| [MW] | MathWorks. *Dryden Wind Turbulence Model (Continuous)*. https://se.mathworks.com/help/aeroblks/drydenwindturbulencemodelcontinuous.html - referencia [46] de [P] |
| [PyFly] | Bøhn, E. (2020). *pyfly-fixed-wing* v0.1.2. PyPI. Referencia [28] de [P] apunta al repo: https://github.com/eivindeb/pyfly |
| [X8] | Gryte, K. et al. (2018). *Aerodynamic modeling of the Skywalker X8 Fixed-Wing UAV*. ICUAS 2018 - referencia [27] de [P] |

Nota sobre [52]: [P] §IV.C dice *"the default hyperparameters in
the OpenAI Baselines implementation [52]"*, pero [52] es Stable
Baselines, no OpenAI Baselines, y [C-train] usa `stable_baselines.PPO2`.
Los defaults difieren (OpenAI Baselines `ppo2.py`: `nsteps=2048,
ent_coef=0.0, lr=3e-4`; Stable Baselines PPO2: `n_steps=128, ent_coef=0.01,
lr=2.5e-4`). Se siguen los de Stable Baselines, que son los que respaldan la
referencia y el codigo.

---

## 1. Algoritmo e hiperparametros

| Decision | Valor | Fuente | Cita |
|---|---|---|---|
| Algoritmo | PPO | [P] §IV | *"PPO was the chosen RL algorithm [...]. It is therefore the default choice of algorithm in OpenAIs projects"* |
| Hiperparametros | defaults de Stable Baselines PPO2 | [P] §IV.C; [C-train] `PPO2(policy, env, verbose=1, ...)` | *"initialized with the default hyperparameters in the OpenAI Baselines implementation [52]"* (la nota de arriba explica por que [52] es Stable Baselines) |
| `gamma` | 0.99 | [SB-PPO2] | |
| `n_steps` | 128 | [SB-PPO2] | |
| `ent_coef` | 0.01 | [SB-PPO2] | |
| `learning_rate` | 2.5e-4 | [SB-PPO2] | |
| `vf_coef` | 0.5 | [SB-PPO2] | |
| `max_grad_norm` | 0.5 | [SB-PPO2] | |
| `lam` (GAE) | 0.95 | [SB-PPO2] | |
| `nminibatches` | 4 | [SB-PPO2] | |
| `noptepochs` | 4 | [SB-PPO2] | |
| `cliprange` | 0.2 | [SB-PPO2] | |
| `cliprange_vf` | None → usa `cliprange` (0.2): recorte del critico activado | [SB-PPO2] | *"If None is passed (default), then cliprange (that is used for the policy) will be used ... To deactivate value function clipping ... you have to pass a negative value"* |
| Actores en paralelo | 6 | [P] §IV.C | *"ran with 6 parallel actors"* |
| Semillas (24 sep 2026, antes de entrenar) | La semilla *s* (0-9) fija los pesos iniciales de la red y el muestreo de acciones (`PPO(seed=s)`) y, para el actor *r* (0-5), el simulador con 1000 *s* + 100 *r*. Los 6 agentes de una semilla (3 dominios x 2 reglas) comparten ambas cosas: diseno emparejado, y F2 y F4 usan la t pareada (seccion 9) | [C-train] `make_env`: `env.seed(seed + rank)` con `seed = 0`, un solo agente. SB3 hace lo mismo, `seed + idx` (`base_vec_env.py`, linea 308), y PyFly siembra su variable de estado *i* con `seed + i` (`pyfly.py`, lineas 984-993, 29 variables) | Propio. Con `semilla + actor`, dos semillas consecutivas compartian 5 de sus 6 simuladores (mismos estados iniciales, viento y turbulencia por episodio) y dos actores contiguos compartian flujos de PyFly. Con saltos de 100 y 1000 no se solapa ninguno de los 60 simuladores (10 semillas x 6 actores; los 6 agentes de cada semilla los comparten a proposito), y la mayor semilla usada (9528) queda por debajo de las de evaluacion (10000). `mroc/entrenar_ppo.py`, `semilla_de_actor`; `tests/verificar.py` bloque 5; `VERIFICACION.md` §31 |
| Normalizacion de observaciones | `VecNormalize` | [P] §IV.C; [C-train] `VecNormalize(SubprocVecEnv(...))` | *"accomplished with the VecNormalize class of [52]"* |
| Defaults de `VecNormalize` que hereda [C-train] | `norm_obs=True, norm_reward=True, clip_obs=10, clip_reward=10, gamma=0.99` | [SB-src] `vec_normalize.py:28-29` | El paper solo menciona las observaciones; el codigo normaliza tambien la recompensa. Se replica lo que hace el codigo. |

### Decision del 17 de septiembre de 2026, tras la ablacion (sustituida el 25 por la prueba 1.d, abajo)

Del 17 al 25 sep 2026 se uso el perfil `sb3`. Los defaults de SB PPO2
traducidos a SB3 resultaron inestables (`VERIFICACION.md` §8): colapso en 1
de 2 semillas a 500k y hundimiento del agente fiel a 2M al saltar el
curriculo a 1.0. Los de SB3 (`n_steps=2048, batch_size=64, n_epochs=10,
learning_rate=3e-4, ent_coef=0`, [SB3-PPO]) resolvieron el entrenamiento en
2/2 semillas a curriculo fijo. Antes de comprometer la matriz se hizo una
prueba decisiva: un solo agente a 2M con los defaults de SB3 y el
curriculo completo; si superaba el salto a 1.0 y el test set, se adoptaba
como desviacion declarada del paper; si colapsaba, el problema era el
salto del curriculo. La regla del curriculo de [C-train] no se modifico.
`entrenar_ppo.py --perfil {paper,sb3}` deja ambos perfiles seleccionables y
registra el usado en `protocolo.json`.

Resultado de la prueba decisiva (misma fecha): el perfil `sb3` supero el
salto del curriculo (exito 0.74 a dificultad completa a 2M) y el test set del
paper (95% sin turbulencia, 98% en light, frente a 91%/88% del PID), y se
adopto para los tres agentes como desviacion declarada. Justificacion:
hiperparametros = defaults documentados de `stable_baselines3.PPO`
[SB3-PPO]; motivo = la ablacion de `VERIFICACION.md` §8 (el perfil fiel
colapsa en 1 de 2 semillas a 500k y a 2M queda en 34% en el test set). El
resto del protocolo (entorno, curriculo, criterio de exito, metricas, viento,
red) siguio siendo el del paper.

Revision del 24 sep 2026, resuelta el 25 (prueba 1.d, abajo): la
ablacion y la prueba decisiva se hicieron con la observacion del paquete (el
valor absoluto del objetivo, α y β, un solo paso), que no es la del paper
(`VERIFICACION.md` §25-26), y con un enfriamiento del curriculo que no era el
de [C-train] con el perfil paper (§31), asi que el motivo de la desviacion
podia haber dejado de valer. La comparacion se repitio con la observacion
corregida, con el diseno y el criterio registrados antes de lanzarla.

### Prueba 1.d: diseno y criterio (registrados el 25 de septiembre de 2026, antes de lanzarla)

Diseno fijado el 24 de septiembre; criterio fijado el 25, antes de entrenar.

- Agentes: perfil paper (con la perdida del critico de SB PPO2, `PPOCriticoPPO2`;
  `FORMULARIO.md` D10) y perfil
  sb3; `sin_turbulencia`; regla del curriculo del paper; 5M pasos (seccion
  4); semillas 0 y 1. Cuatro agentes a la vez, unas 2,1 h (660-710 pasos/s
  por agente, medido el 25 sep con 122.880 pasos de cada uno).
- Donde: `modelos/prueba_1d/ppo_<perfil>_sin_turbulencia_s<semilla>`,
  y no directamente en `modelos/`. Los dos sb3 se llamarian igual que dos agentes de la
  tanda 1, que los daria por hechos; la prueba sirve para decidir y no
  entra en el analisis de la seccion 9.
- Comando: `mkdir -p modelos/prueba_1d && setsid nohup scripts/prueba_1d.sh > modelos/prueba_1d/prueba.log 2>&1 &`.
  El script tiene las salvaguardas del lote (git, entorno, archivos congelados
  sin cambios, un lote a la vez, agente cortado desde cero y fallos del plan
  11: un error se reintenta una vez; si vuelve a fallar, FALLO) y no arranca
  si la tanda 1 ya empezo.
- Datos del criterio: solo `entrenamiento.csv` de cada agente, sin
  mirar el conjunto de prueba. Se lee la ultima fila: `nivel_curriculo` y
  `tasa_exito_100ep`, el exito de los ultimos 100 episodios (la ventana de
  SB, seccion 3).
- "Termina en nivel 1.0": la ultima fila tiene nivel 1.0 y lo alcanzo al
  menos 216.000 pasos antes del final, para que los 100 episodios de la
  ventana hayan empezado todos a ese nivel. Es una derivacion, no un
  parametro: los episodios duran 2000 pasos como mucho (`steps_max`) y hay 6
  actores; cada actor termina el episodio en curso en 2000 pasos suyos y
  despues al menos uno cada 2000, y con ceil(100/6) = 17 por actor bastan:
  6 x 2000 x (1 + 17) = 216.000.
- Regla, por este orden:
  1. Si algun sb3 tiene FALLO o no termina en nivel 1.0: se para. No se
     aplica la regla y se decide aparte antes de la tanda 1, sea cual sea el
     resultado del perfil paper: el motivo de la desviacion sb3 dejaria de
     valer.
  2. Si en las dos semillas el perfil paper termina en nivel 1.0 con
     `tasa_exito_100ep` igual o mayor que la del sb3 de la misma semilla:
     se vuelve al perfil paper. El empate lo gana el perfil del articulo.
     Un paper con FALLO no cumple.
  3. Si no: sigue sb3.
- Por que no basta con "llega al nivel 1.0" (el criterio del 24 sep): con
  la regla del paper el nivel pasa a 1.0 en cuanto el exito supera 0,5 y ya no
  baja (`mroc/entrenar_ppo.py`, `CallbackCurriculo`). El agente fiel de
  `VERIFICACION.md` §8 llego a 1.0 a los 1,415M pasos y despues su exito cayo
  de 0,55 a 0,03: lo habria cumplido. Comparar con sb3 en la misma semilla
  evita un umbral sin fuente.
- Aplicacion: `scripts/decidir_prueba_1d.py`, que lanza el propio script
  al terminar y escribe `modelos/prueba_1d/DECISION.txt`. Antes comprueba
  que los cuatro agentes son de este diseno (perfil, escenario, semilla,
  regla, 5M pasos, configuracion del entorno y un mismo commit sin cambios en
  los archivos congelados). Sus ramas se probaron el 25 sep con registros
  sinteticos (8 de 8).
- Si gana el perfil paper: antes de la tanda 1 hay que cambiar
  `scripts/lote_reentrenamiento.sh` (fija `--perfil sb3`, el prefijo
  `ppo_sb3` y la comprobacion del perfil), `scripts/evaluar_tanda.sh` y
  `mroc/progreso.py` (mismo prefijo), esta seccion y la estimacion de tiempo
  de la seccion 4.

### Resultado de la prueba 1.d y decision (25 de septiembre de 2026)

Lanzada el 25 sep a las 10:34, un minuto despues de registrar su diseno (10:33),
y terminada a las 12:51, sin fallos. Detalle y curvas en `VERIFICACION.md` §34.

| Agente | Nivel final | Nivel 1.0 desde | Exito final (criterio) | Exito medio del ultimo millon (descriptivo) |
|---|---|---|---|---|
| paper, semilla 0 | 1.00 | 0,56M | 0,92 | 0,90 |
| sb3, semilla 0 | 0,92 | nunca (0,92 desde 0,32M) | 0,49 | 0,27 |
| paper, semilla 1 | 1.00 | 0,70M | 0,95 | 0,94 |
| sb3, semilla 1 | 1.00 | 0,32M | 0,45 | 0,46 |

La regla registrada da PARAR: sb3 con la semilla 0 no termina en nivel
1.0 (`modelos/prueba_1d/DECISION.txt`). Decision: se vuelve al perfil
paper para los 60 agentes. Motivos:

1. La comparacion que la regla habria hecho favorece al perfil paper en las
   dos semillas: 0,92 frente a 0,49 y 0,95 frente a 0,45.
2. El motivo de la desviacion sb3 ya no vale. Con el protocolo corregido, el
   perfil paper no se hunde al llegar a 1.0: tras el salto baja (minimos de
   0,14 y 0,38) y se recupera, y pasa 4,4M y 4,3M pasos a dificultad
   completa.
3. Con la regla del curriculo de [C-train], el perfil sb3 puede quedarse en un
   nivel intermedio. El enfriamiento cuenta actualizaciones (seccion 3): con
   sb3 la primera revision llega a los 25 x 12.288 = 307.200 pasos, cuando el
   exito puede valer cualquier cosa. En la semilla 0 valia 0,46, y el nivel
   salto a min(2 x 0,46, 1) = 0,92. Desde ahi, para subir necesita mas de un
   92 % de exito, y no paso de 0,73 en 4,7M pasos. Con el perfil paper la
   revision es casi continua (al menos 25 x 768 = 19.200 pasos) y el nivel
   sube en cuanto el exito pasa el umbral: 0,25 → 0,52 → 1.0 en las dos
   semillas. En las 9 realizaciones sb3 archivadas no paso, pero puede
   pasar.
4. Una desviacion declarada menos: del protocolo de entrenamiento del paper
   solo se apartan la red (MLP, seccion 2) y la regla progresiva, que es un
   factor del diseno (seccion 9).

Limitaciones. Son dos semillas. Desde la ablacion cambiaron a la vez
la observacion (errores, sin α ni β, 5 pasos; `VERIFICACION.md` §25-26), la
perdida del critico (`FORMULARIO.md` D10), el enfriamiento del curriculo (`VERIFICACION.md` §31) y el
presupuesto (5M frente a 2M), asi que la mejora no se puede atribuir a uno
solo de esos cambios. No se miro el conjunto de prueba.
La regla progresiva no se probo con el perfil paper en esta prueba; la
comparan las tandas (F4, seccion 9).

Cambios del mismo dia, antes de la tanda 1: `scripts/lote_reentrenamiento.sh`
entrena con `--perfil paper`, comprueba ese perfil en los agentes terminados y
los nombra `ppo_<dominio>_s<n>` (regla paper) y `ppo_prog_<dominio>_s<n>`
(regla progresiva); los mismos nombres en `scripts/evaluar_tanda.sh`,
`mroc/progreso.py`, `mroc/analisis_resultados.py` y `tests/verificar.py`.
`scripts/medir_paralelo.sh` mide con el perfil paper y la seccion 4 recalcula
el tiempo. Los cuatro agentes de la prueba quedan en `modelos/prueba_1d/` y
no entran en el analisis.

### Tres semillas por agente (historial)

Sustituido el 24 de septiembre de 2026 por el plan de la seccion 9: 10
semillas por tipo de agente (0 a 9), 3 dominios x 2 reglas = 60 agentes.
Historial de la matriz de 3 semillas (modelos y resultados en
`modelos/archivo_2026-09-23/` y `datos/archivo_2026-09-23/`): se lanzo
primero con semilla 0 y 2M pasos para todos. La ablacion
(`VERIFICACION.md` §8, ronda 4) mostro que la variabilidad entre semillas es
real en este entorno (perfil `paper`: 1 de 2 semillas colapso; `sb3`: 100% y
96.7% a curriculo fijo), asi que una semilla por agente no bastaba. Se
entrenaron 2 semillas mas por agente (`scripts/lote_semillas.sh`, ahora en
`scripts/archivo/`), y lo mismo con curriculo progresivo
(`scripts/lote_curriculo.sh`, tambien en `scripts/archivo/`): 3 semillas x
3 agentes, dos veces (18 realizaciones). Segun `VERIFICACION.md` §10 y
§11, la varianza entre semillas (30-50 puntos) fue la limitacion principal de
esa matriz, no la falta de replicas.

### Traduccion a Stable-Baselines3

SB3 no tiene `nminibatches`; usa `batch_size`. Con 6 entornos y
`n_steps=128` el rollout tiene 768 muestras, y `nminibatches=4` equivale a
`batch_size=192`. `noptepochs` se llama `n_epochs`.

| SB PPO2 | SB3 PPO | Valor | Default SB3 (para ver que difiere) |
|---|---|---|---|
| `n_steps=128` | `n_steps=128` | 128 | 2048 |
| `nminibatches=4` | `batch_size=192` | 768/4 | 64 |
| `noptepochs=4` | `n_epochs=4` | 4 | 10 |
| `learning_rate=2.5e-4` | `learning_rate=2.5e-4` | 2.5e-4 | 3e-4 |
| `ent_coef=0.01` | `ent_coef=0.01` | 0.01 | 0.0 |
| `cliprange=0.2` | `clip_range=0.2` | 0.2 | 0.2 |
| `lam=0.95` | `gae_lambda=0.95` | 0.95 | 0.95 |
| `gamma=0.99` | `gamma=0.99` | 0.99 | 0.99 |
| `vf_coef=0.5` | `vf_coef=0.5` | 0.5 | 0.5 |
| `max_grad_norm=0.5` | `max_grad_norm=0.5` | 0.5 | 0.5 |
| `cliprange_vf=None` (= usa cliprange) | `clip_range_vf=0.2` | 0.2 | None (sin recorte) |
| perdida del critico `.5 * mean(max(...))` (`ppo2.py`, lineas 180-182 del fork de Bøhn) | `PPOCriticoPPO2` (`mroc/critico_ppo2.py`) | la de PPO2 | `F.mse_loss(R, V_clip)` (`ppo/ppo.py`, linea 244) |

Fuente de los defaults de SB3: [SB3-PPO]. Seis de los once difieren de los
defaults de SB3 (n_steps, batch_size, n_epochs, learning_rate, ent_coef y
clip_range_vf; `VERIFICACION.md` §31): dejarlos sin fijar no seria "entrenar
como el paper". La semantica de `None` en `clip_range_vf` es opuesta en las
dos bibliotecas: hasta el 17 sep 2026 `entrenar_ppo.py` entreno sin recorte
del critico.

La perdida del critico no se traduce con un parametro (`FORMULARIO.md` D10, corregida el 24
sep 2026). Con `clip_range_vf=0.2`, SB3 recorta el critico como SB PPO2,
pero su perdida es `F.mse_loss(R, V_clip)` (`ppo/ppo.py`, linea 244): solo el
termino recortado y sin el factor 1/2. SB PPO2 usa `.5 * mean(max((V - R)^2,
(V_clip - R)^2))` (fork de Bøhn, `stable_baselines/ppo2/ppo2.py`, lineas
180-182, commit `ece376f`; hill-a/stable-baselines, 176-178 del commit
`45beb24`). El
perfil paper entrena ahora con `PPOCriticoPPO2`, copia de `PPO.train` de SB3
2.9.0 con esa sola linea cambiada (`tests/verificar.py`, bloque 5, compara
las dos fuentes y el valor de la perdida). El perfil sb3 usa la de SB3.
`protocolo.json` registra la clase y la perdida de cada agente
(`clase_ppo`, `perdida_critico`). `FORMULARIO.md` ec. 7.12;
`VERIFICACION.md` §32.3.

---

## 2. Politica (red neuronal)

| Decision | Valor | Fuente | Cita |
|---|---|---|---|
| Base | MLP de 2 capas ocultas de 64 | [P] §IV.C; [SB-pol] | *"the default two hidden layer, 64 nodes multi layer perceptron (MLP) policy"*; [SB-pol]: *"MLP (2 layers of 64)"* |
| Extension del paper | capa convolucional previa con 3 filtros sobre la dimension temporal | [P] §IV.C | *"first processed in a convolutional layer with three filters spanning the time dimension"* |
| Disponibilidad | la CNN requiere el fork de SB de Bøhn; el repo ofrece MLP como alternativa | [C-train] `--policy MLP\|CNN` y mensaje *"you need to use the stable-baselines fork at github.com/eivindeb/stable-baselines"* | |
| Equivalencia SB3 | `net_arch = dict(pi=[64, 64], vf=[64, 64])`, activacion Tanh | [SB3-src] linea 500; `activation_fn = nn.Tanh` por defecto en `ActorCriticPolicy` (SB3 2.9.0) | |

Topologia actor/critico, verificada en la fuente el 17 de septiembre de
2026: la `MlpPolicy` de Stable Baselines construye actor y critico
separados, cada uno con dos capas de 64: Stable Baselines, `stable_baselines/common/policies.py`, clase `FeedForwardPolicy` (base de `MlpPolicy`), lineas 553-555: `if net_arch is None: layers = [64, 64]; net_arch = [dict(vf=layers, pi=layers)]`. Por tanto
`dict(pi=[64, 64], vf=[64, 64])` en SB3 es la traduccion exacta (`VERIFICACION.md` §8). SB3
elimino las capas compartidas en v1.8.0, lo que no afecta a la reproduccion
del paper. En SB3 lo unico comun a los dos es
el extractor de caracteristicas, `FlattenExtractor`, que no tiene parametros
(`torch_layers.py`, lineas 31-41, y `policies.py`, 509-511; las dos redes,
`torch_layers.py`, 247-248). Desde el 24 sep 2026, `protocolo.json` lo
registra (`politica.net_arch` = `{"pi": [64, 64], "vf": [64, 64]}` y
`politica.actor_y_critico`), y `tests/verificar.py` (bloque 5) comprueba que
las dos redes no comparten parametros.

DECISION PROPIA: usar la MLP [64, 64] en lugar de la
CNN-MLP del paper. Argumento: [P] §V.A atribuye la mejora principal a la
eleccion del vector de observacion y a incluir *"five previous time steps"*,
no a la convolucion, que se presenta como economia de parametros (*"scaling
more favorably in parameter count"*). La MLP es la politica que el propio
repo documenta como alternativa. Es una desviacion y se declara. El
argumento supone la observacion del paper, que solo se usa desde el 24 sep
2026: errores, sin α ni β y cinco pasos previos (seccion 3, fila
*Observacion*; `VERIFICACION.md` §25 y §26).

---

## 3. Entorno y episodio

| Decision | Valor | Fuente | Cita |
|---|---|---|---|
| Frecuencia / paso | 100 Hz, dt = 0.01 s | [P] §IV.C | *"a typical sampling frequency for autopilots is 100 Hertz, and the simulator therefore advances 0.01 seconds"* |
| Longitud maxima de episodio (entrenamiento) | 2000 pasos = 20 s | [P] §IV.C; [C-env] `steps_max: 2000` | *"terminated after a maximum of 2000 time steps, corresponding to 20 seconds"* |
| Fin por el limite de pasos | truncamiento, no terminacion: SB3 suma a la recompensa del ultimo paso el valor descontado de la observacion final (`mroc/env.py`, `step`; SB3 `common/on_policy_algorithm.py`, lineas 234-245) | [P] §IV.C, p. 528: *"the task at hand is not truly episodic in the sense of having natural terminal states"*; Andrychowicz et al. (2021), §3.6, pp. 7-8 (fin por limite de pasos) | DIFERENCIA con [C-train], no listada hasta el 24 sep 2026 (FORMULARIO.md ec. 6.6 y D5). [C-train] usa la API de cuatro valores de gym y el PPO2 de [SB] no distingue truncamiento (`stable_baselines/ppo2/ppo2.py`, lineas 510-523, commit `45beb24`: `nextnonterminal = 1 - done`), asi que trataba el limite de 2000 pasos como fin de episodio, sin arranque con el valor |
| Modelo del avion y de los actuadores | el de [PyFly] 0.1.2 sin cambios: coeficientes de `x8_param.mat`; elevones de segundo orden con ω0 = 100 rad/s, ζ = 1.71, tasa maxima de 200°/s y deflexion de -30° a +35° (`pyfly_config.json`, lineas 148-173); de ahi salen el elevador virtual de -30° a 35°, el aleron virtual de -32.5° a 32.5° (`pyfly.py`, lineas 502-526) y, con la accion escalada, δe = +2.5° para la accion nula (`fixed_wing.py`, linea 459) | [P] §III.C, p. 526, ec. (21): *"ω0 = 100 and ζ = 1/√2"*, *"constrained to ±30 degrees and ±200 degrees per second"*; §III.A, p. 526: los coeficientes *"are taken from [27]"* ([X8]) | DISCREPANCIAS de [P] con su propio codigo, declaradas el 24 sep 2026 (FORMULARIO.md ecs. 1.2-1.3, 1.6-1.7 y 4.1; D1, D2 y D20). Se replica el codigo, con el criterio de la seccion 1. (a) ζ = 1.71 frente a 1/√2: polos en -32.3 y -309.7 rad/s, sobreamortiguado, frente a -70.7 ± j70.7 rad/s (calculo de la comprobacion). (b) Deflexion de -30° a +35° frente a ±30°; el PID satura el aleron en ±30° y el elevador en -30°/+35° (seccion 6). (c) Varios coeficientes de `x8_param.mat` no son los de la tabla V de [X8] (p. 831): C_m0 0.018, C_mα -0.2524, C_mδe -0.2292 y C_nr -0.072; C_Dp no esta en la tabla; el polinomio de resistencia de Gryte esta comentado (`pyfly.py`, linea 1219), y C_mq va con b/(2 Va), como en [X8] y no como en Beard y McLain (2012), con c/(2 Va) |
| Rangos de condiciones iniciales y objetivos | Los del codigo de [P], no los de su Tabla I. En nivel 1.0, medidos el 24 sep 2026 en 2000 reinicios: φ ±110° inicial / ±60° objetivo; θ ±45° / ±25°; ψ ±30° (no escala con el curriculo); ω ±60°/s; α ±25.4° y β ±26° (salen de las componentes de la velocidad: u 10-23, v y w ±5 m/s); Va 10-23.7 m/s inicial / 15-28 objetivo. El objetivo se sortea ademas a no mas de `delta` del estado inicial: 180°, 45° y 6 m/s en nivel 1.0 | [C-env] `fixed_wing_config.json`, con los mismos rangos en el commit del paper (`131fc42`, 14-11-2019, *"add correct config file"*) y en el usado (`877e4ba`); el archivo si cambia en otras claves (ruido, bandas, restricciones, metricas: `VERIFICACION.md` §8); la guinada, [PyFly] `pyfly_config.json`, porque la config del entorno no la fija. Sorteo del objetivo: `fixed_wing.py` lineas 480-494 | DISCREPANCIA de [P] con su propio codigo. La Tabla I dice φ ±150° inicial, θ ±30° objetivo, ψ ±60° y Va 12-30 m/s, inicial y objetivo; coinciden θ inicial, φ objetivo, ω, α y β. Decision (24 sep 2026): se usan los rangos del codigo, con el criterio del resto del protocolo (se replica lo que hace el codigo, como con la normalizacion de la recompensa, seccion 1); son ademas los de todos los resultados hasta la fecha. El conjunto de prueba [C-test] no cabe entero en estos rangos: 46 de sus 100 casos tienen una Va, inicial (hasta 28 m/s) u objetivo (14.0-30.8), que no se da en entrenamiento, y 54 una guinada inicial por encima de ±30°; encaja con la Tabla I. `tests/verificar.py` bloque 4; `VERIFICACION.md` §24. Con viento (25 sep 2026, antes de la tanda 1): la velocidad sorteada es respecto al aire y se le suma el viento medio (`mroc/env.py`, `_velocidad_respecto_al_aire`), asi que la Va inicial tiene estos rangos en los tres dominios. Hasta ese dia era respecto a tierra: con 7 m/s de viento, la Va inicial en nivel 0.25 iba de 8 a 25 m/s (`VERIFICACION.md` §36). |
| Curriculo | dificultad creciente desde condiciones cercanas al objetivo hasta los rangos completos (nivel 1.0, fila anterior) | [P] §IV.C | *"beginning close to target setpoints and in stable conditions, until finally spanning the entirety of Table I"*; en el codigo, *Table I* son los rangos de la fila anterior |
| Que hace el nivel | multiplica el semiancho de cada rango, y el `delta` del objetivo, alrededor de su punto medio: en 0.25, φ ±27.5° inicial / ±15° objetivo, θ ±11.25° / ±6.25°, ω ±15°/s | [C-env] `fixed_wing.py` `set_curriculum_level`, lineas 224-285 (242 y 264) | Consecuencia del codigo, medida el 24 sep 2026: en 0.25 el objetivo de Va sale siempre 19.875 m/s. Su rango es 19.875-23.125, pero la Va inicial no pasa de 18.2 m/s y el `delta` escalado es 1.5 m/s. `tests/verificar.py` bloque 4. Desde el 25 sep 2026, tambien con viento; antes, solo sin el (`VERIFICACION.md` §36). |
| Implementacion del curriculo | nivel inicial 0.25; sube a `min(2 * tasa_exito, 1)` cuando la tasa de exito supera el nivel actual; enfriamiento inicial 25 y 15 tras cada ajuste, contados en actualizaciones en que termino algun episodio | [C-train] `curriculum_level = 0.25`, `curriculum_cooldown = 25`, bloque `if curriculum_level < 1` (`curriculum_cooldown = 15` tras ajustar); el bloque solo corre si desde la llamada anterior entro un episodio nuevo en `ep_info_buf` (`train_rl_controller.py`, lineas 45 y 80-87) | El paper solo lo describe cualitativamente; los numeros salen del codigo. El comentario de [C-train] dice *"Minimum number of episodes"*, pero cuenta actualizaciones con episodios nuevos: el callback se llama en cada paso (fork de SB, `ppo2.py`, linea 513, commit `ece376f`) y `ep_info_buf` solo crece tras cada rollout (linea 352), asi que el bloque corre como mucho una vez por actualizacion. Corregido el 24 sep 2026: hasta entonces el enfriamiento bajaba en todas las actualizaciones; con el perfil sb3 da igual (2048 pasos por actor frente a episodios de 2000 como mucho: siempre termina alguno), con el del paper (128) no (`VERIFICACION.md` §31) |
| Variante "progresivo" del curriculo (estudio del 18 sep 2026; desde el 24 sep, segundo factor del reentrenamiento, seccion 9 plan 1) | mismo disparador y enfriamientos; incremento acotado a +0.25 por ajuste (0.25 → 0.50 → 0.75 → 1.0) | [P] §IV.C *"progressively made more difficult"*; el 0.25 es el nivel inicial de [C-train] | DESVIACION DECLARADA del codigo publicado. Motivo: las nueve realizaciones muestran que el salto de ~0.5 a 1.0 de la regla original va seguido de un hundimiento del exito (0.01-0.21) y una recuperacion que depende de la semilla (`VERIFICACION.md` §10 y §11), todas con el perfil sb3; con el perfil paper, en la prueba 1.d, el exito baja y se recupera en las 2 semillas (seccion 1). Desde el 24 sep se mantiene como factor del diseno (OE5). `entrenar_ppo.py --curriculo progresivo`; agentes `ppo_sb3_prog_<escenario>_s<k>` en la matriz archivada y `ppo_prog_<dominio>_s<k>` en el reentrenamiento. |
| Ventana sobre la que se promedia la tasa de exito del curriculo | ultimos 100 episodios | [SB-src] `base_class.py:230` `deque(maxlen=100)`; [C-train] itera `ep_info_buf` | |
| Definicion de "exito" de un episodio para el curriculo | las tres variables (φ, θ, Va) dentro de banda a la vez en al menos 95 de 100 pasos seguidos (`success_streak_fraction: 0.95`, `success_streak_req: 100`; `config/fixed_wing_config.json`, lineas 133-135) | [C-env] `fixed_wing.py:379` usa `history["goal"]["all"]`; `get_metric("success")` devuelve `all` junto a cada estado (lineas 1116-1128; la fraccion, 1123-1124); [C-train] promedia `info["success"]["all"]`. El 0.95 es el de la configuracion del paquete y de los dos modelos de los autores | Coincide con la columna *All* de la Tabla III de [P]. Sin fuente en [P]: el criterio de [P] §IV.D, p. 529 (*"remain within the bounds for at least 100 consecutive time steps"*) es el de la evaluacion, con fraccion 1 (seccion 5). El 0.95 solo afecta al curriculo; no estaba documentado hasta el 24 sep 2026 (FORMULARIO.md ec. 6.4 y D4) |
| Recompensa | la del codigo de [P], ecuacion (30) con norma L1 y recorte: ζ = (3.2, 3.2, 25, 60) y recorte 0.3 en alabeo, cabeceo y Va; el termino de la accion, sin recorte; un termino `action_bound` (lineal, escala 1) que penaliza la parte de la accion que pasa de ±1.5 (`bounds_multiplier` 1.5; `fixed_wing.py` lineas 187-191 y 694-698); y `step_fail` al terminar por restriccion | [P] §IV.C (ecuacion 30: ζ = (3.3, 2.25, 25, 60), γ = (0.3, 0.3, 0.3, 0.1)); [C-env] `fixed_wing_config.json`, bloque `reward` (igual en el paquete y en los dos modelos de los autores); `fixed_wing.py` lineas 674-745 (recorte con `component.get("max", None)`, linea 739) | Se usa la del entorno sin tocarla. DISCREPANCIAS articulo/codigo, declaradas: ζ1 = 3.2 y no 3.3, ζ2 = 3.2 y no 2.25; γ4 = 0.1 no se aplica (el termino de la accion no tiene `max`); la ventana de 5 acciones da 4 diferencias, y la ecuacion suma 5; el termino `action_bound` no esta en el paper (`VERIFICACION.md` §8 y §31). Consecuencia, declarada el 24 sep 2026: la recompensa por paso no queda en el rango [-1, 0] de [P] (p. 529, *"all negative rewards in the normalized range of -1 to 0"*) y no tiene cota inferior: con acciones alternas ±10 da -29.8 por paso (`tests/verificar.py`, bloque 4), y `step_fail` tiene cota -1999, si falla en el primer paso (FORMULARIO.md ecs. 5.5-5.6 y D3). La lectura de cinco diferencias sale del preprint de [P], que imprime los subindices $t-i$ y $t-1-i$; el PDF de ICUAS no imprime esos signos menos (FORMULARIO.md ec. 5.1) |
| Accion | escalada a [-1, 1] y reescalada a los actuadores | [P] §IV.B; [C-env] `scale_space: true` | *"tuned wrt. a symmetric action space with a small range (e.g. -1 to 1)"* |
| Observacion | 12 entradas en cada uno de los 5 ultimos pasos (60 valores): alabeo, cabeceo y Va; las tres velocidades angulares; los errores de alabeo, cabeceo y Va; y, por cada actuador, cuanto cambio su consigna en los 5 pasos anteriores. Archivo: `config/fixed_wing_config.json` | [P] §V.A, p. 530: *"reducing the observation vector to only the essential components, i.e. the current airspeed and roll and pitch angles, the current angular velocities of the UAV, and the state errors, helped the RL controller improve significantly faster than other, larger observation vectors. Including values for several previous time steps (five was found to a good choice) further accelerated training"*; nota 6: α y β serian esenciales *"in the more extreme and nonlinear regions of the state space"*. Los dos modelos entrenados de los autores (`examples/models/{mlp,cnn}_controller/fixed_wing_config.json`, commit `b00938c`, 22-04-2020): errores (`"value": "relative"`) y sin α ni β; el CNN, `length: 5` | Corregido el 24 sep 2026 (`VERIFICACION.md` §25). Hasta entonces se usaba la del paquete (`fixed_wing_config.json`, igual desde el commit del paper `131fc42`): el valor absoluto del objetivo en lugar del error, y α y β; 14 entradas. Pasos previos: 5 (decision del 24 sep 2026), con la decision de la nota bajo esta tabla; el modelo MLP de los autores usa 1 (`VERIFICACION.md` §26). Al reiniciar con varios pasos, el codigo suma a cada entrada un ruido uniforme de ±dt (`fixed_wing.py` lineas 792-795 y 831-832), que se replica. Convenciones del codigo que se replican y se declaran: (a) el error es objetivo − estado, salvo en el alabeo, donde es estado − objetivo (`fixed_wing.py` lineas 890-913; la recompensa usa el valor absoluto, linea 739); (b) donde [P] §IV, p. 527, dice *"a moving average of previous actuator setpoints"*, el codigo da la suma de los cambios de cada consigna en los ultimos 5 pasos (lineas 821-828) |
| Viento y turbulencia durante el entrenamiento | NINGUNO | [P] §IV.C | *"No wind or turbulence forces are enabled during training of the controller."* |

Decision (24 sep 2026): que se sigue cuando el texto y el codigo
discrepan. Se sigue la configuracion del entorno del modelo principal del
paper, el que usa la capa convolucional
(`examples/models/cnn_controller/fixed_wing_config.json`): que observa el
agente, como se escala la accion, la recompensa y los rangos. La red no se toma
de ese modelo: es la MLP sin capa convolucional de la seccion 2, y por eso la
observacion se le pasa como vector (`shape: vector`) en lugar de como matriz
(`shape: matrix`), que es lo que necesita la convolucion. Esa configuracion
coincide con el texto en la observacion y en el escalado de la accion; en los rangos, la recompensa y la media de las
acciones difiere del texto, como el resto del codigo, y se sigue el codigo.
La del modelo MLP de los autores queda como referencia descriptiva: difiere
en 1 paso previo, ±360°/s de velocidad angular maxima, bandas de exito de 3°
y accion sin escalar, y su archivo parece de una version anterior del codigo
(`VERIFICACION.md` §26).

### Decisiones del 17 de septiembre de 2026

- Tres politicas, no dos: PPO-sin-turbulencia (fiel a [P] §IV.C),
  PPO-light (dominio `generico_light`) y PPO-MROC (dominio `mroc_severo`,
  anclado en los 299 reportes con cizalladura declarada en 2012-2025,
  `datos/eventos_ws.csv`). La
  matriz pasa a ser 4 controladores x escenarios (desde el 24 sep, el PID y 6
  tipos de PPO: 3 dominios x 2 reglas).
- Politica MLP [64, 64] tanh (seccion 2).
- Escenarios con viento medio + Dryden, como [P] §IV.D (seccion 7).

### PPO generico: que es "entrenado como el paper" (resuelto arriba)

El planteamiento inicial describia la celda PPO-generico como
*"entrenado como el paper"*. Segun [P] §IV.C, eso significa sin
turbulencia: el agente del paper nunca la vio en entrenamiento y su
generalizacion a ella es el resultado de [P] §V.B
(*"generalizes well to situations and tasks not encountered during
training"*). Las dos lecturas quedan resueltas con las tres politicas:

- PPO-sin-turbulencia, fiel a [P]: es la lectura literal del texto.
  Frente a PPO-MROC, entrenado con Dryden del MROC,
  mide si entrenar *con* turbulencia especifica del sitio aporta algo frente
  a la generalizacion del agente que no la vio.
- PPO-light, entrenado con el preset `light` (W_20 = 15 kt) de PyFly,
  como decia el planteamiento inicial: compara dos agentes que vieron
  turbulencia de distinto origen. No reproduce al paper; por eso se renombro.

Los escenarios de evaluacion (`generico_light`, `mroc_*`) no cambian.

---

## 4. Presupuesto de entrenamiento

| Decision | Valor | Fuente | Cita |
|---|---|---|---|
| Convergencia reportada | ~2 millones de pasos | [P] §V | *"The model converges after around two million time steps of training"* |
| Default del codigo | 5 millones | [C-train] `training_steps = int(5e6)` | El script se anadio el 22-04-2020 (commit `b00938c`, *"add examples demonstrating how to use the fixed-wing gym and reproducing the paper"*), cinco meses despues del paper; no existe en el commit del paper (`131fc42`, 14-11-2019). Igual en `877e4ba` |
| Hardware del paper | i7-9700k + RTX 2070, ~1 h para los 2M | [P] §V | |
| Hardware de este trabajo | CPU Intel i9-13900 (24 nucleos, 32 hilos), torch 2.14 para CPU; con un agente solo, ~27 min para los 2M y ~68 min para los 5M con el perfil sb3, y ~58 min para los 5M con el perfil paper en la medida corta (seccion 4, abajo) | Propio (24 sep 2026): [P] §V solo describe su maquina (*"The controller was trained on a desktop computer with an i7-9700k CPU and an RTX 2070 GPU"*), sin decir que la GPU sea necesaria, y [C-train] no configura dispositivo. El dispositivo no cambia el algoritmo ni los calculos, solo la velocidad. Con `MlpPolicy`, Stable-Baselines3 recomienda CPU (`common/on_policy_algorithm.py`, lineas 150-158) y el 85 % del tiempo es la simulacion de PyFly, que solo corre en CPU (`VERIFICACION.md` §21) | No es desviacion de metodo; la de la politica (MLP en vez de CNN-MLP) se declara en la seccion 2 |

DECISION PROPIA: presupuesto identico para todos los
agentes (3 dominios x 2 reglas x 10 semillas), fijado antes de entrenar.

### Decision (24 de septiembre de 2026): 5M pasos para los 60 agentes

5.000.000 de pasos por agente, identicos para los 60 y sin ampliacion
posterior. Sustituye a la decision del 17 de septiembre (abajo). Motivos:

1. Los 2M de [P] describen cuando convergio su agente. [P] §V dice
   *"The model converges after around two million time steps of training"*:
   es donde convergio *su* configuracion (la regla del curriculo de
   [C-train]). [P] no dice cuantos pasos entreno en total. En este trabajo,
   los 9 agentes de la matriz archivada con esa regla llegaron al nivel 1.0
   entre los 528k y los 848k pasos (`entrenamiento.csv` de
   `modelos/archivo_2026-09-23/`), algo compatible con esa cifra.
2. La regla progresiva es propia y mas lenta. En la matriz archivada, 7
   de los 9 agentes progresivos terminaron los 2M en el nivel 0.75: los 6 de
   los dominios con turbulencia y 1 de los 3 sin ella. Los otros dos, ambos
   sin turbulencia, llegaron al 1.0 a los 1.36M y a los 1.76M
   (`VERIFICACION.md` §11, punto 4). Se evaluaron en los casos de prueba sin
   haber entrenado nunca a dificultad completa, y su resultado mezclaba el
   efecto de la regla con el de no terminar el curriculo, que es justo lo que
   OE5 quiere separar.
3. 5M tiene fuente y da margen. Es el valor por defecto de
   [C-train] (`training_steps = int(5e6)`), el script que los autores
   publicaron para reproducir el paper (fila de arriba). Incluso el agente
   progresivo mas lento observado (1.0 a los 1.76M) tendria 3.24M pasos a
   dificultad completa, mas que los 2M enteros de antes.
4. Fijado antes de entrenar y sin ampliaciones. Se retira la posibilidad de
   "continuar hasta 5M si la curva de exito no se ha estabilizado", que no
   tenia criterio operativo y habria sido una decision tomada a la vista de
   los resultados.

Limitaciones. No garantiza que todos los agentes lleguen al nivel 1.0: de los
progresivos con turbulencia no se sabe cuando llegarian, porque ninguno llego
en 2M. El nivel final de cada agente se reporta (`entrenamiento.csv`); si
alguno no llega se declara, y no es motivo para ampliar su presupuesto.

Coste con el perfil paper (desde el 25 sep 2026, seccion 1), medido ese
dia con `scripts/medir_paralelo.sh` (60.000 pasos por agente, perfil paper y
la configuracion actual, observacion de 5 pasos incluida):
- Con 6 actores y `n_steps` = 128, cada actualizacion son 768 pasos: 6.511
  actualizaciones, 5.000.448 pasos por agente, los mismos para los 60. SB3
  completa la ultima actualizacion; el PPO2 del fork de [C-train] habria
  hecho 6.510, 4.999.680 pasos (`n_updates = total_timesteps // n_batch`,
  `ppo2.py`, linea 323, commit `ece376f`).
- Una tanda de 18 agentes son 90,0M pasos a 3.543 pasos/s con 9 a la vez:
  unas 7,1 h (estimacion previa; las tandas reales duraron 8 h 30 min y
  9 h 11 min con sus evaluaciones, `VERIFICACION.md` §44-45).
- La cuarta tanda, 6 agentes, son 30,0M pasos a 3.243 pasos/s: unas 2,6 h.
- En total, unas 24 h de entrenamiento, mas la evaluacion.
- Un agente solo mide 1.448 pasos/s: unos 58 min. Los entrenamientos reales
  van mas lentos que la medida corta (abajo, un 24 % con sb3); en la prueba
  1.d, con 4 agentes a la vez, los 2 del perfil paper tardaron 2,2 h (643 pasos/s cada uno). Los
  tiempos reales de las tandas estan en `VERIFICACION.md` §41-46.
- Son 20 checkpoints por agente, en lugar de 8.

Hasta el 25 sep, con el perfil sb3 (historial; mediciones de
`VERIFICACION.md` §21): rollouts de 2048 x 6 = 12.288 pasos, 407 por agente,
5.001.216 pasos; 7,4 h por tanda de 18 (3.387 pasos/s con 9), 2,7 h la cuarta
(3.107 pasos/s), unas 25 h en total y 26 h con la observacion de 5 pasos, que
mide un 4 % mas lenta (`VERIFICACION.md` §26); un agente solo, 68 min a 1.220 pasos/s.

Es una decision de diseno, no la cifra del
paper: el paper situa la convergencia de su configuracion hacia los 2M, y aqui
se usa el valor por defecto del codigo de los autores para que las dos reglas
del curriculo terminen de recorrerlo.

Rendimiento medido el 17 de septiembre de 2026 con `mroc/entrenar_ppo.py`
(50.000 pasos, 6 actores, CPU de 24 nucleos y 32 hilos, torch 2.14 CPU): 1.538
pasos/s en microbenchmark. Un entrenamiento real de 2M pasos midio despues
1.220 pasos/s (~27 min), un 24% mas lento que la extrapolacion
(`VERIFICACION.md` §8); la proyeccion de 5M (~68 min) usa esta cifra, no la
del microbenchmark.

Decision del 17 de septiembre de 2026 (sustituida el 24 por la de arriba):
2M pasos por agente, la cifra de convergencia de [P] §V, con checkpoints
y posibilidad de continuar hasta 5M (el default de [C-train]), con el mismo
criterio para todos, si la curva de exito no se habia estabilizado. Para
reanudar, el idioma documentado por SB3: `PPO.load(ruta, env=env)` seguido
de `learn(..., reset_num_timesteps=False)`, para que el contador de pasos
continue (SB3, guia *Examples*, seccion *Advanced Saving and Loading*;
`base_class.py:387-411` en v2.9.0).

Checkpoints cada 250.000 pasos con `CheckpointCallback(save_vecnormalize=True)`
(SB3 `callbacks.py:245-264`; el parametro `save_freq` cuenta llamadas del
callback, y con varios entornos hay que usar `max(save_freq // n_envs, 1)`,
guia de callbacks de SB3). El estado del curriculo (nivel, enfriamiento y
ventana de exitos) no lo guarda SB3: lo persiste el propio script en
`curriculo.json`, porque sin el, continuar no seria equivalente a no haber
interrumpido. Detalle de implementacion propio, sin referencia externa.

Registro del entrenamiento (decision del 24 sep 2026). Cada agente
guarda, en `modelos/<nombre>/`:

| Archivo | Que contiene | Fuente |
|---|---|---|
| `entrenamiento.csv` | Por actualizacion: pasos, segundos, tasa de exito de los ultimos 100 episodios, nivel del curriculo | Propio (`CallbackCurriculo`) |
| `metricas_ppo/progress.csv` | Por actualizacion: las metricas internas de PPO (perdidas de politica y de valor, entropia, KL aproximada, fraccion recortada, varianza explicada, std, tasa de aprendizaje), la recompensa y la duracion media por episodio, y los pasos por segundo. Al continuar, `metricas_ppo_desde_<pasos>/` | Registro CSV de SB3 (`logger.configure`); metricas de `ppo.py`, lineas 287-300, y de `on_policy_algorithm.py`, lineas 289-297. [C-train] las registraba en TensorBoard (`tensorboard_log`, linea 230) |
| `tiempo.csv` | Una fila por sesion: inicio, fin, duracion, pasos, pasos/s, maquina y CPUs | Propio |

La recompensa por episodio necesita el envoltorio `Monitor` en cada entorno,
el mismo que usa [C-train] (`make_env`, linea 153). SB3 vuelca el registro
antes de cada actualizacion, asi que la fila de la iteracion k lleva las
metricas de la actualizacion k - 1. Un volcado final recoge la ultima.
Registrar no cambia el entrenamiento: un agente de 24.576 pasos entrenado con
y sin registro da pesos identicos bit a bit (`VERIFICACION.md` §27).

---

## 5. Evaluacion

| Decision | Valor | Fuente | Cita |
|---|---|---|---|
| Longitud maxima (evaluacion) | 1500 pasos = 15 s | [P] §IV.D; [C-eval] `"steps_max": 1500` | *"a maximum of 1500 time steps, corresponding to 15 seconds"* |
| Criterio de exito | error dentro de ±5° (φ, θ) y ±2 m/s (Va) durante 100 pasos consecutivos | [P] §IV.D; [C-eval] `success_streak_req: 100`, `bound: 5/5/2` | *"remain within the bounds for at least 100 consecutive time steps... ±5° for the roll and pitch angles, and ±2m/s for the airspeed"* |
| Episodio termina al lograr exito | si | [C-eval] `"on_success": "done"`, `success_streak_fraction: 1` | |
| Conjunto de prueba | 100 escenarios fijos (estado inicial + objetivo) | [P] §IV.D; [C-test] tiene exactamente 100 | *"100 sets of initial conditions and target setpoints are generated"* |
| Como se generaron | segun [P], objetivos a 20-30° y 3-4 m/s del estado inicial | [P] §IV.D | *"set to 20-30 degrees and 3-4 m/s deviation from the initial state"*. DISCREPANCIA con el propio archivo, medida el 24 sep 2026 en `datos/test_set_wind_none_step20-20-3.npy` (identico al de los autores): la diferencia de alabeo va de 15.6° a 45° (42 % en 20-30°), la de cabeceo de 10.3° a 22.5° (32 %) y la de Va de 2.75 a 3.25 m/s (53 % en 3-4). Se usa el archivo, como [C-eval] (`VERIFICACION.md` §31) |
| Metricas | exito, tiempo de subida, tiempo de establecimiento, sobreoscilacion, variacion de control | [P] §IV.D; [C-eval] `metrics=(...)` | Definiciones textuales en [P] §IV.D |
| Variacion de control | cambio medio de las consignas de actuador por segundo | [P] §IV.D | *"the average change in actuator commands per second, where the average is taken over time steps and actuators"* |
| Formula implementada | `sum(abs(diff(comandos))) / (3 * dt * (K - 1))` sobre el historial de comandos (no de posiciones) de los 3 actuadores, con K comandos registrados (uno por paso del episodio), es decir, dividido por las K - 1 diferencias. El comando registrado es el ya saturado: el de los elevones se reconstruye desde los elevones saturados, asi que puede no ser el pedido (`pyfly.py`, lineas 275-283 y 468-500). Suma rad/s (elevador y aleron) con 1/s (acelerador); [P] lo da en s⁻¹ (Tabla III, p. 531) | [C-env] `fixed_wing.py:1109-1114` `get_metric("control_variation")` | Se usa la del entorno, no una reimplementacion. (FORMULARIO.md ec. 9.6) |
| Que metricas calcula el entorno al terminar | las listadas en `cfg["metrics"]`: rise_time (0.1-0.9), settling_time, overshoot, total_error, avg_error, control_variation, success, success_time_frac, end_error | [C-env] `fixed_wing.py:419-421` y `fixed_wing_config.json` clave `metrics` | Depende de la configuracion, no del codigo: la config de evaluacion la conserva (clave `metrics`) |
| Solo sobre episodios exitosos | tiempo de subida, establecimiento, sobreoscilacion y variacion | [P] §IV.D | *"only measured when the episode is counted as a success"* |
| Tiempo de establecimiento implementado | el paso en que termina la primera racha de 100 pasos en banda, no el de entrada (suma 0.99 s), y por variable no comprueba que no vuelva a salir; para "all" coincide con la duracion del episodio, que termina al exito | [C-env] `fixed_wing.py`, lineas 1116-1128 (`settling_time = i`, linea 1125) | DIFERENCIA con [P] §IV.D, p. 529 (*"the time it takes the controller to settle within the success setpoint bounds, and never leave this bound again"*), declarada el 24 sep 2026 (FORMULARIO.md ec. 9.3 y D7). Se usa la del entorno, como [C-eval] |
| NaN en las metricas y episodio cortado en el exito | el tiempo de subida es NaN si el error nunca baja del 10 % del inicial, y la sobreoscilacion si el error no cruza la referencia; los NaN quedan fuera de las medias (`mean()` de pandas; [C-eval] usa `np.nanmean`). Como el episodio termina al exito, la sobreoscilacion y la variacion de control se miden solo hasta ese paso | [C-env] `fixed_wing.py`, lineas 1130-1157; `mroc/evaluar.py`, lineas 241-257; [C-eval] `evaluate_controller.py`, lineas 32-41 | Sin fuente en [P], declarado el 24 sep 2026 (FORMULARIO.md ecs. 9.4, 9.5 y 9.7; D8). En la replica del PID sin turbulencia, 73 de las 100 sobreoscilaciones de alabeo son NaN: la media se hace sobre las 27 restantes |
| Normalizacion congelada al evaluar el agente | `VecNormalize.load(stats, env)`, `training = False`, `norm_reward = False` | SB3, guia *Examples*, ejemplo PyBullet: *"Don't forget to save the VecNormalize statistics when saving the agent"*; [C-eval] `test_env.training = False` y copia de `obs_rms` | Sin esto el agente veria observaciones con otra escala que en entrenamiento |
| Accion determinista al evaluar | `predict(obs, deterministic=True)` | [P] §IV.A: *"During training, actions are randomly sampled from this distribution to increase exploration, while the mean is taken as the action when training is completed"* | |
| Viento medio en evaluacion del paper | 0 / 7 / 15 / 23 m/s con orientacion aleatoria, mas Dryden | [P] §IV.D | |
| Semilla de la evaluacion | `reset(seed = semilla_base + indice del caso)` en cada caso; semilla base 10.000 (`--semilla`), disjunta de las semillas de los simuladores de entrenamiento (de 0 a 9528 desde el 24 sep 2026, fila *Semillas* de la seccion 1; antes, como mucho 14); identica para todos los controladores y escenarios | propio (23 sep 2026); [C-eval] logra lo mismo guardando el ruido de Dryden en cada caso de sus conjuntos con turbulencia (`turbulence_noise`, 4 x 1500; commit `cd691e1` de `fixed-wing-gym`, 23-04-2020) | Diferencia de mecanismo, no de protocolo. [C-eval] da a todos los controladores la misma turbulencia en el mismo caso porque el ruido viene en el caso. Aqui los ocho escenarios comparten los casos de `wind_none`, que no traen ruido porque no tienen turbulencia, y el ruido se fija sembrando por caso: numeros aleatorios comunes, que completan el emparejamiento de la seccion 9. La version anterior de `mroc/evaluar.py` no sembraba en absoluto: `VERIFICACION.md` §13. |

### Relacion con la linea base PID ya medida (`mroc/pid_baseline.py`)

La linea base propia de `mroc/pid_baseline.py` (archivada en
`datos/archivo_2026-09-23/pid_baseline.csv`) usa umbral 5° sobre la norma
del error de actitud y ventana de 100 pasos: coincide en espiritu con [P]
pero no exactamente. [P] exige las tres variables por separado (φ, θ, Va)
y episodios de 1500 pasos con parada al converger; la linea base usa 1000
pasos sin parada, no evalua Va y toma las condiciones iniciales del
muestreador del entorno, no el conjunto fijo [C-test].

La comparable, con el protocolo exacto de [P] §IV.D y sobre [C-test], se hizo
con `mroc/evaluar.py` el 17 sep 2026 (`VERIFICACION.md` §7, archivada) y se
vuelve a medir con la evaluacion corregida (semilla por caso, viento medio
del escenario, referencia en cada paso; `VERIFICACION.md` §19). Las metricas
propias de `mroc/pid_baseline.py` (MSE de actitud, variacion total) pueden
reportarse ademas, marcadas como propias.

---

## 6. Controlador PID

| Decision | Valor | Fuente |
|---|---|---|
| Ganancias | Tabla II de [P]: k_pV 0.5, k_iV 0.1, k_pφ 1, k_iφ 0, k_dφ 0.5, k_pθ -4, k_iθ -0.75, k_dθ -0.1 | [P] §IV.D Tabla II |
| Implementacion | `pyfly/pid_controller.py` v0.1.2, valores identicos a Tabla II | [PyFly] |
| Integrador y saturaciones | la integral suma el error del paso actual antes de calcular la salida, I_k = I_{k-1} + dt e_k (`pid_controller.py`, lineas 47-49 y 55-57), y la salida se satura: acelerador en [0, 1], aleron en ±30° y elevador en -30°/+35° (lineas 16-19 y 61-64); sin anti-windup ni filtro derivativo | [P] §IV.D, p. 529: *"The integral terms in (31)-(33) are implemented numerically using forward Euler"*; δt en [0, 1], [P] §III.B, p. 526. Diferencia menor con [P], declarada el 24 sep 2026 (FORMULARIO.md ec. 8.2 y D6): el Euler explicito estricto sumaria e_{k-1}; sumar e_k es una diferencia hacia atras. Las saturaciones angulares no tienen fuente en [P]; son las de PyFly, con el limite de +35° de los elevones (seccion 3, fila *Modelo del avion y de los actuadores*). Se usa el PID de PyFly sin cambios |
| Sintonizado sin viento | si | [P] §IV.D: *"Wind was turned off in the simulator during tuning"* |
| Referencia | actualizada en cada paso con el objetivo vigente (el de Va es de clase `compensate`) | [C-env] `__main__` (`fixed_wing.py`, linea 1294); [C-eval] (`evaluate_controller.py`, lineas 146-149); `VERIFICACION.md` §19 |

---

## 7. Turbulencia

| Decision | Valor | Fuente |
|---|---|---|
| Modelo | Dryden, MIL-F-8785C | [P] §III.A; [MIL]; [MW]. Arranque en cero, declarado el 25 sep 2026 (`FORMULARIO.md` D30): PyFly reinicia los filtros sin estado inicial en cada episodio (`pyfly/dryden.py`, lineas 155-156; `mroc/dryden_mroc.py`, linea 103) y las rafagas valen 0 en t = 0. En los 100 casos de `mroc_severo`, la rms de u, v y w es 0.28 / 0.27 / 0.48 veces la sigma declarada en el primer segundo, 0.45 / 0.47 / 0.71 en los tres primeros y 0.74 / 0.83 / 0.95 en los 15 s. [P] usa el mismo PyFly: se conserva por fidelidad y las sigmas de la tabla son las de regimen estacionario. |
| Ejes de la turbulencia | las rafagas u_g, v_g y w_g se suman en ejes cuerpo (`pyfly.py`, linea 1389), como en Beard y McLain (2012, §4.4, p. 55) | [MIL], p. 60, orienta u_g con el viento medio relativo y w_g en vertical, y [MW] transforma despues a ejes cuerpo. Diferencia del codigo de [P] con [MIL], que se replica; con sigma_u / sigma_w = 1.38 a 100 m la eleccion importa. Declarada el 24 sep 2026 (FORMULARIO.md ec. 2.18 y D13) |
| Presets del paper | light / moderate / severe = W_20 de 15 / 30 / 45 kt | `pyfly/dryden.py` v0.1.2; coincide con [MW] |
| W_20 arbitrario | reescalado lineal de numeradores | `mroc/dryden_mroc.py`; justificacion en `VERIFICACION.md` §1.2-1.3 |
| Ruido de las rafagas angulares | $q_g$ con el mismo ruido que $w_g$ y $r_g$ con el de $v_g$ (correccion del codigo de PyFly, que los cruza en `pyfly/dryden.py`, lineas 191-193) | [MIL] 3.7.5, p. 60: *"q_g is correlated with w_g, and r_g is correlated with v_g"*; p. 58, espectros de $q_g$ y $r_g$ a partir de los de $w_g$ y $v_g$. `MROCDrydenGustModel.simulate`, 24 sep 2026, antes de la tanda 1 (`FORMULARIO.md` D12; `VERIFICACION.md` §32.2). La replica con `--dryden original` conserva el comportamiento de PyFly |
| Valores del MROC | 7.5 / 13.2 / 25.0 kt (antes del 23 sep 2026, con la ley 1/7 y eventos WS hasta 2026: 7.6 / 13.7 / 25.9) | `datos/percentiles.csv`; IEM; conversion 10 m -> 20 ft con el perfil de [MIL] 3.7.3.2, categoria C. Redondeo a 0.1 kt, propio, declarado el 24 sep 2026 (FORMULARIO.md ec. 2.19 y D15): `W_20_equivalente_media` da 7.451, 13.235 y 25.016 kt, que pasan a 7.5 (+0.66 %), 13.2 (-0.26 %) y 25.0 (-0.07 %), mientras el viento medio usa los nudos con 4 decimales |
| Viento medio en evaluacion | genericos: 7 (light), 15 (moderate) y 23 (severe, solo descriptivo, seccion 9, punto 14) m/s; sin_turbulencia: 0 | [P] §IV.D: *"a steady wind component, with randomized orientation and a magnitude of 7 m/s, 15 m/s, 23 m/s and 0 m/s respectively, and additive turbulence given by the Dryden turbulence model [45]"* |
| Viento medio del MROC | 4.22 / 7.50 / 14.17 m/s: tipico = media del viento sostenido de los reportes validos (8.2047 kt, n = 119.326; sin las calmas, 2953 reportes, el 2.3 % de los 129.665 de 2012-2025, ni los VRB, 7194, el 5.5 %: recuento del 24 sep 2026 con `mroc/analisis_mroc.py`, `etiquetar`); severo = media del sostenido en los reportes WS R07 (14.5738 kt, 298 de los 299 traen sostenido); extremo = media de la racha en los reportes WS R07 (27.5469 kt, n = 192), usada como viento medio. Ventana 2012-2025 | `datos/percentiles.csv` columna `media`; misma estadistica que fija W_20 en cada escenario. El severo era 7.49 hasta el 24 sep 2026, por convertir 14.57 kt ya redondeados (`VERIFICACION.md` §31). Declarado el 24 sep 2026 (FORMULARIO.md ecs. 2.3 y 2.19; D14 y D15): (a) la media del tipico excluye calmas y VRB (`mroc/analisis_mroc.py`, lineas 128-129 y 143-144); el severo, en cambio, incluye 3 reportes VRB (1, 2 y 3 kt) de sus 298: sin ellos la media seria 14.7017 kt, W_20 13.4 kt en lugar de 13.2 y el viento medio 7.56 m/s en lugar de 7.50, un 1 %; las dos reglas son razonables y se conservan (declarado el 25 sep 2026, `FORMULARIO.md` D31; `mroc/analisis_mroc.py`, linea 231); (b) en el extremo chocan dos definiciones: la racha es un pico de 3 s que solo se informa si supera la media en 10 kt (OMM, 2019, 15.5.5 y su nota, p. A-29), y W_20 es el viento medio a 20 ft (*"mean wind speed at 20 feet"*, [MIL], figura 9, p. 52). La media sale de los 192 de 299 eventos que traen racha. La eleccion de la racha ya estaba declarada; lo que no lo estaba es que no es un viento medio |
| Como se aplica | modulo fijo (`min == max`), horizontal y con direccion uniforme en [0, 360) grados en cada reset, sorteada con el generador sembrado de PyFly; en evaluacion, direccion fija por caso (semilla 10000 + i) | `mroc/env.py`, `_viento_medio_horizontal`. Propio (23 sep 2026): el `Wind.reset` de [PyFly] (lineas 678-684) deja `w_d = sqrt(M^2 - w_n^2 - w_e^2) >= 0`, una componente descendente del 62 % de media; los casos con viento de [C-test-cond] son casi horizontales (8 grados de media hacia abajo) pero solo apuntan al noreste (0-90 grados). `VERIFICACION.md` §18. Cumple *"randomized orientation"* de [P] §IV.D sin componente vertical, de la que los METAR no dan informacion. Velocidad inicial respecto al aire (25 sep 2026, antes de la tanda 1): la del estado, sorteada o del caso de [C-test], se toma respecto al aire y se le suma el viento, `v_suelo = v_aire + R_bv w` (`mroc/env.py`, `_velocidad_respecto_al_aire`). Asi estan hechos los conjuntos con viento de los autores: en sus 300 casos, la Va listada es exactamente \|v - R_bv w\| y el objetivo esta a 2.75-3.25 m/s de ella. Hasta ese dia, con 15 m/s, la Va inicial de [C-test] iba de 5.6 a 42.9 m/s (`VERIFICACION.md` §36). |
| Sin viento en entrenamiento del agente fiel al paper | `sin_turbulencia`: turbulence=false, magnitud 0 | [P] §IV.C |

Coincidencia: en [P] el viento medio en m/s es casi igual
al W_20 del preset expresado en m/s (7 vs 7.7; 15 vs 15.4; 23 vs 23.1). Los
escenarios del MROC mantienen esa misma estructura (4.22 vs 3.9; 7.50 vs 6.8;
14.17 vs 12.9), con la diferencia de que aqui el medio sale directamente del
METAR y W_20 pasa por el perfil de viento de [MIL] 3.7.3.2.

Menores del modelo de turbulencia, sin efecto practico (declarados el 24
sep 2026; FORMULARIO.md ecs. 2.2, 2.14, 2.15 y D17): (a) la rejilla de `lsim`
tiene paso L dt / (L - 1), 0.0100050 s con L = 2000, no 0.01 s
(`pyfly/dryden.py`, lineas 30 y 166); (b) `lsim` interpola linealmente el
ruido entre muestras, lo que atenua un 1.5 % la sigma de p (prevision
0.9845 por la interpolacion; simulado 0.983-0.985 con dos tandas de 20
semillas; FORMULARIO.md ec. 2.14, revisada el 24 sep 2026); (c) la direccion del
viento medio y el ruido de Dryden salen de dos generadores con la misma
semilla (`pyfly.py`, lineas 660-662); (d) PyFly pasa de metros a pies con
3.281 en vez de 1 / 0.3048 = 3.280840 (error relativo 4.9e-5). Altitud:
[P] no la menciona. El Dryden de su codigo de 2019 usaba el valor por
defecto de PyFly, h = 100 m; con PyFly 0.1.2 el defecto de orden de
argumentos la deja en 2.1 m (`VERIFICACION.md` §1.1), y la altitud inicial
del avion se sortea entre 20 y 100 m (`pyfly_config.json`, lineas 82-84).
Aqui h = 100 m fijos (seccion 10).

---

## 8. Resultados de referencia del paper (Tabla III)

Para contrastar que la reproduccion es coherente antes de anadir nada propio.

| Condicion | Controlador | Exito φ | θ | Va | Todos | Variacion de control (s⁻¹) |
|---|---|---|---|---|---|---|
| Sin turbulencia | RL | 100 | 100 | 100 | 100 | 0.517 |
| | PID | 100 | 100 | 98 | 98 | 0.199 |
| Ligera | RL | 100 | 100 | 100 | 100 | 0.748 |
| | PID | 100 | 100 | 99 | 99 | 0.457 |
| Moderada | RL | 100 | 100 | 98 | 98 | 0.913 |
| | PID | 100 | 93 | 90 | 87 | 0.781 |
| Severa | RL | 100 | 100 | 92 | 92 | 1.083 |
| | PID | 99 | 96 | 87 | 86 | 1.117 |

Fuente: [P] Tabla III. Lectura de [P] §V.B: *"neither controller clearly
outperforming the other"*; el RL *"is able to achieve convergence in the
attitude states in all situations, unlike the PID controller"*; el PID tiene
*"considerably lower control variation for the simple settings... but its
control variation grows fast with increasing disturbance"*.

Esto ultimo es lo que mostraba la linea base propia
(`datos/archivo_2026-09-23/pid_baseline.csv`, escenarios anteriores al 23
sep): la variacion total del aleron del PID crece de 197 a 702 grados con
W_20.


---

## 9. Analisis estadistico

Todos los controladores (el PID y los 6 tipos de PPO, 10
semillas cada uno) se evaluan sobre los mismos 100 casos de [C-test] con
la misma semilla por caso. El analisis principal toma la semilla como unidad
(plan 6: t de una muestra frente al PID y t pareada por semilla entre tipos,
entre reglas y dentro/fuera de dominio; no se usa Welch); el secundario, por
semilla, empareja caso a caso (plan 7).

[P] no hace contraste estadistico: la Tabla III es descriptiva. Anadirlo es
aporte propio del TFM.

| Elemento | Candidato | Referencia | Verificacion |
|---|---|---|---|
| Exito (binario, emparejado) | Test de McNemar sobre los pares discordantes; desde el 24 sep 2026, version mid-p en el analisis secundario (ver el plan de abajo) | McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages*. Psychometrika, 12(2), 153-157. doi:10.1007/BF02295996. McNemar da la version asintotica (equivalente a chi cuadrado, p. 157); la exacta condicional se cita con Fagerland, Lydersen y Laake (2013), BMC Med. Res. Methodol. 13, 91, doi:10.1186/1471-2288-13-91 | Registro Crossref confirmado; PDF leido el 23 sep 2026. Implementacion propia de la mid-p (ecuaciones 3-6 de Fagerland et al.) en `mroc/analisis_resultados.py` (`mcnemar_midp`, con `scipy.stats.binom`; Virtanen et al., 2020), comprobada con su tabla 6 en `tests/verificar.py`. Hasta el 24 sep 2026, `statsmodels.stats.contingency_tables.mcnemar(exact=True)` en el analisis; la replica (`mroc/analisis_replica.py`, `mcnemar_exito`, linea 134) lo sigue usando, sin correccion multiple, aunque Fagerland et al. (2013, p. 8) desaconsejan el exacto condicional (declarado el 24 sep 2026, FORMULARIO.md ec. 10.9 y D23) |
| Variacion de control (emparejada; la unica metrica continua que se contrasta, plan 7 y 9) | Test de rangos con signo de Wilcoxon sobre los casos en que ambos controladores tienen exito ([P] IV.D: esas metricas solo se miden en episodios exitosos) | Wilcoxon, F. (1945). *Individual comparisons by ranking methods*. Biometrics Bulletin, 1(6), 80-83 | Citado por la documentacion de `scipy.stats.wilcoxon`, junto con Pratt, J. W. (1959), *Remarks on zeros and ties in the Wilcoxon signed rank procedures*, JASA 54(287), 655-667, doi:10.1080/01621459.1959.10501526, para el tratamiento de ceros (`zero_method`). Implementacion: `scipy.stats.wilcoxon`, SciPy 1.18.1 (Virtanen et al., 2020) |
| Tamano del efecto | Delta de Cliff (estadistico de dominancia ordinal), no depende de normalidad ni de escala | Cliff, N. (1993). *Dominance statistics: Ordinal analyses to answer ordinal questions*. Psychological Bulletin, 114(3), 494-509. doi:10.1037/0033-2909.114.3.494 | Registro Crossref confirmado. No esta en scipy: implementacion propia de 10 lineas a partir de la definicion |
| Comparaciones multiples | Procedimiento de Holm (step-down), controla la tasa de error por familia sin la sobre-conservacion de Bonferroni | Holm, S. (1979). *A simple sequentially rejective multiple test procedure*. Scandinavian Journal of Statistics, 6(2), 65-70. JSTOR 4615733 | Sin DOI; PDF de JSTOR leido el 23 sep 2026 (esquema 1 y teorema 1, p. 67). Antes solo se habia verificado indirectamente en la bibliografia de Bretz, F., Maurer, W., Brannath, W. y Posch, M. (2009), Stat. Med. 28(4), 586-604, doi:10.1002/sim.3495. Implementacion: `statsmodels.stats.multitest.multipletests(method="holm")` (Seabold y Perktold, 2010) |
| Alternativa mas conservadora | Bonferroni | Idem `multipletests(method="bonferroni")` | |
| Nivel de significacion | alfa = 0.05 dentro de cada (analisis, familia, criterio), controlado con Holm (plan 8) | convencion, declarada como tal; Holm (1979) lo usa en su ejemplo (p. 67), pero no lo prescribe | `mroc/analisis_resultados.py`, `ALFA = 0.05` (anadido el 24 sep 2026) |

### Plan de analisis registrado antes del reentrenamiento (24 de septiembre de 2026)

Decision. Se registra aqui el 24 sep 2026, antes de entrenar
la primera tanda: el plan se fijo antes de ver cualquier resultado. Sustituye a la decision del 17 de
septiembre (abajo), que queda como historial. Lo implementa
`mroc/analisis_resultados.py`.

1. Semillas. 10 por tipo de agente (0 a 9): 3 dominios x 2 reglas de
   curriculo = 60 agentes, entrenados por tandas
   (`scripts/lote_reentrenamiento.sh`). El numero se fija aqui y no se
   amplia a la vista de los resultados. Colas et al. (2018) muestran que
   depende del efecto y de la varianza; en su ejemplo hacen falta 10 semillas
   para una potencia del 80 %, y recomiendan usar mas de las que indique el
   calculo. Agarwal et al. (2021): lo habitual son de 3 a 10 ejecuciones, y
   afirmar mejoras con 3 o menos *"may naturally raise eyebrows"*. La
   varianza entre semillas es ademas objeto del OE5.
2. Supuesto. Los 100 casos de [C-test] son un banco de pruebas fijo, como
   en [P]; la variabilidad que se estudia es la del entrenamiento.
3. Criterios. Principal: exito (las tres variables en banda). [P]
   §IV.D: *"When comparing controllers, the success criterion is the most
   important"*. Secundario: variacion de control (*"Secondly, low
   control variation is important to avoid unnecessary wear and tear on the
   actuators"*).
4. "Iguala" = no inferioridad con margen delta = 5 puntos de exito:
   se concluye si el limite inferior del intervalo de confianza al 90 %
   (1 - 2 alfa) de la diferencia PPO - PID queda por encima de -5. Walker y
   Nowacki (2011): *"Noninferiority is established, at the alpha
   significance level, if the lower limit of a (1-2alpha) x 100% confidence
   interval for the difference (new - current) is above -delta"* (p. 193).
   Piden que el margen se base en evidencia previa (p. 194) y se fije
   *"before the data is recorded"* (p. 194): aqui, las dos evaluaciones del mismo PID publicadas por los
   autores ([P] Tabla III, 2019, y [C-res], 2020) difieren en exito +2, +1,
   +6 y -3 puntos (none, light, moderate, severe), asi que diferencias
   menores de 5 puntos estan dentro de la variacion del propio banco de
   pruebas. Propio, con esa justificacion. "Supera" = limite inferior
   por encima de 0 (prueba de superioridad unilateral).
   Regla de decision (precisada el 24 sep 2026, antes de entrenar): se
   concluye "iguala" o "supera" si la prueba t unilateral correspondiente
   rechaza tras la correccion de Holm del punto 8. El intervalo al 90 % se
   informa sin corregir, marcado como tal (`conclusiones_f1.csv`). Hasta ese
   dia el punto 4 decidia con el intervalo y el 8 con la p corregida, y las
   dos lecturas podian no coincidir (`VERIFICACION.md` §31).
5. Suavidad. Comparacion bilateral con intervalo al 95 %, sin margen: no
   hay base para fijarlo (las dos evaluaciones del PID de los autores
   difieren entre un 4 % y un 46 % en variacion de control).
6. Unidad del analisis principal: la semilla. Cada semilla se resume en
   los 100 casos y el contraste se hace sobre las 10 semillas con la prueba
   t. Colas et al. (2018): *"Use the Welch's t-test over the bootstrap
   confidence interval test"*; el bootstrap *"should not be used with less
   than N = 20 samples"*. Welch es para grupos independientes; aqui los
   agentes de una misma semilla comparten los pesos iniciales y las semillas
   de los simuladores (diseno emparejado, seccion 1, fila *Semillas*), asi
   que F2 y F4 usan la t pareada por semilla (cambio del 24 sep 2026, antes
   de entrenar; `VERIFICACION.md` §31).
   - F1, cada tipo de PPO frente al PID, con la media de cada semilla
     en los 7 escenarios: un contraste por tipo, 6 por prueba (cambio del
     24 sep 2026, antes de entrenar: por escenario eran 42, y con Holm sobre
     84 un PPO que igualara de verdad al PID saldria "iguala" menos del 2 %
     de las veces; punto 13. Correccion del 24 sep 2026, FORMULARIO.md D25:
     ese 2 % es la potencia al umbral del primer paso de Holm, alfa/84, con
     una desviacion de 10; es una cota inferior, no superior). Exito:
     diferencia de cada semilla con el PID, en puntos; prueba t de una muestra unilateral frente a -5 (no
     inferioridad) y frente a 0 (superioridad). Suavidad: por semilla, la
     media en los escenarios de su diferencia emparejada con el PID en los
     casos con exito de ambos (un escenario sin casos con exito de ambos no
     entra en la media); prueba t de una muestra bilateral frente a 0. El
     detalle por escenario es descriptivo: diferencia media e intervalo al
     90 % sin corregir, sin contraste (`f1_por_escenario.csv`).
   - F2, PPO-MROC frente a PPO-light y frente a PPO-sin-turbulencia, por
     regla de curriculo y escenario: prueba t pareada bilateral por semilla
     sobre el exito y sobre la variacion de control media en los casos con
     exito.
   - F3, cada tipo en su dominio de entrenamiento frente a cada escenario
     fuera de el: prueba t pareada bilateral por semilla (la misma politica
     en dos escenarios).
   - F4 (OE5; anadida el 24 sep 2026, antes de entrenar ningun agente
     del plan), regla progresiva frente a la del paper, por dominio: prueba
     t pareada bilateral por semilla (hasta el 24 sep 2026, Welch) sobre el
     exito medio de cada semilla en todos los escenarios, y sobre su
     variacion de control media. Un contraste por
     dominio, 3 por criterio, y no uno por escenario. Con Welch, 21 contrastes
     y Holm, una diferencia real de 20 puntos se detectaria entre el 6 % y el
     31 % de las veces; con 3, entre el 22 % y el 62 % (simulacion con 10
     semillas por grupo y una desviacion entre semillas de 15 a 25 puntos,
     `VERIFICACION.md` §29). Con la t pareada y 3 contrastes, como minimo
     (umbral del primer paso de Holm) entre el 40 % y el 100 %, segun la
     desviacion de las diferencias entre semillas (de 25 a 10 puntos;
     `mroc/potencia.py`, punto 13). El detalle por escenario queda en
     `resumen_semillas.csv`. La varianza entre semillas de cada regla es
     solo descriptiva (`variabilidad_reglas.csv`: desviacion por regla y
     razon entre las dos). Con 10 semillas por grupo, Brown-Forsythe
     detectaria el doble de desviacion solo el 31 % de las veces, y un "no
     significativo" se leeria como "no hay diferencia", cosa que no se puede
     afirmar.
   - Si las 10 diferencias son identicas (desviacion 0), la prueba t no esta
     definida: se toma p = 0 si todas superan el umbral y p = 1 si no.
     Cuentan como identicas las que solo difieren por el redondeo en coma
     flotante (la media de 7 porcentajes enteros no es exacta). Convencion
     propia, declarada. Desde el 24 sep 2026 (antes de entrenar), la misma
     tolerancia, 1e-9 relativa al mayor valor absoluto (propia, sin fuente),
     se aplica tambien al comparar la media con el umbral: con todas las
     semillas exactamente 5 puntos por debajo del PID, la media puede salir
     -4.999999999999993 y antes contaba como "por encima de -5", con p = 0
     (73 de 2000 configuraciones simuladas en la comprobacion; FORMULARIO.md ec.
     10.8 y D22; `mroc/analisis_resultados.py`, `t_una_muestra`).
7. Analisis secundario, por semilla y con los casos como unidad (el de
   la version anterior): McNemar mid-p para el exito (Fagerland et al.,
   2013, ecuaciones 3-6, p. 3; lo recomiendan *"for use in any situation"* y
   desaconsejan el exacto condicional); Wilcoxon (`zero_method="pratt"`) y
   delta de Cliff solo para la variacion de control; intervalos al 95 % por
   bootstrap de percentiles sobre los 100 casos, con 10.000 remuestreos y
   semilla fija 20260924. Con n = 100 casos se supera el minimo de 20 de
   Colas et al. En la variacion de control se remuestrean los 100 casos y en
   cada remuestreo se promedia la diferencia en sus casos con exito de ambos
   (hasta el 24 sep 2026 se remuestreaban solo esos casos, a veces menos de
   20). El intervalo es de la diferencia media; la prueba de Wilcoxon
   contrasta un desplazamiento en rangos: miden cosas distintas y se declara.
   En F2, cada agente MROC se empareja con el de la misma semilla, por el
   diseno emparejado. Detalles de la implementacion, declarados el 24 sep
   2026 sin cambiar el codigo (FORMULARIO.md ecs. 10.9-10.10, D23 y D24):
   - sin pares discordantes (n12 = n21 = 0), `mcnemar_midp` devuelve p = 1;
     la ec. (6) de Fagerland et al. aplicada literalmente daria 0.5.
     Propio, sin fuente.
   - `scipy.stats.wilcoxon` con `method="auto"` (scipy 1.18.1,
     `stats/_wilcoxon.py`, lineas 128 y 230-248) usa la aproximacion normal
     sin correccion de continuidad si hay mas de 50 pares, o si hay empates
     o ceros y 14 o mas; la permutacion exacta si hay empates o ceros y 13 o
     menos, y la distribucion exacta si no los hay. Con hasta 100 casos, lo
     habitual es la normal, con las correcciones de la varianza por ceros y
     por empates (lineas 171-174 y 183-184); el docstring de scipy las
     atribuye a Cureton (1967) y Conover (1971), que no estan en la
     bibliografia de la memoria.
8. Holm (alfa = 0.05) dentro de cada (analisis, familia, criterio): el
   principal y el secundario por separado, y el exito y la suavidad por
   separado. En F1, las pruebas de no inferioridad y de superioridad del
   exito van en la misma familia: Walker y Nowacki no tratan el paso de una a
   otra, y asi la correccion cubre las dos afirmaciones. Tamano de las
   familias del principal: F1 exito 12 (6 tipos x 2 pruebas), F1 suavidad 6,
   F2 28 y 28, F3 36 y 36, F4 3 y 3. Los p no definidos (NaN: Wilcoxon con
   menos de 6 pares o sin diferencias; t con menos de 2 semillas validas) no
   entran en la familia, que se reduce en esa medida
   (`mroc/analisis_resultados.py`, `corregir_holm`, lineas 629-635).
   Propio, no estaba en este punto hasta el 24 sep 2026 (FORMULARIO.md
   ec. 10.13 y D24).
9. Solo descriptivos: exito en roll, pitch y Va, tiempos de subida y de
   establecimiento, y sobreoscilacion. Media, minimo y maximo sobre las
   semillas, con el formato de la Tabla III de [P]; no se contrastan.
   Tambien (anadido el 24 sep 2026, antes de entrenar) el exito de cada tipo
   de agente y del PID en los 46 casos de [C-test] con una Va fuera del rango
   de entrenamiento y en los 54 restantes (`exito_por_rango.csv`;
   `VERIFICACION.md` §24).
10. Intervalos de confianza en todas las comparaciones: 90 % para la no
    inferioridad y la superioridad de F1 (la misma prueba unilateral: su
    limite inferior frente a -5 y frente a 0) y 95 % para el resto (Agarwal
    et al., 2021; Colas et al., 2018).
11. Agentes que fallan (anadido el 24 sep 2026, antes de entrenar ningun
    agente del plan). Todas las semillas cuentan: ninguna se sustituye ni se
    descarta por su resultado.
    - Corte externo (apagon, reinicio, parada del lote): el agente se
      entrena de nuevo desde cero. Como el entrenamiento es determinista, sale
      el mismo agente bit a bit (`VERIFICACION.md` §23 y §27).
    - El programa termina con error: se reintenta una vez desde cero. Si
      vuelve a fallar, el fallo queda declarado (`modelos/<nombre>/FALLO`) y
      el agente cuenta con 0 % de exito en todos los casos y escenarios, y
      sin variacion de control, porque solo se mide con exito ([P] §IV.D).
      Es lo conservador para el PPO: excluirlo dejaria en el analisis solo a
      los agentes que sobrevivieron.
    - El agente termina pero aprende mal: no es un fallo; su resultado
      cuenta tal cual.
    - `mroc/analisis_resultados.py` no arranca si falta un agente sin fallo
      declarado: hacerlo con menos semillas cambiaria el plan sin decirlo.
      Los fallos se listan en `datos/fallos.csv`. Propio.
12. Que se evalua y que no puede cambiar (anadido el 24 sep 2026, antes
    de entrenar).
    - Se evalua el modelo final de cada agente (`modelo.zip`, al terminar
      los 5M pasos), no el mejor checkpoint: elegirlo mirando [C-test] seria
      seleccionar con el conjunto de prueba. Los checkpoints solo sirven para
      describir la curva de aprendizaje.
    - Los archivos que determinan como se entrena y se evalua cada agente
      estan en `config/congelados.txt`: entrenamiento, escenarios,
      configuracion del entorno, evaluacion, conjunto de prueba, parche,
      lock y los scripts de la tanda. Una tanda no arranca si alguno tiene
      cambios sin commit o si cambio desde la primera tanda, y
      `protocolo.json` marca si alguno tenia cambios al entrenar. El resto del
      repositorio se puede editar mientras se entrena.
13. Potencia (anadido el 24 sep 2026, antes de entrenar;
    `mroc/potencia.py`, `VERIFICACION.md` §31). Con 10 semillas, la potencia
    de cada prueba t se calcula con la t no central: con media real mu,
    desviacion sigma y umbral delta0, lambda = sqrt(n) (mu - delta0) / sigma y
    potencia = 1 - F_t'(n-1, lambda)(t_{1-alfa*, n-1}), con alfa* = alfa/m en
    el primer paso de Holm. Es la formula de statsmodels 0.15.0
    (`stats/power.py`, `ttest_power`, lineas 117-134); la referencia clasica
    del analisis de potencia de la t es Cohen (1988; reed. Routledge 2013,
    doi:10.4324/9780203771587, Crossref consultado el 24 sep 2026). Con una
    desviacion entre semillas de 10 a 25 puntos (valores propios; como
    referencia, la mediana de la desviacion del exito entre las 3 semillas
    de cada tipo y escenario de la matriz archivada es 15.65, sobre 42
    valores de 3.1 a 29.3, recalculada el 24 sep 2026 con
    `datos/archivo_2026-09-23/eval_ppo_sb3*_casos.csv`; hasta ese dia aqui
    decia 15.7 y se atribuia a `VERIFICACION.md` §31, que no la da,
    FORMULARIO.md D26):
    - con diez semillas, si el PPO iguala de verdad al PID, la probabilidad
      de concluir "iguala" con Holm esta entre un minimo del 1.7-9 % (umbral
      del primer paso, alfa/12) y un maximo del 14.5-42.7 % (sin
      correccion), segun la dispersion entre semillas (sigma de 25 a 10
      puntos). Hasta el 24 sep 2026 aqui se daba el 1.7-9 % como si fuera
      la probabilidad exacta (FORMULARIO.md ec. 10.15 y D25);
    - si lo supera en 20 puntos, concluye "supera" como minimo entre el 28 %
      y el 99 % de las veces (tambien al umbral del primer paso de Holm);
    - si queda claramente por debajo, el intervalo lo muestra.
    Limitacion declarada: el diseno detecta con alta probabilidad
    ventajas grandes y muestra cuando el PPO queda por debajo, pero no
    permite confirmar una igualdad dentro de 5 puntos. Los resultados se
    interpretan con sus intervalos de confianza.
14. Un escenario solo descriptivo: la condicion severa de [P] (anadido
    el 25 sep 2026, antes de entrenar ningun agente del plan).
    `generico_severe`: W_20 = 45 kt (el preset `severe` de PyFly,
    seccion 7, que coincide con la MIL-F-8785C), viento medio de 23 m/s
    ([P] §IV.D: *"a magnitude of 7 m/s, 15 m/s, 23 m/s and 0 m/s respectively"*) y
    rho = 1.225, como los otros genericos. Se evalua con los mismos 100
    casos y las mismas semillas por caso que los demas escenarios y sale en
    las tablas por escenario (`f1_por_escenario.csv`,
    `tabla_descriptiva.csv`, `resumen_semillas.csv`, `exito_por_rango.csv`),
    pero no entra en F1-F4, ni en el analisis secundario, ni en las medias
    de `variabilidad_reglas.csv`. Los contrastes, el tamano de las familias
    (punto 8) y la potencia (punto 13) siguen siendo los de los 7 escenarios
    de arriba.
    - Por que se anade. Hasta este dia se evaluaban tres de las cuatro
      condiciones de [P] (none, light y moderate). La seleccion venia del
      planteamiento inicial del 14 sep 2026 y no tenia motivo registrado; se
      vio al contrastar la memoria con el
      codigo. La severa es la unica condicion de la Tabla III de [P] (seccion
      8) en la que el RL supera al PID a la vez en exito (92 frente a 86) y
      en variacion de control (1.083 frente a 1.117 s⁻¹); en exito lo supera
      en las cuatro, pero en las otras tres el PID es mas suave. Dejarla
      fuera podia leerse como una seleccion favorable al PID. (Precisado el
      mismo dia, antes de entrenar: el registro del 25 sep 2026 21:03 no decia "a la
      vez" y se podia leer como si solo en la severa ganara en exito.) Con ella se evaluan las
      cuatro condiciones de [P].
    - Por que solo descriptivo. (a) Dentro de las familias no daria
      ninguna conclusion sobre la severa: F1 y F4 contrastan la media de cada
      semilla en los escenarios, no cada escenario (punto 6: por escenario la
      potencia se hundia), asi que solo cambiaria esa media. (b) Los
      genericos de F1 quedan dentro o cerca del rango de los escenarios del
      MROC (W_20 de 7.5 a 25 kt; ligera, 15; moderada, 30); la severa, con 45
      kt, queda muy por encima, y en la media daria mas peso a una condicion
      que el objetivo no estudia. (c) El plan registrado no cambia. Por
      coherencia queda fuera de todas las familias (F1 a F4 y el
      secundario), no solo de las que usan la media.
    - Lo que no da. Ninguna conclusion "iguala" o "supera" en la severa:
      se informa la diferencia con el PID y su intervalo al 90 % sin
      corregir, como el resto del detalle por escenario, y la dispersion de
      cada regla en `resumen_semillas.csv`.
    - Limitaciones. No es una reproduccion de la Tabla III. La
      reproduccion con los conjuntos de los autores, severa incluida, es la
      replica (`VERIFICACION.md` §16). Aqui la severa usa el protocolo de
      este trabajo: los 100 casos de `wind_none` con semilla por caso,
      Dryden corregido a 18 m/s, viento horizontal y la MLP.
    - Implementacion (mismo dia, despues de registrar este punto el
      25 sep 2026 a las 21:03): el escenario, en `mroc/dryden_mroc.py` (al final,
      aparte del diccionario `ESCENARIOS`) y `scenarios/generico_severe.json`;
      la evaluacion, en `scripts/evaluar_tanda.sh`; la exclusion, en
      `ESCENARIOS_DESCRIPTIVOS` y `solo_familias` de
      `mroc/analisis_resultados.py`. Sin mover ninguna linea citada por
      numero. `tests/verificar.py`, bloque 10; `VERIFICACION.md` §38.
15. Evaluacion descriptiva con los casos de los autores (registrada el 25
    sep 2026, antes de entrenar ningun agente del plan).
    Ademas de la evaluacion principal, el PID y los 60 agentes se evaluan
    sobre los 100 casos de `light`, `moderate` y `severe` de [C-test-cond]
    tal como los publicaron los autores: estado inicial, objetivo, viento
    medio del caso y ruido de Dryden guardado en el caso.
    - Configuracion, fijada aqui: la combinacion AAAA de
      `VERIFICACION.md` §39, que es la de `mroc/replica_paper.py` con
      `--dryden corregido --bucle correcto`. Dryden corregido con el W_20 del
      preset (15 / 30 / 45 kt) y la velocidad nominal de PyFly (25 m/s),
      rho = 1.225, la referencia del PID en cada paso y la primera accion del
      PPO sobre la observacion normalizada. Cada agente, con su
      configuracion (`config_de_modelo`) y su `vecnormalize.pkl`, accion
      determinista y el modelo final (punto 12); los agentes con fallo
      declarado cuentan con 0 % (punto 11). No se evalua `none`: sus casos son
      los de [C-test] y, sin viento ni turbulencia, el resultado es el de
      `sin_turbulencia` en la evaluacion principal.
    - Analisis, solo descriptivo: por tipo de agente y condicion, exito
      total y por variable y variacion de control, con media, minimo y
      maximo sobre las 10 semillas, frente al PID y con [C-res] y la Tabla
      III de [P] al lado; y el exito separado entre los casos que arrancan
      con alfa y beta dentro de ±26 grados (la Tabla I de [P]) y fuera. Alfa
      y beta, los de la velocidad del caso respecto al aire, que son los que
      usa el simulador (`VERIFICACION.md` §39), no los escritos en el estado. Sin contrastes,
      sin Holm y sin conclusiones "iguala" o "supera"; no entra en F1-F4.
    - Por que. En la evaluacion principal el PID acierta el 99-100 % en
      los 8 escenarios (`VERIFICACION.md` §37-38), asi que un PPO no puede
      superarlo en exito. Con los casos de los autores el PID falla, y solo
      en arranques con alfa o beta fuera de ±26 grados (8 de 8 fallos en
      moderada y 12 de 12 en severa, `VERIFICACION.md` §39). Son las unicas condiciones en que
      se puede contrastar la conclusion central de [P], que el RL converge
      donde el PID no; y completan la reproduccion del protocolo de [P]
      (OE2) con los agentes definitivos, no solo con el PID.
    - Por que no sustituye a la evaluacion principal. Los casos cambian
      de una condicion a otra y los escenarios del MROC no tienen
      equivalentes: usarlos en la principal mezclaria la dificultad de los
      arranques con el tiempo meteorologico, que es lo que el diseno aisla. Y
      sus arranques fuera de ±26 grados estan fuera de la Tabla I y del
      entrenamiento: se declara.
    - Implementacion (26 sep 2026 02:48, antes de la tanda
      1): `mroc/evaluar_casos_autores.py`,
      `scripts/evaluar_casos_autores.sh` (se ejecuta al terminar cada tanda)
      y `mroc/analisis_casos_autores.py`, con salida en
      `datos/casos_autores/`; congelados en `config/congelados.txt` con
      `mroc/replica_paper.py` y `mroc/diagnostico_pid.py`, de los que
      dependen. `tests/verificar.py`, bloque 11; `VERIFICACION.md` §40.

### Decision del 17 de septiembre de 2026 (sustituida el 24 por el plan de arriba)

Contrastes emparejados: McNemar exacto para el exito, Wilcoxon de rangos
con signo para las metricas continuas (solo casos con exito en ambos
controladores, [P] §IV.D) y delta de Cliff como tamano del efecto, con
Holm dentro de cada familia preplanificada (las preguntas de abajo).
Implementado en `mroc/analisis_resultados.py` hasta el 24 sep 2026
(resultados en `datos/archivo_2026-09-23/analisis_contrastes.csv`).

La delta de Cliff se reporta como valor numerico sin etiquetas
(pequeno/mediano/grande): los umbrales habituales provienen de Romano et al.
(2006), un trabajo de congreso sin DOI que no se ha podido verificar en linea,
y no se incluye nada sin fuente comprobada.

### Familia de contrastes

Las tres preguntas del planteamiento inicial ("tres resultados no
publicados"), mas la de OE5 (F4), definen contrastes preplanificados, que
reducen la familia frente a "todos contra todos":

1. Cada PPO frente al PID, por escenario (¿mantiene el RL su ventaja de
   robustez con perturbacion real del sitio?).
2. PPO-MROC frente a PPO-light y PPO-sin-turbulencia, por regla de curriculo
   y escenario (¿aporta algo el entrenamiento especifico del sitio?).
3. Cada PPO en su dominio de entrenamiento frente a fuera de el (¿se degrada
   el agente especializado? - la diagonal contra el resto de la fila).
4. (F4, anadida el 24 sep 2026 para OE5.) La regla progresiva frente a la del
   paper, por dominio (¿que regla del curriculo da mas exito y mas suavidad?).


---

## 10. Constantes fisicas, unidades y decisiones de datos

Comprobacion del 17 de septiembre de 2026 de todos los literales numericos del
paquete `mroc/`. Estado: verificado = registro consultado en linea ese
dia (Crossref, NIST, MathWorks); bibliografico = cita estandar no
accesible en linea (marcada tambien en el codigo); propio = decision
sin fuente externa, con su justificacion.

| Constante | Valor | Fuente | Estado |
|---|---|---|---|
| Coeficientes de Magnus | 6.1094, 17.625, 243.04 | Alduchov, O. A., Eskridge, R. E. (1996). *Improved Magnus form approximation of saturation vapor pressure*. J. Appl. Meteor. 35(4), 601-609. doi:10.1175/1520-0450(1996)035<0601:IMFAOS>2.0.CO;2 | verificado (Crossref) |
| Densidad del aire humedo (suma de parciales), R, M_a, M_v | 8.314472; 28.96546; 18.01528 | Picard, A., Davis, R. S., Glaser, M., Fujii, K. (2008). *Revised formula for the density of moist air (CIPM-2007)*. Metrologia 45(2), 149-155. doi:10.1088/0026-1394/45/2/004. R y M_a en el texto de la p. 150, M_v en la p. 151. Simplificaciones propias frente a la formula completa: Z = 1 (la ec. A1.4, p. 153, da 0.99965), factor de mejora f = 1 (no declarado hasta el 24 sep 2026) y presion de vapor por Magnus en vez de las ecs. A1.1-A1.3; efecto conjunto medido en la comprobacion, -0.031 % sobre la media a 100 m (FORMULARIO.md ec. 3.5 y D18) | verificado (Crossref) |
| Atmosfera estandar: T0 288.15 K, gradiente 6.5 K/km, g0, R*, M0, rho0 1.225 | -- | NOAA, NASA y USAF (1976), *U.S. Standard Atmosphere, 1976* (NASA-TM-X-74335): tabla 2, p. 2 (T0, P0, g0, R*); tabla 4, p. 3 (gradiente); seccion 1.2.4, p. 9 (M0); tabla I, p. 52 (rho0 = 1.2250). Segun su resumen, identica a la OACI (1964) hasta 32 km y a la ISO (1973) hasta 50 km | verificado (PDF de NTRS, 23 sep 2026) |
| Exponente barometrico 5.25588 | g0 M0 / (R* L) | derivado de las constantes de la atmosfera estandar anteriores | derivacion |
| 1 inHg = 3386.389 Pa; 1 ft = 0.3048 m (exacto); 1 kt = 0.5144444 m/s; 1 NM = 1852 m (exacto) | -- | NIST Special Publication 811, Apendice B.8 | verificado (nist.gov) |
| W_20 de los presets 15 / 30 / 45 kt; sigma_w = 0.1 W_20; L_w = h, L_u = L_v = h/(0.177+0.000823h)^1.2; modelo de baja altitud < 1000 ft | -- | MIL-F-8785C: figura 9, p. 52 (W_20); 3.7.3.4, p. 53 (sigma_w); figuras 10 y 11, pp. 55-56 (escalas e intensidades). Tambien en MathWorks, *Dryden Wind Turbulence Model (Continuous)*, referencia [46] de [P] | verificado (PDF de la especificacion, 23 sep 2026; antes solo via mathworks.com) |
| Perfil de viento 10 m -> 20 ft: u(h) = u20 ln(h/z0)/ln(20/z0), z0 = 0.15 ft (categoria C); factor 0.908 | -- | MIL-F-8785C 3.7.3.2, p. 51. Propio en la eleccion: [P] fija W_20 sin convertir alturas; se toma el perfil de la misma norma que define Dryden. Descartada desde el 23 sep 2026: ley 1/7 de Peterson, E. W., Hennessey, J. P. (1978), J. Appl. Meteor. 17(3), 390-394 (factor 0.932, +2.6 % de W_20) | verificado (PDF de ambas, 23 sep 2026) |
| Altura del anemometro 10 m | -- | OMM (2024), *Guia de instrumentos y metodos de observacion* (OMM-N.° 8), Vol. I, seccion 5.9.2, p. 234 | verificado (PDF, 23 sep 2026) |
| Elevacion del MROC 929 m | -- | AIP de Centroamerica (COCESNA), AD 2.2 MROC, "Elevacion: 929 M (3048 FT)", enmienda NON-AIRAC 58/26 efectiva 03 sep 2026 | verificado (cocesna.org) |
| Altura nominal de vuelo 100 m | -- | valor por defecto `h=100` de `pyfly.dryden.DrydenGustModel` v0.1.2 | codigo |
| Velocidad nominal para los filtros de Dryden 18 m/s | -- | velocidad nominal del X8 segun [P] §IV.D (*"the Skywalker X8's nominal airspeed of 18 m/s"*); los filtros de Dryden se implementan con una velocidad nominal constante (Beard y McLain, 2012, sec. 4.4). Propio en la eleccion (24 sep 2026): `pyfly.dryden.DrydenGustModel` trae `V_a=25` por defecto sin fuente y el codigo de [P] nunca la pasa (llamada de `pyfly.py` linea 648, `VERIFICACION.md` §1.1 y §20). La replica conserva 25 para reproducir `datos/replica/` | referencia + propio |
| Plausibilidad del QNH: 870 a 1083.8 hPa | -- | extremos mundiales de la presion al nivel del mar evaluados por la OMM: *Records of Weather and Climate Extremes*, tabla al 31 jul 2025, p. 1 (minimo 870 hPa, tifon Tip, 12 oct 1979; maximo por debajo de 750 m, 1083.8 hPa, 31 dic 1968). En 2012-2025 descarta 53 de 129.344 reportes (QNH de 2.0 a 1693 hPa) y la densidad a 100 m pasa de 1.0501 a 1.0502 kg/m3 (24 sep 2026, antes de la tanda 1; `FORMULARIO.md` D19) | verificado (PDF de wmo.int, 24 sep 2026) |
| Techo de plausibilidad del viento 40 kt | -- | propio: los 34 reportes por encima en 2012-2025 (`mroc/analisis_mroc.py`) son errores de codificacion identificables; no mueve el p95 | propio |
| Umbral 5° y ventana 100 pasos en `pid_baseline.py` | -- | [P] §IV.D; aplicados a la norma del error (propio, declarado; metricas propias, no comparables con Tabla III) | referencia + propio |
| Checkpoint cada 250.000 pasos | -- | propio, operativo: 20 puntos de la curva de aprendizaje por agente (plan 12); no se usan para reanudar, porque un agente cortado se repite desde cero (plan 11) | propio |
| Minimo n = 6 pares para Wilcoxon | -- | con n = 5 el p bilateral minimo exacto es 2/2^5 = 0.0625 > 0.05 (Wilcoxon 1945) | derivacion |
| Tolerancias numericas en `tests/verificar.py` (p. ej. −16% < rho < −12%) | -- | son tolerancias de comprobacion, no parametros del experimento | n/a |

Regla operativa que queda escrita en el codigo: cada constante lleva su
fuente en el comentario adyacente, y donde la fuente es bibliografica sin
verificacion en linea, el comentario lo dice.
