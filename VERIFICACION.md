# Estado verificado del proyecto

Este documento separa lo comprobado ejecutandolo de lo que todavia es una
afirmacion pendiente. Las horas son de Costa Rica (UTC-6).

Reproducir con:

```bash
python -m tests.verificar --csv datos/MROC.csv
```

Estado final (30 de septiembre de 2026). Los 60 agentes del reentrenamiento (3
dominios x 2 reglas x 10 semillas, perfil paper, 5M pasos) estan entrenados en
cuatro tandas, del 26 al 29 sep (secciones 41-42 y 44-46), sin ningun `FALLO`;
los cuatro intentos cortados se reentrenaron desde cero. Estan evaluados con el
protocolo de [P] §IV.D y con los casos de los autores, y analizados con el plan
registrado, sin cambios (seccion 47; `datos/conclusiones_f1.csv`): en F1 solo
`ppo_prog_generico_light` iguala al PID (-1,64 puntos, IC al 90 % de -2,96 a
-0,32); los otros cinco tipos quedan como no concluyentes (de -8,1 a -11,7
puntos), y el PID es mas suave en los seis. La turbulencia de Dryden cumple el
criterio de Yeager (seccion 48: sigma simulada/teorica de 0,995 a 1,010).
La ultima reproduccion desde un clon
nuevo es la de la seccion 43 (27 sep, 107/107 con `--csv`, 3 min 49 s; `tests/`
no cambia desde el 26 sep).

Despues del 30 sep solo cambiaron comentarios y docstrings, los scripts de
figuras y tablas de la memoria (`mroc/figuras_cap5.py`) y una opcion nueva de
`mroc/potencia.py` (`--planificacion`, semillas para un estudio futuro); ni los
resultados (`datos/`, `modelos/`) ni el codigo de `config/congelados.txt` (solo se reescribieron comentarios).
El 6 dic 2026 se anadieron tres analisis posteriores al plan, sin reentrenar
(secciones 49-51), con sus datos aparte: los resultados anteriores no
cambiaron.

Comprobacion en este repositorio (8 nov 2026). `python -m tests.verificar`,
99/99 sin `--csv` (el bloque del METAR necesita `datos/MROC.csv`, que se
descarga con `python -m mroc.metar_mroc`); entorno, 12/12.

Secciones 5 a 11. Sus resultados estan en `datos/archivo_2026-09-23/` y
`modelos/archivo_2026-09-23/` (las rutas `datos/...` y `modelos/...` de esas secciones se leen
dentro de esas carpetas). Se obtuvieron antes de las correcciones de las secciones
13 a 20, con la observacion del paquete (secciones 25-26) y con 2M pasos, y no
son comparables con los del reentrenamiento.

---

## Entorno con el que se verifico

Hasta el 24 de septiembre de 2026 la verificacion NO se hizo con las
versiones fijadas en `requirements.txt`, sino con las del venv de desarrollo,
mas recientes. Desde ese dia `requirements.txt` fija esas mismas versiones y
el entorno se instala desde `requirements.lock.txt`, el `pip freeze` completo
del venv verificado (seccion 22).

| Componente | `requirements.txt` hasta el 24 sep | Entorno del experimento (`requirements.lock.txt`; `requirements.txt` desde el 24 sep) |
|---|---|---|
| Python | 3.11 (Docker) | 3.14.7 (venv) |
| numpy | 2.3.5 | 2.5.3 |
| pandas | 2.3.3 | 3.0.5 |
| scipy | 1.16.3 | 1.18.1 |
| matplotlib | via SB3[extra] (transitiva) | 3.11.2 (la importa `mroc/figura_viento.py`) |
| statsmodels | 0.14.6 | 0.15.0 |
| requests | 2.32.5 | 2.34.2 |
| gymnasium | via SB3 | 1.3.0 |
| torch | >=2.8 via SB3 | 2.14.0+cpu |
| stable-baselines3 | 2.9.0 | 2.9.0 |
| `pyfly-fixed-wing` | 0.1.2 | 0.1.2 |
| `gym-fixed-wing` | GitHub | GitHub, commit `877e4ba`, + parche |

Antes, el venv de desarrollo instalaba sin techo de version y se movia con
cada `pip install`. Ahora `scripts/instalar_lock.sh`, que usa `setup.sh`,
instala el lock y falla si `scripts/comprobar_entorno.py` encuentra alguna
diferencia (seccion 23); las herramientas de calidad del codigo van en un
entorno aparte (`.venv-dev/`) para que el venv siga identico al lock.

Conclusion practica: hace falta Python 3.14 para reproducir el entorno
exacto (el lock tiene ruedas para 3.14), y al menos 3.12 para estas
versiones: numpy 2.5.3 y scipy 1.18.1 declaran `Requires-Python: >=3.12`.

### Instalar torch en version CPU

`pip install "stable-baselines3[extra]"` a secas arrastra toda la pila
CUDA (varios GB de wheels `nvidia-*`), una descarga inutil aqui: el
entrenamiento esta limitado por CPU, no por GPU. Instalar torch primero desde
el indice CPU:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install "stable-baselines3[extra]==2.9.0"
```

[Hoy el entorno se instala con `scripts/instalar_lock.sh`: `torch==2.14.0+cpu`
y el resto del lock con `--no-deps`; a mano, `REPRODUCIR.md` §2.]

---

## 1. Verificado

### 1.1 Defecto de orden de argumentos en el Dryden de PyFly

Confirmado sobre `pyfly-fixed-wing==0.1.2` instalado desde PyPI.

La firma declarada en `pyfly/dryden.py` es `(self, dt, b, h=100, V_a=25,
intensity=None)`. La llamada en `pyfly/pyfly.py`, linea 648, es literalmente:

```python
self.dryden = DrydenGustModel(self.turbulence_sim_length, dt, b, intensity=turbulence_intensity)
```

Numerador del filtro H_u medido:

| | Valor |
|---|---|
| Con los argumentos en su sitio | 0.262041 |
| Tal como lo llama PyFly | 1.511911 |
| Factor | 5.7698 |

Se reprodujo ademas en vivo dentro del simulador, evidencia mas fuerte que
el calculo aislado: con la configuracion que trae `gym-fixed-wing`, el modelo
de turbulencia de PyFly queda con `dryden.dt = 2000` cuando el paso de
integracion del simulador es `0.01`. El 2000 es el `steps_max` de
ese JSON, que `fixed_wing.py` (linea 40) pasa como `turbulence_sim_length`, entrando en la ranura de `dt`.

> Nota: con el `pyfly_config.json` de PyFly (`turbulence_sim_length` de 300)
> el modelo queda con `dt=300`; con la configuracion de `gym-fixed-wing`, 2000.
> El defecto es el mismo y el numero concreto depende del JSON que se cargue.

Efecto neto (anadido el 24 sep 2026, FORMULARIO.md D11). El factor 5.77
es el del numerador del filtro, no el de la turbulencia que sale. Con la llamada de PyFly, el ruido de entrada
queda escalado por sqrt(pi / L), con L el `turbulence_sim_length` (1500 al
evaluar), en lugar de sqrt(pi / 0.01), y las muestras quedan separadas L
segundos: la salida es practicamente ruido blanco de amplitud minima. La
turbulencia resultante es mucho mas debil, no mas fuerte:

| Desviacion tipica (m/s), preset `light` | u | v | w |
|---|---|---|---|
| Llamada de PyFly (50 semillas, 1500 pasos; comprobacion de FORMULARIO.md) | 0.045 | 0.032 | 0.006 |
| Argumentos en su sitio (50 semillas, 2000 s simulados; comprobacion) | 1.06 | 1.04 | 0.77 |
| Lo que pide la MIL-F-8785C a 100 m (sigma_w = 0.1 W_20, 3.7.3.4, p. 53; sigma_u = sigma_v = 1.38 sigma_w, figura 11, p. 56) | 1.06 | 1.06 | 0.77 |

Repetido el mismo dia con `pyfly.dryden.DrydenGustModel` (50 semillas):
0.045, 0.032 y 0.006 m/s con `(1500, 0.01, 2.1)`, frente a 1.04, 1.05 y
0.77 m/s con `(0.01, 2.1)` sobre 2000 s. Es coherente con la seccion 16, que
concluye por la via empirica que [C-res] se obtuvo "con una turbulencia que
exige menos". `MROCDrydenGustModel` construye el modelo con los argumentos
correctos, asi que el defecto solo afecta a la replica y a la lectura de los
resultados obtenidos con PyFly 0.1.2.

Historial del defecto (`github.com/eivindeb/pyfly` y
`github.com/eivindeb/fixed-wing-gym`, clonados el 24 sep 2026):

- La llamada `DrydenGustModel(self.turbulence_sim_length, dt, b, ...)` esta
  en `pyfly.py` desde el primer commit (`0c678c3`, 6 jun 2019). Hasta el 23
  abr 2020 la firma era `(self, size, dt, b, h=100, V_a=25,
  intensity=None)` y los argumentos coincidian.
- El commit `4150d82` (23 abr 2020, 19:53, *"refactor dryden turbulence
  model, fixing bug where wrong number of steps was simulated and wrong input
  used"*) quito `size` de la firma sin cambiar la llamada. De ahi sale el
  defecto, que publica la 0.1.2.
- El commit del paper en `fixed-wing-gym` (`131fc42`, 14 nov 2019) exigia
  `pyfly==0.1.1` desde el master de PyFly, que ese dia era `c6353e0` (13 nov
  2019), con la firma antigua. El defecto no existia en el codigo del paper
  de 2019, que construia el Dryden con h = 100 m y V_a = 25 m/s por
  defecto. Esa version tenia otros defectos del Dryden, los que su autor
  (Bøhn) corrigio en `9e9aa0c` (3 abr 2020), `04344e5` y `4150d82` (23 abr 2020);
  su efecto sobre la Tabla III no se ha medido aqui.
- [C-res] se reescribio en `cd691e1` (23 abr 2020, 20:01), 8 minutos despues
  de `4150d82`, y `fixed-wing-gym` paso a exigir `pyfly==0.1.2` en `df22547`
  (20:16). [C-res] pudo generarse ya con la llamada defectuosa; con que
  version exacta se genero no se puede saber.

### 1.2 Los filtros de Dryden son lineales en la intensidad

Cociente de los numeradores entre los presets `severe` y `light`: 3.0
exacto en los seis filtros, con denominadores identicos.

Matiz encontrado al automatizarlo: `H_q` y `H_r` tienen el coeficiente
principal del numerador a cero, asi que ese cociente concreto es 0/0. La
afirmacion se sostiene sobre los coeficientes no nulos. `tests/verificar.py`
lo excluye explicitamente en vez de taparlo.

### 1.3 `MROCDrydenGustModel` escala correctamente

Pasando la misma realizacion de ruido a los cinco escenarios (si no, la
aleatoriedad tapa el efecto), la desviacion tipica de la componente
longitudinal de rafaga dividida por W_20 sale constante:

| Escenario | W_20 (kt) | std(u_g)/W_20 |
|---|---|---|
| `generico_light` | 15.0 | 0.06538 |
| `generico_moderate` | 30.0 | 0.06538 |
| `mroc_tipico` | 7.6 | 0.06538 |
| `mroc_severo` | 13.7 | 0.06538 |
| `mroc_extremo` | 25.9 | 0.06538 |

El escalado es exacto.

### 1.4 Parche a Gymnasium

`patches/apply_gymnasium_patch.sh` aplica sobre el clon actual de
`fixed-wing-gym` y produce exactamente el diff de tres lineas documentado
(dos imports y `gym.GoalEnv` -> `object`). El original queda en
`fixed_wing.py.orig`.

### 1.5 Adaptador `MROCFixedWingEnv`

Comprobado contra el simulador real:

- `reset(seed=...)` devuelve la tupla `(obs, info)`; `obs` tiene forma `(14,)` [hoy (60,), con la observacion del paper: secciones 25-26].
- `step(action)` devuelve 5 elementos con `terminated` y `truncated` separados.
- Inyectar turbulencia sobre una configuracion con `turbulence: false` lanza
  `RuntimeError` con mensaje util.
- El modelo inyectado recibe `dt` igual al del simulador (0.01), frente al
  2000 que deja PyFly.
- 50 pasos de simulacion con turbulencia del MROC corren sin error.
- `crear_env()` devuelve la fabrica esperada.

### 1.6 Integracion con Stable-Baselines3

- `python -m mroc.smoke_test` pasa entero.
- `check_env` de SB3 acepta el entorno (despues de las dos correcciones de
  la seccion 3).
- PPO entrena 512 pasos sobre el escenario `mroc_severo` en 1.6 s y
  `predict()` devuelve una accion valida.

Ese tiempo confirma de paso que el coste esta en integrar la dinamica: a esta
escala nada sugiere necesidad de GPU.

### 1.7 El analisis METAR se reproduce

Ejecutado sobre el `MROC.csv` real (66 MB, 385.009 reportes) con pandas 3.0.5:

- `cobertura_por_anio.csv` y `percentiles.csv` salen identicos byte a byte
  a los que estan versionados en `datos/`.
- 321 reportes con cizalladura declarada en pista 07, el primero en 2015.
  (Desde el 23 sep 2026, 299 en la ventana 2012-2025: seccion 17.1.)
- 119.326 observaciones validas en la ventana 2012-2025.
- Tiempo de ejecucion: unos 5 s (mas la escritura de `viento_procesado.csv`,
  106 MB).

---

## 2. Pendientes iniciales, ya cerrados

### 2.1 Entrenamiento largo de PPO

*(Hecho: seccion 5, linea base PID con protocolo propio; seccion 7, linea
base PID con el protocolo del paper; seccion 10, resultado de la matriz de
tres semillas, archivado el 24 sep 2026; secciones 41-47, los 60 agentes del
reentrenamiento.)*

### 2.2 Docker (verificado el 24 de septiembre de 2026, seccion 22; retirado el mismo dia, seccion 23)

18 de septiembre de 2026, madrugada, con el demonio ya activo y la cuenta de
usuario en el grupo `docker`. Antes de construir se corrigieron dos cosas del
`Dockerfile`: instalar torch desde el indice CPU antes de `requirements.txt`
(si no, la imagen arrastra la pila CUDA) y anadir un `.dockerignore` (el
`COPY . .` metia `.venv`, `modelos/` y el clon de terceros).

- `docker build -t tfm-mroc .`: correcto (exit 0; imagen de 3.12 GB,
  `python:3.11-slim` + torch 2.14 CPU + SB3 2.9.0).
- `docker run --rm tfm-mroc` (smoke test): "Montaje correcto", con
  Python 3.11.16, numpy 2.3.5, scipy 1.16.3, gymnasium 1.3.0.
- `tests.verificar` dentro de la imagen: fallo, `SyntaxError` bajo Python
  3.11 por un f-string con expresion multilinea en `mroc/escenarios.py`
  (sintaxis solo valida en Python ≥ 3.12). Era un defecto real del paquete,
  no de Docker: contradecia el requisito entonces declarado de "Python 3.10 en
  adelante". Corregido el 18 sep 2026 a las 00:25. La suite no se
  volvio a ejecutar dentro de esa imagen: no se hizo nada mas con Docker
  mientras la maquina entrenaba las replicas.

24 de septiembre de 2026: verificado con el entorno del experimento
(seccion 22). La imagen pasa a `python:3.14.7-slim-trixie`, fijada por
digest, e instala `requirements.lock.txt`. `docker build` correcto (3.09 GB)
con `pip freeze` identico al lock dentro de la imagen; smoke test con Python
3.14.7, numpy 2.5.3, scipy 1.18.1 y torch 2.14.0+cpu; `tests.verificar --csv
/datos/MROC.csv` dentro del contenedor: 53/53.

Retirado el 24 de septiembre de 2026 (seccion 23). La suite no lanza
entornos en paralelo y no detecto que en la imagen no se podia entrenar:
faltaban las bibliotecas del sistema de opencv. Docker se retiro; quedan la
instalacion automatica y la manual, con un script que comprueba el entorno.

### 2.3 El rumbo verdadero de la pista 07 (RESUELTO, 19 de septiembre de 2026)

Adoptado: 69.0 grados, de la fuente oficial primaria: AIP de Centroamerica
(COCESNA), AD 2.12 MROC, tabla de caracteristicas fisicas de pista,
enmienda NON-AIRAC 58/26 efectiva 03 de septiembre de 2026:

> RWY 07: `069 GEO / 071.41 MAG`

URL: `https://www.cocesna.org/aipca/AIP_2658/Eurocontrol/COCESNA/2026-09-03-NON%20AIRAC/html/eAIP/ES-AD-2.MROC-es-ES.html#MROC-AD-2.12`

El portal eAIP de COCESNA estuvo caido buena parte de septiembre (el indice
`aipca/` devolvia un error fatal de PHP, `mysql_pconnect()` no existe desde
PHP 7) y los enlaces profundos indexados por buscadores caducan en cada ciclo
AIRAC. A la tabla se llega desde `cocesna.org` → Servicios → AIM →
`aipca/history.html` (lista las ediciones vigentes) → la edicion NON-AIRAC
58/26 → AD 2 → MROC → AD 2.12.

Nombre de la fuente (corregido el 23 de septiembre de 2026): no existe una
"AIP de Costa Rica" aparte. Segun su prefacio (GEN 0.1), la AIP de
Centroamerica la publica la AIM de la ACNA de COCESNA con los servicios de
informacion aeronautica de Belice, Costa Rica, El Salvador, Guatemala,
Honduras y Nicaragua. La enmienda 58/26 seguia vigente ese dia. Referencia:
COCESNA (2026).

| Fuente | Rumbo verdadero | p95 cruzada | Diferencia frente a 70 (guia previa) |
|---|---|---|---|
| AirportGuide (SJO) | 69.1 | 8.74 kt | +0.9% |
| Carta SID NANJO, AIP de Centroamerica (COCESNA) | 69.3 | 8.72 kt | +0.7% |
| AIP de Centroamerica (COCESNA), AD 2.12 | 69.0 | 8.76 kt | +1.1% |
| Guia previa (sin confirmar) | 70.0 | 8.66 kt | --- |
| SkyVector | 71.0 | 8.57 kt | -1.0% |

Las tres fuentes independientes, incluida la oficial (AD 2.12), coinciden en
69.0-69.3.

Sensibilidad al rumbo. Un analisis inicial lo tenia por el parametro mas
sensible del analisis porque un error de 7 grados mueve el p95 un 25%. Eso
vale para el rango 63-77, explorado a ciegas; el rango de incertidumbre REAL,
una vez consultadas las fuentes, es 69.0-71.0, y ahi el p95 se mueve
alrededor de un 2 % (8.76 kt con 69.0 frente a 8.57 kt con 71.0). El
parametro esta mucho mejor acotado de lo que parecia y ha dejado de ser un
bloqueo.

`RUMBO_VERDADERO_PISTA_07` se actualizo de 70.0 a 69.0 en
`mroc/analisis_mroc.py` y en el `mroc/metar_mroc.py` de entonces (hoy solo descarga los METAR: seccion 23); `percentiles.csv` y
`sensibilidad_rumbo.csv` se regeneraron. No dependen de este parametro (no
cambiaron) los percentiles de viento sostenido y de racha, el recuento de
eventos `WS R07` ni los escenarios de entrenamiento de la matriz PPO/PID, que
usan el viento sostenido, no la componente cruzada.

Reproducir la tabla con `datos/sensibilidad_rumbo.csv` o:

```bash
python -m mroc.analisis_mroc --csv datos/MROC.csv --salida datos/
```

### 2.4 Entrenamiento de los agentes PPO

*(Hecho: seccion 6, pipeline; seccion 9, primeros resultados; seccion 10,
resultado de la matriz de tres semillas, archivado el 24 sep 2026; seccion 11,
estudio del curriculo; secciones 41-46, los 60 agentes del reentrenamiento.)*


---

## 3. Defectos corregidos en `mroc/env.py`

Los dos salieron de validar el entorno con `check_env` de Stable-Baselines3.

### 3.1 Observaciones en float64 contra un espacio float32

El entorno original construye las observaciones en `float64` pero declara un
`observation_space` en `float32`. SB3 castea por su cuenta durante el
entrenamiento, asi que PPO corre igual y el defecto pasa inadvertido;
`check_env` si lo rechaza.

Corregido en `MROCFixedWingEnv._castear_obs`.

### 3.2 Limites mal derivados para las observaciones de tipo accion

Este defecto requiere mas detalle.

El bucle que construye `observation_space` en `fixed_wing.py` (lineas 62-100)
toma los limites de `simulator.state[nombre]`, es decir del estado fisico,
sin distinguir si la observacion es de tipo `"action"`. Pero con
`scale_space: true` las observaciones de tipo accion son la accion
escalada a `[scale_low, scale_high] = [-1, 1]`, no el estado fisico.

`elevator` y `aileron` no violan sus limites en el reset (FORMULARIO.md D2,
24 sep 2026): el elevador no es simetrico, va de -30 a 35 grados y en el reset
vale -0.08 en la escala; el aleron va de -32.5 a 32.5 y vale 0. Salen de los
elevones de PyFly, de -30 a +35 grados, `pyfly.py` lineas 502-526.
`throttle` va de `[0, 1]` en el fisico, asi que al observarse escalado toma el
valor -1 en el reset y queda fuera del espacio declarado:

```
idx 13 (throttle): valor=-1  limites=[0, 1]
```

Consecuencia practica: el entorno no valida. No afecta al entrenamiento:
`VecNormalize` no usa estos limites (normaliza con medias y varianzas
moviles) y SB3 tampoco; solo `check_env` los mira (secciones 26 y 31).
Ademas, tras el primer paso esas entradas son la suma de los cambios de la
consigna, no la accion escalada.

Corregido en `MROCFixedWingEnv._corregir_limites_de_acciones`, sin tocar el
codigo de terceros.


---

## 4. Densidad del aire del MROC

Calculada desde los propios METAR (`tmpf`, `dwpf`, `alti`), presentes en el
99.8% de la ventana 2012-2025. n = 129.344.

Metodo: presion de estacion desde el reglaje altimetrico y la elevacion,
presion de vapor desde el punto de rocio por la formula de Magnus con los
coeficientes de Alduchov y Eskridge (6.1094, 17.625 y 243.04; alduchov1996,
ec. 21, p. 608), y densidad del
aire humedo como suma de las densidades parciales de aire seco y vapor. El
aire humedo es menos denso que el seco; en el Valle Central, con puntos de
rocio de 17.6 C de media, ignorarlo sobreestimaria la densidad.

Frente a la
CIPM-2007 completa (picard2008), el codigo toma Z = 1 (declarado), el factor
de mejora f = 1 (declarado en el codigo desde el 24 sep 2026, seccion 32.1;
alduchov1996 recomienda para aire humedo su ec. 22, p. 608, con
f = 1.00071 exp(0.0000045 p)) y la presion de vapor por Magnus en vez de las
ecs. A1.1-A1.3 (p. 153). Efecto conjunto medido en la comprobacion sobre la media
a 100 m: -0.031 % frente a la CIPM completa. El 8.7 % de los reportes de
2012-2025 pasa de 27 C, fuera del rango de la CIPM, 15-27 C, apendice A.3,
p. 154 (FORMULARIO.md ecs. 3.2 y 3.5 y D18).

| Metrica | media | p5 | p50 | p95 |
|---|---|---|---|---|
| rho en superficie (kg/m3) | 1.0606 | 1.0409 | 1.0632 | 1.0754 |
| rho a 100 m sobre el campo | 1.0501 | 1.0305 | 1.0526 | 1.0647 |
| presion de estacion (hPa) | 908.69 | 906.47 | 908.90 | 911.32 |
| temperatura (C) | 22.83 | 19.0 | 22.0 | 28.0 |
| punto de rocio (C) | 17.57 | 13.0 | 18.0 | 21.0 |

*(Actualizacion del 24 sep 2026, seccion 32: sin los 53 reportes de QNH
imposible, n = 129.291 y rho = 1.0608 en superficie y 1.0502 a 100 m;
p5, p50 y p95 cambian en la cuarta cifra o no cambian. `datos/densidad.csv`
tiene los valores vigentes.)*

La densidad esta un 13.4% por debajo del 1.225 que trae PyFly (14.3% a la
altura nominal de vuelo).

La variacion estacional es de solo un 0.5%, asi que un unico valor de
`rho` basta y no hace falta una densidad por escenario.

Validacion independiente de la formula: con aire seco a 15 C y 1013.25 hPa
devuelve 1.225022 kg/m3, frente a 1.225 de la atmosfera estandar al nivel del
mar (FORMULARIO.md D18). La diferencia sale de usar R y M_a de la CIPM-2007, R_d = 287.048
J/(kg K), en lugar de R* y M0 de la atmosfera estandar, 287.053; calculo
propio. La prueba de `tests/verificar.py` admite 0.002.

Elevacion (RESUELTO, 19 de septiembre de 2026): 929 m, AIP de Centroamerica
(COCESNA), AD 2.2 MROC, "Elevacion: 929 M (3048 FT)", misma enmienda
NON-AIRAC 58/26 que resolvio el rumbo (§2.3). `ELEVACION_MROC_M` se actualizo
de 921.0 a 929.0 en `mroc/densidad_mroc.py`; `datos/densidad.csv` se
regenero (tabla de arriba). Frente a la estimacion anterior (921 m, sin cita),
rho se mueve un 0.1% (1.0511 -> 1.0501 a la altura de vuelo), por debajo
de la variacion estacional ya declarada (0.5%).

Hasta el 23 sep 2026, `RHO_MROC` en `mroc/escenarios.py` y `scenarios/*.json`
seguia en 1.0511 (valor provisional de 921 m; los nueve agentes PPO entonces
entrenados usan `rho=1.0511`), declarado como desviacion conocida e inmaterial frente
al valor recomendado (1.0501), porque cambiarlo invalidaba esos escenarios sin
un beneficio medible. Al decidir reentrenar se corrigio a 1.0501 y se
regeneraron los escenarios (seccion 17); desde la seccion 32 es 1.0502.

---

## 5. Linea base PID

Reproducido el PID que PyFly trae sintonizado para el Skywalker X8, sobre los
6 escenarios, 20 episodios de 1000 pasos cada uno con semillas 0-19. Tiempo
total: 4 minutos.

| Escenario | W_20 | MSE actitud (deg2) | Variacion total aleron (deg) | Convergencia |
|---|---|---|---|---|
| `mroc_tipico` | 7.6 | 358.7 | 196.9 | 90% |
| `mroc_severo` | 13.7 | 358.6 | 315.0 | 90% |
| `control_densidad` | 15.0 | 359.1 | 340.7 | 90% |
| `generico_light` | 15.0 | 326.1 | 364.1 | 90% |
| `mroc_extremo` | 25.9 | 388.4 | 562.7 | 85% |
| `generico_moderate` | 30.0 | 330.9 | 701.5 | 85% |

Lecturas, con la cautela de que 20 episodios son pocos:

1. La variacion total del aleron crece de forma monotona con W_20 y es la
   metrica que de verdad discrimina entre escenarios: va de 197 a 702 grados,
   un factor de 3.6. El MSE de actitud apenas se mueve (326-388) porque lo
   domina el transitorio inicial hacia la referencia, no la turbulencia.

2. `control_densidad` (340.7) frente a `generico_light` (364.1): mismo viento,
   distinta densidad, un 6% menos de movimiento de aleron con la densidad del
   MROC. Va en la direccion esperable, pero con 20 episodios puede estar
   dentro del ruido. No es concluyente sin mas muestras.

3. La tasa de convergencia del PID cae del 90% al 85% en los dos escenarios
   mas turbulentos, justo el margen donde Bøhn et al. situan la ventaja del
   RL: es el sitio donde mirar.

Metricas definidas ANTES de entrenar nada: fijarlas despues de ver los
resultados del RL viciaria la comparacion.

Regenerar con:

```bash
python -m mroc.pid_baseline --episodios 20 --steps-max 1000 --salida datos/
```


---

## 6. Pipeline de entrenamiento y evaluacion (17 de septiembre de 2026)

Todo lo de esta seccion tiene su fuente en `REFERENCIAS_PROTOCOLO.md`; aqui
solo se dice que corre.

### 6.1 Entrenamiento (`mroc/entrenar_ppo.py`)

Prueba de 50.000 pasos sobre `sin_turbulencia`, 6 actores en
`SubprocVecEnv`, `VecNormalize`, PPO con los hiperparametros de Stable
Baselines PPO2, MLP [64, 64] tanh, curriculo desde 0.25:

- 1.538 pasos/s en una CPU de 24 nucleos y 32 hilos con torch 2.14 CPU.
  2M pasos ≈ 22 min; 5M ≈ 54 min.
- Tasa de exito 0.00 a los 50k pasos con el curriculo en 0.25, lo esperable
  para una politica casi aleatoria: [P] §V situa la convergencia hacia los 2M
  pasos. Se registra en `entrenamiento.csv` por actualizacion.

### 6.2 Evaluacion (`mroc/evaluar.py`)

PID sobre 3 casos del test set del paper en `sin_turbulencia` y
`generico_light`, con `steps_max 1500`, `on_success done`, bandas 5/5/2 y
racha de 100:

| Escenario | Exito (todos) | Variacion de control (s⁻¹) |
|---|---|---|
| `sin_turbulencia` | 100% | 0.254 |
| `generico_light` | 100% | 0.522 |

Tabla III de [P] para el PID: 0.199 sin turbulencia y 0.457 en light. Mismo
orden de magnitud con solo 3 casos; la comparacion seria es sobre los 100.

### 6.3 Escenarios con viento medio

Regenerados los 7 JSON con `wind_magnitude_min == wind_magnitude_max`, y
verificado que PyFly aleatoriza la orientacion en cada reset (`pyfly.py`,
`Wind.reset`, lineas 678-683). Tres comprobaciones nuevas en
`tests/verificar.py` fijan los valores contra `datos/percentiles.csv`.

### 6.4 Checkpoints y continuacion (`--continuar`)

Entrenamiento de 6.000 pasos, luego `--continuar` hasta 12.000, con
checkpoint cada 3.000:

- El contador sigue: 6.144 → 12.288 (SB3 completa el rollout de 768).
- Cuatro checkpoints, cada uno con `modelo`, `vecnormalize.pkl` y
  `curriculo.json`.
- El estado del curriculo se recarga: el enfriamiento final (15) cuadra
  exactamente con 25 − 2 (fase 1) − 8 (fase 2) decrementos.
- `entrenamiento.csv` se anexa en vez de sobrescribirse.

Al continuar, los entornos se recrean y los episodios en curso se pierden,
igual que en la rama `load=True` de [C-train]. No afecta al agente.

### 6.5 Correccion a la linea base PID anterior (seccion 5)

`datos/pid_baseline.csv` se midio con un protocolo propio (umbral 5°
sobre la norma del error, 1000 pasos sin parada, sin Va, condiciones del
muestreador) y no es comparable con la Tabla III de [P]. Se conserva como
metricas propias; la linea base comparable es la que produce `mroc/evaluar.py`
sobre el test set del paper (`datos/eval_pid_*.csv`).


---

## 7. Linea base PID con el protocolo del paper (17 de septiembre de 2026)

`mroc/evaluar.py --controlador pid` sobre los 100 casos de [C-test] en los
7 escenarios: 700 episodios, 10 min 42 s.

| Escenario | Exito roll | pitch | Va | Todos | Variacion de control (s⁻¹) | Paper (PID) |
|---|---|---|---|---|---|---|
| `sin_turbulencia` | 100 | 100 | 91 | 91 | 0.281 | 98 / 0.199 |
| `generico_light` | 100 | 100 | 88 | 88 | 0.523 | 99 / 0.457 |
| `generico_moderate` | 100 | 100 | 87 | 87 | 0.834 | 87 / 0.781 |
| `mroc_tipico` | 100 | 100 | 95 | 95 | 0.359 | -- |
| `mroc_severo` | 100 | 100 | 96 | 96 | 0.465 | -- |
| `mroc_extremo` | 100 | 100 | 95 | 95 | 0.680 | -- |
| `control_densidad` | 100 | 100 | 93 | 93 | 0.489 | -- |

Lectura frente a la Tabla III de [P]:

- La estructura coincide sin turbulencia y en light: roll y pitch al 100% en
  todos los escenarios, y todos los fallos del PID son de `Va`; en el paper es
  asi sin turbulencia y en light (98 y 99 en Va), pero en moderate el PID pierde
  cabeceo (93) y en severe alabeo y cabeceo (99 y 96) (`REFERENCIAS_PROTOCOLO.md` §8).
- Discrepancias: `Va` sale 7, 11 y 3 puntos por debajo del paper sin
  turbulencia, en light y en moderate (91, 88 y 87 frente a 98, 99 y 90), y el
  exito conjunto coincide en moderate (87); la variacion de
  control es 0.05-0.08 s⁻¹ mayor en los tres. Causas candidatas, ninguna
  verificada: (a) [P] genero 100 casos por cada condicion de viento y
  aqui se usa el conjunto `wind_none` para todas; (b) el repositorio actual
  de `fixed-wing-gym` puede no ser identico al de 2019; (c) el paper evaluo
  con el Dryden defectuoso (`VERIFICACION.md` §1.1) y aqui se usa el
  corregido, aunque eso no explica el caso sin turbulencia [descartada el 24 sep
  2026: el codigo del paper de 2019 no tenia el defecto, §1.1]. Se documenta como
  limitacion de la reproduccion.
- Los escenarios del MROC no son mas dificiles para el PID que los
  genericos: `mroc_severo` (96%) queda por encima de `sin_turbulencia`
  (91%). Con n=100 la diferencia no es concluyente; el contraste formal lo
  dara `mroc/analisis_resultados.py`.
- La variacion de control crece con W_20 dentro de cada familia
  (mroc: 0.36 → 0.47 → 0.68; genericos: 0.28 → 0.52 → 0.83), como en [P]
  §V.B: *"its control variation grows fast with increasing disturbance"*.

Archivos: `datos/eval_pid_casos.csv` (700 filas) y `datos/eval_pid_resumen.csv`.


---

## 8. Incidencia: el agente PPO empeora en su propia distribucion (17 de septiembre de 2026)

Estado: resuelto (ver "Reevaluacion de la incidencia" mas abajo y las
secciones 9-11).

### Hechos

Con el lote de tres agentes lanzado (2M pasos cada uno), al primer checkpoint
(250.000 pasos, `ppo_sin_turbulencia`) el curriculo seguia en 0.25 con
0 exitos en la ventana de 100 episodios. Diagnostico sobre la propia
distribucion de entrenamiento (curriculo 0.25, 20 episodios, misma semilla
para todas las politicas):

| Politica | Exito | Pasos/ep | Recompensa/ep | error roll | error pitch | error Va | Terminacion |
|---|---|---|---|---|---|---|---|
| Accion nula (0, 0, 0) | 10% | 1758 | −868 | 19.6° | 14.5° | 6.1 m/s | 11 steps, 9 crash Va |
| Aleatoria N(0,1) recortada | 0% | 1059 | −1600 | 32.3° | 21.6° | 7.2 m/s | 19 crash Va |
| PPO 12k pasos (casi sin entrenar) | 0% | 1705 | −1238 | 41.4° | 30.4° | 9.7 m/s | 11 crash, 9 steps |
| PPO 250k pasos | 0% | 2000 | −1579 | 95.7° | 55.3° | 21.7 m/s | 20 steps, 0 crash |
| PID (Tabla II de [P]), mismo criterio de entrenamiento, 30 ep | 100% | 2000 | −56 | 0.9° | 0.3° | -- | 0 crash |

La fila del PID fija el techo: el criterio de exito del entrenamiento es
alcanzable y la tarea en curriculo 0.25 es facil para un controlador
competente (−0.028 por paso). El fallo esta en el aprendizaje del agente.

El agente a 250k sobrevive siempre y no sigue la referencia: bajo la
recompensa verdadera es peor que no hacer nada (−1579 frente a −868). PPO no
esta optimizando lo que debe. El lote se detuvo para no gastar una hora de
CPU en un pipeline que va hacia atras; los checkpoints se conservan.

### Analisis de la recompensa (fixed_wing.py, `get_reward`, lineas 674-774)

Con `form: absolute` la recompensa por paso es la suma plana
`−Σ clip(|e|/3.2, 0, 0.3) − termino de accion`, que no esta en [−1, 0]
(FORMULARIO.md ecs. 5.5 y 5.6 y D3). Ni el
termino de accion ni el termino `action_bound` tienen tope, asi que la
recompensa por paso no esta acotada por abajo: con acciones alternas ±10 en
los tres actuadores vale −29.8 (`tests/verificar.py`, bloque 4), y con |a| ≤ 1
la cota es −1.3; y `step_fail` da pasos − 2000, con cota −1999 si
falla en el primer paso. Con acciones N(0, 1), el minimo depende de cuantos
pasos se muestrean.
Cada factor de actitud satura a partir de |e| = 0.96 rad ≈ 55°
(`np.clip(..., 0, component["max"])`, linea 739). A partir de ahi la
recompensa es plana: un agente que deriva mas alla de 55° deja de recibir
gradiente hacia el objetivo y solo le queda la senal de "no estrellarse"
(`step_fail: "timesteps"` → recompensa = pasos − 2000 al fallar, linea
411-413). Es exactamente la politica observada: 95° de error, cero choques.

El paper entreno con esta misma recompensa (no con las mismas restricciones: "Procedencia de la configuracion", abajo) y convergio ([P] §V), asi que
la diferencia esta en la traduccion Stable Baselines → SB3 o en el entorno
adaptado. Hipotesis en prueba, cada una una variante de la ablacion:

| Variante | Hipotesis |
|---|---|
| V1 sin normalizacion de recompensa | `VecNormalize` divide por la desviacion del retorno (~38); la senal por paso queda en −0.02 y el choque, recortado a −10, pierde peso relativo |
| V2 defaults de SB3 | los defaults de PPO2 (768 muestras por actualizacion) son demasiado ruidosos en SB3 aunque sean fieles al paper |
| V3 red compartida | la `MlpPolicy` de SB comparte las dos capas entre politica y valor; en SB3 se pusieron redes separadas |
| V4 sin recorte de recompensa | preserva el peso del `step_fail` frente al error por paso |
| V5 sin normalizacion + red compartida | combinacion de V1 y V3 |

Todas con 100k pasos, semilla 0, y medidas con la misma vara: 30 episodios en
curriculo 0.25 frente a la accion nula.

Resultados de la ronda 1 (100k pasos; exito, recompensa/ep, error medio de
alabeo, % de episodios que terminan por restriccion):

| Variante | Exito | Recompensa/ep | error roll | Choques |
|---|---|---|---|---|
| Accion nula (referencia) | 10.0% | −998 | 20.7° | 73% |
| V0 pipeline actual | 0% | −1034 | 42.1° | 0% |
| V1 sin normalizacion de recompensa | 0% | −1333 | 57.1° | 60% |
| V2 defaults de SB3 (2048 x 6 muestras, 10 epocas, lr 3e-4, ent 0) | 6.7% | −993 | 36.0° | 6.7% |
| V3 "red compartida" | 0% | −1034 | 42.1° | 0% |
| V4 sin recorte de recompensa | 0% | −1663 | 79.4° | 83% |
| V5 sin normalizacion + "red compartida" | 0% | −1333 | 57.1° | 60% |

Lecturas: (a) el pipeline actual reproduce la patologia ya a 100k pasos, asi
que la resolucion de la ablacion basta; (b) quitar la normalizacion o el
recorte empeora: descartadas como causa; (c) los defaults de SB3, con
lotes 16 veces mayores, son la unica variante con exitos, pero siguen lejos
del PID (100%); (d) V3 y V5 no fueron tests validos: dieron los mismos
numeros que V0 y V1 respectivamente, hasta el ultimo decimal, porque en
SB3 ≥ 1.8 `net_arch=[64, 64]` ya no crea capas compartidas (changelog v1.8.0,
*"Removed shared layers in `mlp_extractor`"*).

Correccion (17 de septiembre de 2026, misma tarde): la hipotesis de que
la `MlpPolicy` de Stable Baselines usada por el paper compartia las dos capas
entre actor y critico no se sostiene. Lo muestra el codigo:
Stable Baselines, `stable_baselines/common/policies.py`, clase `FeedForwardPolicy` (base de `MlpPolicy`), lineas 553-555: `if net_arch is None: layers = [64, 64]; net_arch = [dict(vf=layers, pi=layers)]`.
La politica por defecto del paper tiene actor y critico separados de
[64, 64], exactamente lo que ya hace `entrenar_ppo.py` con
`dict(pi=[64, 64], vf=[64, 64])`. No hay hueco de fidelidad en la
arquitectura, y V3/V5 probaban algo que el paper no usaba. La variante con
capas compartidas (V9, `mroc/politica_compartida.py`) se conserva como
exploratoria, no como reproduccion.

Resultado de la ronda 2 (restricciones post-paper): V6, sin `Va ≤ 70` ni
`omega ±720`, no aprende peor: diverge. PyFly integra sin tope, las
observaciones desbordan `float32` (`RuntimeWarning: overflow encountered in
cast` en `env.py:128`), aparecen NaN y PPO aborta con `ValueError: Expected
parameter loc ... found invalid values: nan`. Las restricciones que anadio
`b5b593f` no son un castigo arbitrario: son lo que termina los episodios
divergentes. La hipotesis "el paper entreno sin terminaciones" queda en
suspenso hasta comprobar que restricciones tenia el propio PyFly en
noviembre de 2019 (el 0.1.2 de PyPI es de abril de 2020, posterior al
paper).

Comprobado en el historial de PyFly (clon completo, 60 commits,
2019-06-06 a 2020-04-25; commit `c6353e0` del 2019-11-13): PyFly solo
restringia `omega_{p,q,r}` a ±180°/s, igual que en HEAD, y nunca tuvo
restriccion en `Va`. Como el gym del paper (`131fc42`) ponia las de `omega`
a `null` (es decir, las desactivaba al aplicarlas al simulador), en la epoca
del paper no habia ninguna terminacion por restriccion. Con la evidencia
de V6, lo mas plausible es que los autores se toparon con la misma
divergencia y anadieron las restricciones una semana despues de publicar
(`b5b593f`). Es una inferencia, no un hecho documentado: el mensaje del
commit solo dice "update configs". V7 y V8 no llegaron a ejecutarse porque el
script murio en V6; se repiten en la ronda 2b manteniendo las restricciones:
V7 `step_fail = 0`, V7b `step_fail = 0` + bandas de 3°, V10 solo bandas de 3°.

Resultado de la ronda 2b (100k pasos, restricciones mantenidas):

| Variante | Exito | Recompensa/ep | error roll | Choques | Accion nula (misma config) |
|---|---|---|---|---|---|
| V7 `step_fail = 0` | 0% | −709 | 71.7° | 57% | −616, 73% choques |
| V7b V7 + bandas de 3° | 0% | −709 | 71.7° | 57% | idem |
| V10 solo bandas de 3° | 0% | −1034 | 42.1° | 0% | −998 |

Quitar la penalizacion por choque empeora: el agente se estrella mas y con
mas error; la penalizacion solo abarataba estrellarse. V7b = V7 y V10 = V0
hasta el ultimo decimal porque las bandas de exito no intervienen ni en la
dinamica ni en la recompensa (solo en el indicador de exito y en
`on_success`, que aqui es `none`): esperable, no un fallo. Descartadas a
100k: normalizacion, recorte, arquitectura, restricciones, penalizacion y
bandas. Solo los lotes grandes de SB3 (V2) muestran exitos.

Observacion descartada como causa (historial de `fixed-wing-gym`): la
seccion `observation` de la configuracion es identica en el commit del paper
(`131fc42`), en `b5b593f` y en HEAD: `length: 1`, mismos 14 estados, ventanas
de 5 pasos solo en las tres acciones. Los *"five previous time steps"* de
[P] §V.A son `length: 5`, como en el modelo CNN de los autores, y la
observacion del paquete no es la del paper, que da los errores y no incluye
α ni β (seccion 25); esta comparacion solo miro el historial del archivo del
paquete, no las configuraciones de los modelos entrenados de los autores. La unica
diferencia es el ruido de observacion, 0.1 en `131fc42` y 0 desde `b5b593f`;
el texto de [P] §IV dice *"No sensor noise is added"*, asi que HEAD coincide
con el articulo. Se prueba de todos modos como V12.

Ultima diferencia documentada entre optimizadores, en prueba (ronda 5):
en Stable Baselines PPO2 `cliprange_vf=None` (default) significa usar el
mismo `cliprange` para la funcion de valor (recorte del critico ACTIVADO),
mientras que en SB3 `clip_range_vf=None` significa SIN recorte. Con lotes de
768 muestras por actualizacion, el critico sin recorte es un candidato
razonable a la inestabilidad observada. V11 = PPO2 + `clip_range_vf=0.2`;
V13 = V11 + ruido 0.1.

Resultado de la ronda 5 (100k pasos): V11 `clip_range_vf=0.2`: 0%,
−1673, 100% choques. V12 ruido de observacion 0.1: 0%, −1683, 100% choques.
V13 ambas: 0%, −1373, 70% choques. Todas peores que V0 a 100k. El recorte del
critico no era la causa; se mantiene en `entrenar_ppo.py` por fidelidad
(es lo que hace SB PPO2 por defecto), no por rendimiento.

Resultado parcial de la ronda 4 (500k pasos, pipeline fiel = V0, semilla
0): recompensa −442 por episodio frente a −998 de la accion nula,
error medio de alabeo 12.2° y de cabeceo 3.3°, 2000 pasos, cero
choques. A 100k el mismo pipeline daba 42° y −1034. El agente esta
aprendiendo a seguir la referencia. El exito sigue en 0% porque en entrenamiento
exige 95 de 100 pasos seguidos dentro de ±5°/±5°/±2 m/s en las tres
variables a la vez (`success_streak_fraction: 0.95` en
`fixed_wing_config.json`, igual en el paquete y en los dos modelos de los
autores; FORMULARIO.md D4). Los 100 consecutivos son el criterio de la
evaluacion, [P] §IV.D; la diferencia solo afecta al curriculo
(`REFERENCIAS_PROTOCOLO.md` §3).

Ronda 4 completa (500k pasos, 30 episodios en curriculo 0.25):

| Variante | Semilla | Exito | Recompensa/ep | error roll | error pitch | Choques |
|---|---|---|---|---|---|---|
| V0 defaults PPO2 (paper) | 0 | 0% | −442 | 12.2° | 3.3° | 0% |
| V0 defaults PPO2 (paper) | 1 | 0% | −1387 | 101.1° | 32.2° | 0% |
| V2 defaults SB3 | 0 | 100% | −126 | 2.7° | 3.0° | 0% |
| V2 defaults SB3 | 1 | 96.7% | −187 | 3.0° | 3.1° | 0% |
| Accion nula | -- | 10% | −998 | 20.7° | 16.4° | 73% |

Lectura: con los hiperparametros del paper traducidos a SB3, el
resultado depende de la semilla: una aprende y la otra colapsa en la misma
politica "sobrevivir sin seguir la referencia" que mostro el checkpoint de
250k (semilla 0 del lote original, que tambien colapso). Con los defaults de
SB3 (2048 x 6 muestras por actualizacion, lotes de 64, 10 epocas, lr 3e-4,
sin bonus de entropia) el agente resuelve la tarea de entrenamiento al 100%
a 500k pasos. La diferencia mas plausible es el tamano del lote: 768
muestras por actualizacion con 4 epocas son ~16 veces menos datos por
gradiente que 12.288 con 10 epocas, y el colapso a la meseta saturada de la
recompensa (§"Analisis de la recompensa") es irreversible una vez ocurre.
Decision: el perfil `sb3` se adopta como desviacion declarada de [P],
justificada por esta ablacion (se aplica mas abajo en esta misma seccion y lo
confirman las secciones 9-11; la prueba 1.d la sustituyo el 25 sep 2026 por el
perfil `paper`, seccion 34). Descartado: la fidelidad a [P] con el perfil
`paper` (inestable entre semillas).

Lote de 2M relanzado (18:31, pipeline fiel + `clip_range_vf=0.2` +
curriculo fijado antes del primer reset), semilla 0, `sin_turbulencia`:
segun los checkpoints, el curriculo alcanzo 1.0 (los rangos completos del codigo, no los de la Tabla I de [P]: alabeo inicial ±110°; seccion 24)
antes de 1.5M pasos, con 51/100 exitos en la ventana a dificultad
completa en el checkpoint de 1.5M y 5/100 en el de 1.75M (bache tras subir de
nivel, o inestabilidad; lo dira la curva completa y la evaluacion sobre el
test set del paper). El pipeline fiel al paper, con las dos correcciones,
aprende en esta semilla, hasta que el curriculo llega a 1.0.

Curva completa (`entrenamiento.csv`, tasa de exito sobre los ultimos 100
episodios): 0.25 → 0.52 hacia los 580k pasos; exito subiendo de 0.29 a 0.55
entre 580k y 1.43M; salto del curriculo de 0.52 a 1.00 a los 1.415M (regla
de [C-train]: `nivel = min(2 · exito, 1)`, y con exito 0.52 el siguiente
nivel es directamente 1.0, los rangos completos del codigo: alabeo inicial
±110°, objetivos ±60°; seccion 24); a partir de ahi la
tasa de exito cae de 0.55 a 0.03 en 500k pasos y no se recupera. Es el
mismo colapso a la politica "sobrevivir sin seguir", pero disparado por el
salto a dificultad completa, no por la fase inicial. El paper describe el
curriculo como progresivo (*"progressively made more difficult"*, [P] §IV.C);
la implementacion de [C-train] permite este salto de 0.52 a 1.0 en una sola
actualizacion.

Tabla por tramos del agente fiel (`modelos/ppo_sin_turbulencia/entrenamiento.csv`,
2.000.640 pasos, 32.8 min con CPU compartida):

| Tramo (pasos) | Exito medio | Exito al final del tramo | Curriculo |
|---|---|---|---|
| 0-250k | 0.000 | 0.00 | 0.25 |
| 250k-500k | 0.009 | 0.05 | 0.25 |
| 500k-750k | 0.307 | 0.41 | 0.52 |
| 750k-1M | 0.387 | 0.49 | 0.52 |
| 1M-1.25M | 0.475 | 0.46 | 0.52 |
| 1.25M-1.5M | 0.502 | 0.51 | 1.00 (desde 1.415M) |
| 1.5M-1.75M | 0.239 | 0.05 | 1.00 |
| 1.75M-2M | 0.047 | 0.09 | 1.00 |

Evaluacion del agente fiel (2M, perfil paper) sobre los 100 casos de
[C-test], protocolo IV.D (`datos/eval_ppo_sin_turbulencia_*.csv`):

| Escenario | Exito roll | pitch | Va | Todos | Variacion de control (s⁻¹) | Paper (RL) | PID aqui |
|---|---|---|---|---|---|---|---|
| `sin_turbulencia` | 50 | 98 | 73 | 34 | 0.166 | 100 / 0.517 | 91 / 0.281 |
| `generico_light` | 51 | 100 | 75 | 31 | 0.601 | 100 / 0.748 | 88 / 0.523 |

Falla el alabeo (50%), coherente con los 101° de error del colapso; cabeceo y
velocidad se mantienen. La variacion de control sin turbulencia (0.166) es
incluso menor que la del PID (0.281): la firma de la politica "hacer poco y
sobrevivir". Este agente no reproduce la fila RL de la Tabla III; queda
como evidencia de la inestabilidad del perfil `paper` en SB3, no como
resultado del TFM.

Prueba decisiva: perfil `sb3` + curriculo completo, 2M pasos, semilla 0,
`sin_turbulencia` (`modelos/prueba_sb3_sin_turbulencia/`, 27.3 min a 1.220
pasos/s):

| Tramo (pasos) | Exito medio | Exito al final del tramo | Curriculo |
|---|---|---|---|
| 0-250k | 0.000 | 0.01 | 0.25 |
| 250k-500k | 0.395 | 0.64 | 0.56 (desde 332k) |
| 500k-750k | 0.420 | 0.15 | 1.00 (desde 528k) |
| 750k-1M | 0.190 | 0.16 | 1.00 |
| 1M-1.25M | 0.301 | 0.46 | 1.00 |
| 1.25M-1.5M | 0.561 | 0.68 | 1.00 |
| 1.5M-1.75M | 0.786 | 0.79 | 1.00 |
| 1.75M-2M | 0.752 | 0.74 | 1.00 |

Sobrevive al salto. Llega a dificultad completa en 528k (el fiel en
1.415M) y cae a 0.15 como el fiel, pero se recupera: 0.46 → 0.68 → 0.79 →
0.74 en nivel 1.0 (los rangos del codigo, no la Tabla I de [P]; seccion 24).
La diferencia entre los dos perfiles esta en el tamano del lote y las epocas
(12.288 muestras x 10 epocas frente a 768 x 4 por actualizacion), no en el
entorno ni en el curriculo, que son identicos.

Evaluacion del agente decisivo sobre los 100 casos de [C-test], protocolo
IV.D (`datos/eval_prueba_sb3_sin_turbulencia_*.csv`):

| Escenario | Exito roll | pitch | Va | Todos | Var. control (s⁻¹) | Subida roll (s) | Establec. roll (s) | Sobreosc. roll | Paper (RL) | PID aqui |
|---|---|---|---|---|---|---|---|---|---|---|
| `sin_turbulencia` | 100 | 97 | 98 | 95 | 0.129 | 0.97 | 1.98 | 15.8% | 100 / 0.517 / 0.265 s / 1.58 s / 21% | 91 / 0.281 |
| `generico_light` | 100 | 98 | 98 | 98 | 0.341 | 1.03 | 2.23 | 17.9% | 100 / 0.748 / 0.210 s / 1.68 s / 28% | 88 / 0.523 |

Reproduce la estructura del hallazgo de [P]: el agente supera al PID en
tasa de exito (95 frente a 91; 98 frente a 88) y generaliza a turbulencia
que no vio en entrenamiento (98% en light), que es la afirmacion central
de [P] §V.B. Frente a la fila RL de la Tabla III: 5 y 2 puntos menos de exito;
variacion de control menor que la del RL del paper y que la del PID
(politica mas suave); tiempos de subida ~4 veces mayores (0.97 s frente a
0.27 s): converge, aunque mas despacio.

Decision aplicada (regla fijada de antemano): el perfil `sb3` supero el
salto del curriculo y el test set, asi que se adopta como desviacion
declarada del paper para los tres agentes. El agente decisivo pasa a ser el
agente `sin_turbulencia` (alias `modelos/ppo_sb3_sin_turbulencia`);
`generico_light` y `mroc_severo` se entrenan con `scripts/archivo/lote_sb3.sh` y el
mismo presupuesto. Los intentos con el perfil `paper` se conservan en
`modelos/*intento*` y `modelos/ppo_sin_turbulencia` como evidencia.

*(Corregido en la seccion 10: la comparacion de exito de este parrafo (95
frente a 91, 98 frente a 88) es de una sola semilla y no sobrevivio a la
replicacion con tres semillas por agente. La decision de adoptar el perfil
`sb3` como desviacion declarada se mantuvo hasta la prueba 1.d (seccion 34), que la sustituyo por el perfil `paper`; la lectura de que el PPO supera
al PID en exito, no.)*

Reevaluacion de la incidencia: el diagnostico a 250k (seccion "Hechos")
midio bien que el agente era peor que la accion nula en ese momento, pero la
conclusion "PPO esta optimizando en la direccion equivocada" fue
prematura. [P] §V situa la convergencia hacia los 2M pasos; a 250k el
agente estaba en una fase transitoria de "primero no estrellarse", y la
ablacion a 100k no podia distinguir variantes porque en este entorno todas
se ven mal tan pronto. Consecuencias: (1) detener el lote de 2M fue
innecesario; se relanza con las dos correcciones referenciadas que si
salieron de la ablacion (`clip_range_vf` y el curriculo fijado antes del
primer reset); (2) lo que si aporto la ablacion es la lista de hipotesis
descartadas con evidencia, el hallazgo de la divergencia sin restricciones,
la procedencia git de la configuracion y la omision de `clip_range_vf`; (3) el
criterio de alarma correcto para el entrenamiento no es "peor que la accion
nula a 250k" sino la curva de `entrenamiento.csv` frente a los valores de V0 a
500k (−442, 12°).

Resultado de la ronda 3 (exploratoria, capas compartidas): V9 con
restricciones: exito 10%, recompensa −1088, error 46.9°, sin choques; no
mejor que V0. V9b sin restricciones diverge con NaN exactamente igual que V6,
lo que confirma que la divergencia es del simulador sin topes, no de la
arquitectura. Compartir capas no es la solucion (y, corregido arriba, tampoco
era la topologia del paper).

### Procedencia de la configuracion (historial git de `fixed-wing-gym`)

El clon es completo (121 commits, 2019-06-08 a 2020-04-27). La configuracion
con `step_fail: "timesteps"`, `shaping: true`, `max: 0.3` y `scaling`
3.2/3.2/25/60 entro en el commit `131fc42` (2019-11-14) "add correct config
file", el dia siguiente al envio de arXiv v1 de [P]; la racha de exito se
fijo en 100 ese mismo dia (`7742b24` "set original target streak
requirement"). La estructura de recompensa que se esta usando es la del
paper: el fallo no se explica por una deriva de configuracion.

Matices de esa lectura:

- La ecuacion (30) de [P] da ζ2 = 2.25 para el cabeceo; la configuracion
  publicada usa 3.2 (igual que el alabeo). ζ1 es 3.3 en el paper y 3.2 en la
  configuracion. Discrepancia menor entre articulo y codigo.
- `97a0077` (2020-04-22) "change default values for goal bounds": las bandas
  de exito de alabeo y cabeceo pasan de 3° a 5° (verificado con
  `git show 131fc42:...config.json`: bounds 3/3/2). Afecta al criterio del
  curriculo en entrenamiento; la evaluacion las fija a 5/5/2 por [C-eval].
  Mas laxo ahora que en el paper; no puede ser causa del fallo.
- `b5b593f` (2019-11-20) "update configs", una semana despues del envio de
  [P]: anade `Va constraint_max: 70` y `omega_{p,q,r}` en ±720°/s, y pone el
  ruido de observacion de 0.1 a 0. En el commit del paper (`131fc42`) `Va`
  ni siquiera figura entre los estados del simulador y los `omega` tienen
  `constraint_min/max: null`. Cada violacion de una restriccion termina el
  episodio con `step_fail = pasos − 2000`. Todos los choques observados en
  esta incidencia son `termination: "Va"`.

  Hipotesis principal: el agente del paper entreno sin esas terminaciones
  y solo veia la recompensa por paso; el de este trabajo ve penalizaciones de hasta
  −2000 que, normalizadas y recortadas a −10, dominan el objetivo y empujan a
  "sobrevivir a cualquier actitud", donde la recompensa esta saturada y no
  hay camino de vuelta. Se prueba en la segunda ronda de ablacion: V6 sin las
  restricciones post-paper; V7 `step_fail = 0` manteniendolas; V8 = V6 con
  bandas de 3° como en 2019. (Resultado, arriba: V6 diverge, V7 empeora y V8 no
  llego a ejecutarse.)

Nota tecnica: Python 3.14 usa `forkserver` como metodo de arranque de
procesos por defecto en Linux. Cualquier script que cree un `SubprocVecEnv`
tiene que hacerlo dentro de `if __name__ == "__main__":`; `entrenar_ppo.py`
ya lo cumple.


---

## 9. Resultados preliminares de la matriz (17 de septiembre de 2026, noche)

Primer agente con el perfil adoptado, `ppo_sb3_sin_turbulencia` (entrenado
SIN turbulencia, fiel al dominio de entrenamiento de [P] §IV.C), evaluado con
el protocolo IV.D sobre los 100 casos de [C-test] en los 7 escenarios, frente
al PID en los mismos casos:

| Escenario | PID exito | PPO exito | PID var. control | PPO var. control |
|---|---|---|---|---|
| `sin_turbulencia` | 91 | 95 | 0.281 | 0.129 |
| `generico_light` | 88 | 98 | 0.523 | 0.346 |
| `generico_moderate` | 87 | 94 | 0.834 | 0.589 |
| `mroc_tipico` | 95 | 97 | 0.359 | 0.219 |
| `mroc_severo` | 96 | 98 | 0.465 | 0.306 |
| `mroc_extremo` | 95 | 99 | 0.680 | 0.487 |
| `control_densidad` | 93 | 99 | 0.489 | 0.326 |

El agente supera al PID en exito y mueve menos las superficies en los 7
escenarios, incluidos los del MROC, que no vio en entrenamiento (ni
turbulencia, ni viento medio, ni densidad de 1.0511). Es la generalizacion
que reporta [P] §V.B, reproducida con condiciones derivadas de datos reales
del sitio.

### Primer contraste estadistico (`mroc/analisis_resultados.py`, ejecutado)

Con PID y un solo PPO hay dos familias (F1 PPO vs PID; F3 dentro vs fuera de
dominio); F2 espera al agente MROC. 104 contrastes, 62 significativos tras
Holm:

- Exito (McNemar exacto): ninguna diferencia es significativa tras Holm.
  Ej.: light 98 vs 88, p = 0.013 crudo → 0.091 corregido. Con 100 pares y
  pocos discordantes el test tiene poca potencia a estas tasas: es una
  limitacion a declarar y un argumento para mas casos de prueba si se quiere
  cerrar esa pregunta.
- Variacion de control: PPO menor en los 7 escenarios, delta de Cliff
  −0.68 a −0.83, todas significativas. Es el resultado mas solido.
- Tiempo de subida en alabeo: PPO mas rapido (delta −0.34 a −0.46,
  significativas). En cabeceo: PPO mucho mas lento (≈85-95 pasos frente a
  ≈23 del PID, delta +0.95 a +0.98), con mayor sobreoscilacion en ambos
  ejes (0.16-0.28 frente a 0.04-0.12), como en la Tabla III de [P], donde el
  PID gana en sobreoscilacion.
- Tiempo de establecimiento en alabeo: sin diferencia significativa.
- F3, dentro frente a fuera de dominio (¿se degrada el agente fuera de su
  dominio?): 95% en su dominio y 94-99% en los seis escenarios que no vio;
  ninguna diferencia es significativa (McNemar, p crudos 0.125-1.0). Para
  este agente no hay degradacion fuera del dominio de entrenamiento. La
  pregunta interesante, si el agente ESPECIALIZADO en el MROC se degrada
  fuera, queda para `ppo_sb3_mroc_severo`.

Archivos: `datos/eval_ppo_sb3_sin_turbulencia_*.csv`, `datos/analisis_contrastes.csv`.

### Agente especializado en el MROC (`ppo_sb3_mroc_severo`), test set del paper, 7 escenarios

| Escenario | Exito roll | pitch | Va | Todos | Var. control | Generalista (`sin_turbulencia`) | PID |
|---|---|---|---|---|---|---|---|
| `sin_turbulencia` | 100 | 99 | 83 | 73 | 0.161 | 95 | 91 |
| `generico_light` | 99 | 99 | 86 | 66 | 0.363 | 98 | 88 |
| `generico_moderate` | 97 | 100 | 87 | 61 | 0.590 | 94 | 87 |
| `mroc_tipico` | 99 | 97 | 82 | 67 | 0.247 | 97 | 95 |
| `mroc_severo` (su dominio) | 99 | 97 | 84 | 65 | 0.328 | 98 | 96 |
| `mroc_extremo` | 93 | 99 | 85 | 60 | 0.503 | 99 | 95 |
| `control_densidad` | 98 | 95 | 86 | 63 | 0.349 | 99 | 93 |

Lectura, con cautela: el agente entrenado en las condiciones del MROC es
peor que el generalista y que el PID en los 7 escenarios, incluido su
propio dominio (65% frente a 98%). Alabeo y cabeceo se mantienen
(93-100%); falla la velocidad (82-87%) y, sobre todo, mantener las tres
variables en banda a la vez durante 100 pasos. A la pregunta "¿aporta algo el
entrenamiento especifico del sitio?", esta realizacion responde no, la
empeora. Pero con una sola semilla y la curva de entrenamiento mas
floja de las tres (0.28 de exito sobre su distribucion a 2M, frente a 0.74
del generalista) no se puede distinguir "la especializacion perjudica" de
"esta semilla salio mal". Tres semillas por agente resolverian esa
ambiguedad; hasta entonces el resultado se reporta como una realizacion, no
como una conclusion.

### Curvas de entrenamiento de los tres agentes (perfil `sb3`, 2M, semilla 0)

Limitacion declarada: una sola semilla por agente. La ronda 4 de la
ablacion mostro variabilidad real entre semillas; cada agente es una
realizacion y las diferencias entre agentes incorporan esa varianza no
estimada (`REFERENCIAS_PROTOCOLO.md` §1, subseccion "Tres semillas por agente").

| Tramo | `sin_turbulencia` | `generico_light` | `mroc_severo` |
|---|---|---|---|
| 250k-500k (exito al final) | 0.64 | 0.39 | 0.33 |
| curriculo 1.0 desde | 528k | 651k | 676k |
| 500k-750k | 0.15 | 0.45 → 0.07 | 0.39 |
| 1M-1.25M | 0.46 | 0.23 | 0.1 |
| 1.5M-1.75M | 0.79 | 0.40 | 0.2 |
| 1.75M-2M | 0.74 | 0.38 | 0.29 |

El agente entrenado con turbulencia light se estanca en ~0.40 de exito sobre
su propia distribucion de entrenamiento, frente a 0.74 del entrenado sin
turbulencia; el especializado en el MROC (viento medio 7.57 m/s, Dryden
W_20 13.7 kt, rho 1.0511) termina en 0.29. En parte es esperable: en esos dos
el exito de entrenamiento se mide CON la perturbacion activa, una tarea mas
dificil. La comparacion relevante es la del test set, abajo.


### Matriz completa y analisis con las tres familias (17 de septiembre de 2026, 21:30)

Exito (%) sobre los 100 casos de [C-test], protocolo IV.D:

| Escenario | PID | PPO sin turbulencia | PPO light | PPO MROC |
|---|---|---|---|---|
| `sin_turbulencia` | 91 | 95 | 30 | 73 |
| `generico_light` | 88 | 98 | 35 | 66 |
| `generico_moderate` | 87 | 94 | 44 | 61 |
| `mroc_tipico` | 95 | 97 | 29 | 67 |
| `mroc_severo` | 96 | 98 | 29 | 65 |
| `mroc_extremo` | 95 | 99 | 33 | 60 |
| `control_densidad` | 93 | 99 | 32 | 63 |

Variacion de control (s⁻¹): el generalista es el mas suave en los 7
escenarios (0.13-0.59); el PID 0.28-0.83; el MROC 0.16-0.59; el de light el
mas brusco (0.15-1.11).

`mroc/analisis_resultados.py` con PID y los tres PPO: 424 contrastes en 3
familias, 222 significativos tras Holm (`datos/analisis_contrastes.csv`).

F1 - cada PPO frente al PID. El agente entrenado sin turbulencia supera
al PID en exito en los 7 escenarios, pero ninguna de esas 7 diferencias es
significativa tras Holm (McNemar con 4-17 pares discordantes); su variacion
de control es significativamente menor en los 7 (delta de Cliff −0.68 a
−0.83, en `sin_turbulencia` −0.83, segun el `analisis_contrastes.csv` de la
seccion 10). Los dos agentes entrenados con
perturbacion son significativamente peores que el PID en los 7 escenarios
(p corregidos ≤ 0.024), con 32-70 pares discordantes.

F2 - PPO-MROC frente a los otros PPO. Significativamente mejor que el
entrenado en light en los 7 (exito 60-73 frente a 29-44) y significativamente
peor que el generalista en los 7 (frente a 94-99). En variacion de control no
se distingue del generalista salvo sin turbulencia. El entrenamiento
especifico del sitio no aporta frente a no entrenar con perturbacion.

F3 - dentro frente a fuera de dominio. 0 de 18 contrastes de exito
significativos. Ningun agente se degrada fuera de su dominio; los
especializados rinden por debajo en todos los escenarios, dentro y fuera
de su dominio. La hipotesis inicial de la diagonal (que el agente especializado se
degrada fuera de su dominio: la diagonal contra el resto de la fila) no se
sostiene con esta evidencia.

Lectura. Lo que si se sostiene es lo que [P] §IV.C adopta
como decision de diseno sin justificarla: *"No wind or turbulence forces are
enabled during training"*. Con el mismo presupuesto, el mismo curriculo y los
mismos hiperparametros, los dos agentes entrenados con perturbacion alcanzan
la dificultad completa algo mas tarde (651k y 676k frente a 528k del
generalista), se estancan en 0.38 y 0.28 de exito sobre su distribucion y en
el test set quedan por debajo del PID. Mecanismo plausible, no demostrado:
con perturbacion activa la senal de exito del curriculo es mas ruidosa y el
salto a 1.0 llega con una politica menos consolidada. Con una sola semilla
por agente no se puede descartar que sea una realizacion desafortunada; el
propio paper tampoco reporta varias semillas.

Archivos: `datos/eval_ppo_sb3_{sin_turbulencia,generico_light,mroc_severo}_*.csv`,
`datos/eval_pid_*.csv`, `datos/analisis_contrastes.csv`.


### Replicas con semillas 1 y 2 (completadas; 18 de septiembre de 2026, madrugada)

Decision: dos semillas mas por agente (`scripts/archivo/lote_semillas.sh`),
evaluadas en cuanto terminan (`scripts/archivo/evaluar_replicas.sh`).

Primera replica del generalista (`ppo_sb3_sin_turbulencia_s1`):

| Escenario | Semilla 0 | Semilla 1 | Var. control s0 / s1 |
|---|---|---|---|
| `sin_turbulencia` | 95 | 64 | 0.129 / 0.118 |
| `generico_light` | 98 | 60 | 0.346 / 0.378 |
| `generico_moderate` | 94 | 49 | 0.589 / 0.648 |
| `mroc_tipico` | 97 | 61 | 0.219 / 0.238 |
| `mroc_severo` | 98 | 58 | 0.306 / 0.341 |
| `mroc_extremo` | 99 | 49 | 0.487 / 0.538 |
| `control_densidad` | 99 | 56 | 0.326 / 0.368 |

Exito final sobre su distribucion de entrenamiento: 0.74 (s0) frente a
0.28 (s1); curriculo 1.0 desde 528k (s0) y 664k (s1). La replica de
`generico_light` (s1) termina en 0.25, como la s0 (0.38).

Consecuencia inmediata, antes de tener las nueve realizaciones: la
conclusion provisional de la seccion anterior ("el agente entrenado sin
turbulencia supera al PID en los 7 escenarios") descansaba en una
realizacion afortunada. La varianza entre semillas del mismo agente
(94-99 frente a 49-64) es del mismo orden que las diferencias entre agentes
que se estaban interpretando. Si es estable entre semillas la variacion de
control (0.12 frente a 0.13; 0.49 frente a 0.54). La conclusion se
reescribira con las tres semillas de cada agente; hasta entonces, ninguna
afirmacion comparativa de exito entre agentes debe tomarse como resultado.

Replica del agente light (`ppo_sb3_generico_light_s1`):

| Escenario | light s0 | light s1 | Var. control s0 / s1 |
|---|---|---|---|
| `sin_turbulencia` | 30 | 54 | 0.148 / 0.515 |
| `generico_light` | 35 | 59 | 0.617 / 1.291 |
| `generico_moderate` | 44 | 65 | 1.109 / 1.845 |
| `mroc_tipico` | 29 | 58 | 0.332 / 0.969 |
| `mroc_severo` | 29 | 62 | 0.512 / 1.201 |
| `mroc_extremo` | 33 | 65 | 0.897 / 1.679 |
| `control_densidad` | 32 | 56 | 0.575 / 1.270 |

La segunda semilla del agente light dobla el exito de la primera con una
variacion de control 2-3 veces mayor: una politica mas agresiva que converge
mas veces. Con dos semillas por agente, el orden "generalista > MROC > light"
de la seccion anterior ya no es estable: light_s1 (54-65) queda por
encima de sin_turbulencia_s1 (49-64). A diferencia del generalista, aqui la
variacion de control NO es estable entre semillas.

Replica del agente MROC (`ppo_sb3_mroc_severo_s1`):

| Escenario | MROC s0 | MROC s1 | Var. control s0 / s1 |
|---|---|---|---|
| `sin_turbulencia` | 73 | 15 | 0.161 / 0.390 |
| `generico_light` | 66 | 15 | 0.363 / 0.648 |
| `generico_moderate` | 61 | 16 | 0.590 / 0.963 |
| `mroc_tipico` | 67 | 15 | 0.247 / 0.475 |
| `mroc_severo` | 65 | 17 | 0.328 / 0.574 |
| `mroc_extremo` | 60 | 17 | 0.503 / 0.821 |
| `control_densidad` | 63 | 17 | 0.349 / 0.608 |

Exito final en entrenamiento 0.04: casi colapsa, y en el test set queda muy
por debajo de la s0.

Tercera semilla del generalista (`ppo_sb3_sin_turbulencia_s2`), y las tres
juntas frente al PID:

| Escenario | s0 | s1 | s2 | Media (min-max) | PID | Var. control s0 / s1 / s2 |
|---|---|---|---|---|---|---|
| `sin_turbulencia` | 95 | 64 | 89 | 83 (64-95) | 91 | 0.13 / 0.12 / 0.15 |
| `generico_light` | 98 | 60 | 89 | 82 (60-98) | 88 | 0.35 / 0.38 / 0.35 |
| `generico_moderate` | 94 | 49 | 88 | 77 (49-94) | 87 | 0.59 / 0.65 / 0.59 |
| `mroc_tipico` | 97 | 61 | 91 | 83 (61-97) | 95 | 0.22 / 0.24 / 0.23 |
| `mroc_severo` | 98 | 58 | 90 | 82 (58-98) | 96 | 0.31 / 0.34 / 0.31 |
| `mroc_extremo` | 99 | 49 | 91 | 80 (49-99) | 95 | 0.49 / 0.54 / 0.49 |
| `control_densidad` | 99 | 56 | 91 | 82 (56-99) | 93 | 0.33 / 0.37 / 0.33 |

Con tres semillas, el generalista queda en media por debajo del PID en los
7 escenarios (77-83 frente a 87-96), con un rango de 30-50 puntos entre
semillas: una realizacion excelente (s0, 94-99, por encima del PID en los 7),
una buena (s2, 88-91, por encima del PID solo en 2 de 7) y una mediocre (s1,
49-64). La afirmacion "supera al PID" no sobrevive a la replicacion. La
variacion de control si: queda por debajo de la del PID en las tres semillas
y en los 7 escenarios (0.12-0.65 frente a 0.28-0.83), con una dispersion
entre semillas minima (≤ 0.06).

Las nueve curvas de entrenamiento (exito final sobre la propia
distribucion; paso en que el curriculo llego a 1.0). Los tres de la semilla 2
corrieron en paralelo (47-53 min en vez de 27-33; el resultado no
depende del tiempo de reloj):

| Agente | Semilla 0 | Semilla 1 | Semilla 2 |
|---|---|---|---|
| `sin_turbulencia` | 0.74 (1.0 desde 528k) | 0.28 (1.0 desde 664k) | 0.76 (1.0 desde 847k) |
| `generico_light` | 0.38 (1.0 desde 651k) | 0.25 (1.0 desde 835k) | 0.49 (1.0 desde 847k) |
| `mroc_severo` | 0.28 (1.0 desde 676k) | 0.04 (1.0 desde 823k) | 0.17 (1.0 desde 835k) |

El generalista es el mas alto en las tres semillas (en la 1, por poco: 0.28 frente a 0.25), pero su tarea de
entrenamiento es tambien la mas facil (sin perturbacion); el especializado en
el MROC es el mas bajo en las tres. El curriculo llega a 1.0 entre 528k y
847k en todas las realizaciones; la diferencia esta en lo que ocurre despues
del salto.

Pregunta abierta: con este protocolo (2M pasos, curriculo de
[C-train] con salto a 1.0, MLP), el resultado a 2M depende fuertemente de la
semilla. [P] reporta 100% con una realizacion y la politica CNN-MLP de su
fork, sin varianza. Posibles causas de la diferencia, ninguna verificada:
presupuesto insuficiente para consolidar tras el salto del curriculo, la
propia regla de salto o la politica CNN.


---

## 10. Resultado final de la matriz con tres semillas por agente (18 de septiembre de 2026, 02:15)

Nueve realizaciones PPO (3 agentes x 3 semillas, perfil `sb3`, 2M pasos,
curriculo de [C-train]) y el PID, todos sobre los mismos 100 casos de
[C-test] en los 7 escenarios, protocolo IV.D. `mroc/analisis_resultados.py`:
1.272 contrastes emparejados en 3 familias, 620 significativos tras Holm.
Archivos: `datos/resumen_semillas.csv`, `datos/analisis_contrastes.csv`,
`datos/eval_*_casos.csv`.

### Exito (%): media sobre 3 semillas (minimo-maximo)

| Escenario | PID | PPO sin turbulencia | PPO light | PPO MROC |
|---|---|---|---|---|
| `sin_turbulencia` | 91 | 83 (64-95) | 47 (30-58) | 46 (15-73) |
| `generico_light` | 88 | 82 (60-98) | 51 (35-60) | 45 (15-66) |
| `generico_moderate` | 87 | 77 (49-94) | 60 (44-71) | 45 (16-61) |
| `mroc_tipico` | 95 | 83 (61-97) | 48 (29-58) | 45 (15-67) |
| `mroc_severo` | 96 | 82 (58-98) | 50 (29-62) | 45 (17-65) |
| `mroc_extremo` | 95 | 80 (49-99) | 53 (33-65) | 43 (17-60) |
| `control_densidad` | 93 | 82 (56-99) | 49 (32-60) | 45 (17-63) |

### Variacion de control (s⁻¹): media sobre 3 semillas (minimo-maximo)

| Escenario | PID | PPO sin turbulencia | PPO light | PPO MROC |
|---|---|---|---|---|
| `sin_turbulencia` | 0.28 | 0.13 (0.12-0.15) | 0.29 (0.15-0.52) | 0.26 (0.16-0.39) |
| `generico_light` | 0.52 | 0.36 (0.35-0.38) | 0.78 (0.43-1.29) | 0.66 (0.36-0.98) |
| `generico_moderate` | 0.83 | 0.61 (0.59-0.65) | 1.23 (0.73-1.84) | 1.05 (0.59-1.61) |
| `mroc_tipico` | 0.36 | 0.23 (0.22-0.24) | 0.53 (0.30-0.97) | 0.42 (0.25-0.53) |
| `mroc_severo` | 0.47 | 0.32 (0.31-0.34) | 0.70 (0.40-1.20) | 0.58 (0.33-0.82) |
| `mroc_extremo` | 0.68 | 0.50 (0.49-0.54) | 1.06 (0.62-1.68) | 0.90 (0.50-1.36) |
| `control_densidad` | 0.49 | 0.34 (0.33-0.37) | 0.75 (0.42-1.27) | 0.62 (0.35-0.90) |

### Resultados que se mantienen en las tres semillas

1. Entrenar sin perturbacion produce mas exitos que entrenar con la
   turbulencia del sitio. F2, emparejado por semilla: el agente MROC es
   significativamente peor que el generalista de la misma semilla en 7 de
   7 escenarios, en las tres semillas (21/21). Responde a la pregunta de si
   aporta algo el entrenamiento especifico del sitio, y reproduce la decision
   de diseno de [P] §IV.C (*"No wind or turbulence forces are enabled during
   training"*).
2. El generalista mueve menos las superficies que el PID en los 7
   escenarios y en las tres semillas (F1, variacion de control: 21/21
   significativos, delta de Cliff −0.68 a −0.93), con una dispersion entre
   semillas minima (≤ 0.06 s⁻¹). Es el hallazgo mas estable de esta
   matriz (con los 60 agentes del reentrenamiento se invierte: el PID es mas
   suave en los seis tipos, seccion 47) y coincide con la Tabla III de [P] en turbulencia severa.
3. Ningun agente se degrada fuera de su dominio de entrenamiento. F3:
   2 de 54 contrastes de exito significativos. La hipotesis inicial de la
   diagonal no se sostiene: los especializados rinden por debajo en todos
   los escenarios, dentro y fuera de su dominio.

### Resultados que no se mantienen en las tres semillas

4. "El PPO supera al PID en exito." Solo 1 de 9 realizaciones (generalista
   s0) queda por encima del PID en los 7 escenarios, y ninguna de sus 7
   diferencias es significativa tras Holm. El generalista s2 empata (0/7
   significativos, medias 90 frente a 92); su s1 y las seis realizaciones
   entrenadas con perturbacion son significativamente peores que el PID
   en 6-7 de 7 escenarios. En media sobre tres semillas, todos los agentes
   PPO quedan por debajo del PID en los 7 escenarios.
5. La comparacion MROC frente a light cambia de signo con la semilla (s0:
   MROC mejor en 6/7; s1: peor en 7/7; s2: sin diferencia). No se puede
   afirmar nada.
6. La suavidad de los agentes entrenados con perturbacion tambien depende
   de la semilla (light: mas brusco que el PID en dos semillas, mas suave en
   una).

### El hallazgo transversal: la varianza entre semillas

El rango entre semillas del mismo agente es de 30-50 puntos de exito en el
generalista (49-99) y de 43-58 en el MROC (15-73), mayor que la mayoria de las
diferencias entre agentes. Con este protocolo (MLP, 2M pasos, salto del
curriculo a 1.0 por la regla de [C-train]) el resultado a 2M depende
fuertemente de la semilla, y el 100% de [P] no se reproduce: la mejor de
nueve realizaciones llega a 94-99 y la media a 77-83. [P] reporta una
realizacion con su politica CNN-MLP, sin varianza. Causas candidatas,
ninguna verificada: presupuesto insuficiente para consolidar tras el salto
del curriculo, la propia regla de salto (0.52 → 1.0 en una actualizacion) o
la politica CNN. Es la limitacion principal de esta matriz; ademas, indica
que una comparativa RL frente a PID con una sola semilla
por agente no es interpretable en este entorno.

### Comparacion con el PID

El PID sintonizado por [P] es deterministico, alcanza 87-96% en los 7
escenarios y no se degrada en los del MROC; el PPO, con el mejor protocolo
que la ablacion permitio identificar, lo iguala solo en su mejor semilla y es
mas suave, pero su exito varia mucho entre semillas.


---

## 11. Estudio del curriculo (cerrado; 18 de septiembre de 2026)

Decision, tras la seccion 10: las nueve curvas comparten el mismo guion
(salto del curriculo de ~0.5 a 1.0 en una actualizacion, hundimiento del
exito a 0.01-0.21, recuperacion dependiente de la semilla), asi que la regla
`min(2 · exito, 1)` de [C-train] es la causa candidata mas plausible de la
varianza entre semillas. Se repite la matriz completa (3 agentes x 3
semillas, perfil `sb3`, 2M) cambiando solo la regla de avance a
incrementos de +0.25 (`--curriculo progresivo`; REFERENCIAS_PROTOCOLO.md §3).
Todo lo demas es identico, de modo que la comparacion entre las dos matrices
aisla el efecto del schedule.

Los dos resultados posibles son utiles: si la varianza baja y las medias
suben, el veredicto PPO frente a PID puede cambiar y el schedule del codigo
de referencia queda identificado como fuente dominante de varianza; si no
cambia nada, la hipotesis mas plausible queda descartada con evidencia.

Scripts: `scripts/archivo/lote_curriculo.sh` (dos oleadas en paralelo) y
`scripts/archivo/evaluar_curriculo.sh` (evalua cada agente al terminar).

### Resultados (18 de septiembre de 2026, 13:20)

Nueve realizaciones con la regla progresiva, evaluadas igual que la matriz
principal. `mroc/analisis_resultados.py` sobre PID + las nueve: 1.272
contrastes, 600 significativos tras Holm (`datos/archivo_2026-09-23/curriculo/`).

Exito (%), media sobre 3 semillas (min-max): regla del paper → regla progresiva

| Escenario | PID | PPO sin turbulencia | PPO light | PPO MROC |
|---|---|---|---|---|
| `sin_turbulencia` | 91 | 83 (64-95) → 71 (50-86) | 47 (30-58) → 62 (59-65) | 46 (15-73) → 61 (51-78) |
| `generico_light` | 88 | 82 (60-98) → 75 (60-88) | 51 (35-60) → 65 (57-73) | 45 (15-66) → 60 (40-84) |
| `generico_moderate` | 87 | 77 (49-94) → 78 (69-88) | 60 (44-71) → 63 (56-68) | 45 (16-61) → 57 (45-76) |
| `mroc_tipico` | 95 | 83 (61-97) → 76 (71-83) | 48 (29-58) → 61 (55-68) | 45 (15-67) → 59 (50-72) |
| `mroc_severo` | 96 | 82 (58-98) → 78 (73-84) | 50 (29-62) → 65 (56-72) | 45 (17-65) → 62 (53-81) |
| `mroc_extremo` | 95 | 80 (49-99) → 76 (71-80) | 53 (33-65) → 63 (53-70) | 43 (17-60) → 59 (51-73) |
| `control_densidad` | 93 | 82 (56-99) → 78 (73-85) | 49 (32-60) → 66 (57-73) | 45 (17-63) → 63 (55-77) |

Rango entre semillas (max − min de exito, promedio de los 7 escenarios) y media global

| Agente | Rango paper | Rango progresivo | Media paper | Media progresiva |
|---|---|---|---|---|
| `sin_turbulencia` | 40.4 | 18.1 | 81.2 | 75.9 |
| `generico_light` | 28.9 | 13.7 | 51.2 | 63.5 |
| `mroc_severo` | 49.0 | 28.0 | 44.9 | 60.0 |

Variacion de control (s⁻¹), media: paper → progresivo

| Escenario | PID | PPO sin turbulencia | PPO light | PPO MROC |
|---|---|---|---|---|
| `sin_turbulencia` | 0.28 | 0.13 → 0.14 | 0.29 → 0.16 | 0.26 → 0.15 |
| `generico_light` | 0.52 | 0.36 → 0.38 | 0.78 → 0.53 | 0.66 → 0.60 |
| `generico_moderate` | 0.83 | 0.61 → 0.67 | 1.23 → 0.93 | 1.05 → 1.07 |
| `mroc_tipico` | 0.36 | 0.23 → 0.23 | 0.53 → 0.32 | 0.42 → 0.34 |
| `mroc_severo` | 0.47 | 0.32 → 0.33 | 0.70 → 0.47 | 0.58 → 0.52 |
| `mroc_extremo` | 0.68 | 0.50 → 0.54 | 1.06 → 0.76 | 0.90 → 0.86 |
| `control_densidad` | 0.49 | 0.34 → 0.35 | 0.75 → 0.50 | 0.62 → 0.56 |

Curvas con la regla progresiva (exito final sobre su distribucion y nivel
de curriculo alcanzado a 2M):

| Agente | Semilla 0 | Semilla 1 | Semilla 2 |
|---|---|---|---|
| `sin_turbulencia` | 0.53 en nivel 1.00 (1.0 desde 1363k) | 0.58 en nivel 0.75 | 0.52 en nivel 1.00 (1.0 desde 1757k) |
| `generico_light` | 0.43 en nivel 0.75 | 0.40 en nivel 0.75 | 0.33 en nivel 0.75 |
| `mroc_severo` | 0.31 en nivel 0.75 | 0.34 en nivel 0.75 | 0.51 en nivel 0.75 |

### Lectura

1. La hipotesis del mecanismo se confirma: acotar el salto del curriculo
   reduce la varianza entre semillas a la mitad en los tres agentes
   (40 → 18, 29 → 14, 49 → 28 puntos). El salto de ~0.5 a 1.0 de la regla de
   [C-train] era la fuente dominante de varianza.
2. La hipotesis del veredicto NO se confirma: ninguna de las nueve
   realizaciones supera al PID en ningun escenario. En F1, 6 de 9 son
   significativamente peores que el PID en 6-7 de 7 escenarios; las otras
   tres lo son en menos escenarios: generalista s1 en 4, MROC s0 en 3 y
   generalista s0 en ninguno.
   Reducir la varianza no basto para alcanzar al PID.
3. Los agentes entrenados con perturbacion suben (light 51 → 64, MROC
   45 → 60) y se vuelven mas suaves; el generalista baja (81 → 76). Los
   tres tipos de agente convergen entre si: en F2, la ventaja del generalista
   sobre el MROC pasa de 21/21 a 10/21 contrastes, y MROC frente a light
   desaparece (0/21).
4. El presupuesto actua como factor de confusion. Con los mismos 2M pasos, 7 de 9
   agentes progresivos terminan en nivel 0.75: la regla evita el salto pero
   consume el presupuesto en la rampa, y llegan a la evaluacion (dificultad
   completa) sin haber entrenado alli. Las dos que si llegaron a 1.0 lo
   hicieron a 1.36M y 1.76M. A presupuesto identico, la comparacion penaliza
   a la regla progresiva en dificultad final y la favorece en estabilidad;
   separar ambos efectos exigiria mas presupuesto para la regla progresiva
   (o un criterio de parada por nivel, no por pasos). Se declara como
   limitacion del estudio y no se ejecuto entonces. Decidido el 24 sep
   2026 para el reentrenamiento: 5M pasos para los 60 agentes, el valor por
   defecto de [C-train] (`REFERENCIAS_PROTOCOLO.md` §4). Con la regla del
   paper, los 9 agentes de esta matriz llegaron al 1.0 entre los 528k y los
   848k pasos.
5. F3 sigue sin degradacion fuera de dominio (5 de 54).

### Conclusion del estudio

El schedule del curriculo del codigo de referencia es la fuente dominante
de varianza entre semillas: acotarlo la reduce a la mitad sin tocar nada mas.
Pero reducir la varianza no basta para que el PPO alcance al PID con 2M
pasos: la regla progresiva intercambia estabilidad por tiempo a dificultad
completa. El veredicto de la seccion 10 se mantiene: con este
entorno y este presupuesto, el PID sintonizado por [P] es mas fiable que
cualquiera de las 18 realizaciones PPO, y el PPO conserva una ventaja
robusta en suavidad de control cuando se entrena sin perturbacion.

---

## 12. Decision sobre el tercer termino de la recompensa (20 de septiembre de 2026)

La propuesta aprobada del TFM describe una recompensa con tres terminos
ponderados (precision, eficiencia del actuador, estabilidad vibratoria).
La recompensa de [P] que usa este trabajo (seccion 8, "Analisis de la
recompensa") cubre los dos primeros (error de actitud/velocidad y delta de
accion), pero no tiene un termino explicito de estabilidad vibratoria.

Prueba informal, no una validacion (20 sep 2026): se anadio al config de
recompensa un termino `|omega_p| + |omega_q| + |omega_r|` (lineal,
`scaling=600`, `max=0.1`, sin ajustar contra ninguna fuente) y se entreno
200k pasos (semilla 0, escenario `sin_turbulencia`, perfil `sb3`, curriculo
`paper`) en paralelo con un baseline identico sin el termino. Ninguno
divergio ni fallo. Con 40 episodios evaluados a curriculo 0.25 con cada
politica resultante:

| Metrica | Sin termino | Con termino |
|---|---|---|
| `\|omega\|` medio (deg/s) | 2.43 | 0.92 |
| Error roll medio (deg) | 0.70 | 0.40 |
| Error pitch medio (deg) | 0.30 | 0.21 |
| Reward/episodio (con su propia funcion) | −809.6 | −768.9 |

El termino reduce la tasa angular como se esperaba, sin desestabilizar el
entrenamiento a esta escala. No es evidencia suficiente: una sola
semilla, 200k de 2M pasos, curriculo sin avanzar de 0.25, el mismo patron de
"primera realizacion afortunada" que en la seccion 9 no se sostuvo tras la
replica. Validarlo exigiria el mismo tratamiento que el resto del estudio
(3 semillas x 3 agentes, 2M pasos, analisis estadistico), estimado en varias
horas de computo.

Decision (20 sep 2026): no se persigue. Con el tiempo disponible, se
mantiene la recompensa de dos terminos de [P] como desviacion declarada
frente a la propuesta. La prueba queda como evidencia de que se considero y
de que, a esta escala, no se descartaria por inestabilidad, solo por costo.
Los objetivos y el planteamiento del TFM se ajustan para describir la
recompensa de dos terminos como la implementada, en vez de mantener el
compromiso de tres sin cumplirlo.

---

## 13. La evaluacion no estaba sembrada (23 de septiembre de 2026)

Hallazgo. `mroc/evaluar.py` llamaba `env.reset(options=...)` sin semilla,
y PyFly construye el `RandomState` del viento y del Dryden con `seed=None`:
en los seis escenarios con turbulencia, la realizacion de Dryden de cada
episodio salia de un generador sin semilla. El viento medio no intervenia:
los casos traen `wind_n/e/d = 0` en su estado y PyFly no sortea orientacion
cuando el viento viene dado (seccion 14). Comprobado ejecutando dos veces el
PID sobre los cinco primeros casos de `mroc_severo` con el script anterior:

| Caso | Pasos (corrida 1 / 2) | Variacion de control (1 / 2) |
|---|---|---|
| 0 | 320 / 418 | 0.478 / 0.402 |
| 1 | 382 / 314 | 0.390 / 0.392 |
| 2 | 353 / 235 | 0.551 / 0.753 |
| 3 | 221 / 299 | 0.579 / 0.512 |
| 4 | 227 / 224 | 0.623 / 0.449 |

Dos consecuencias para lo ya reportado:

1. El emparejamiento era parcial. Los contrastes de las secciones 9 y 10
   emparejan por indice de caso (mismo estado inicial y objetivo), pero los
   dos miembros de cada par vieron realizaciones de turbulencia distintas.
   McNemar y Wilcoxon siguen siendo validos como tests emparejados; se perdia
   la reduccion de varianza de los numeros aleatorios comunes.
2. Los porcentajes del PID en los escenarios con turbulencia no eran
   reproducibles corrida a corrida: el controlador es determinista, la
   evaluacion no. `sin_turbulencia` no se ve afectado.

[C-eval] resuelve el emparejamiento guardando el ruido en los casos.
Desde el commit
`cd691e1` de `fixed-wing-gym` (23-04-2020, "add turbuluence noise data to
test set for reproducible behaviour"), los conjuntos `light`, `moderate` y
`severe` traen en cada caso la clave `turbulence_noise`, un array de
4 x 1500 con el ruido blanco de entrada de los filtros de Dryden.
`evaluate_model_on_set` lo pasa al `reset` con el resto del caso
(`env_method("reset", **scenario)`), asi que todos los controladores ven la
misma turbulencia en el mismo caso: numeros aleatorios comunes. El conjunto
`wind_none` que usa este trabajo no trae ruido porque no tiene turbulencia.
La semilla por caso consigue el mismo efecto en los siete escenarios, que
comparten los casos de `wind_none`: es una diferencia de mecanismo, no de
protocolo. El viento medio tampoco consume extracciones en [C-eval], porque
viene escrito en el estado de cada caso; con el muestreador del entorno,
como en entrenamiento, consumia tres uniformes por reset (modulo, `w_n`,
`w_e`; `pyfly.py` 678-684); desde la seccion 18, dos (modulo y rumbo).

Correccion aplicada. `mroc/evaluar.py` siembra cada caso con
`reset(seed=semilla_base + indice_del_caso, options=...)`, semilla base
10.000 (`--semilla`), identica para todos los controladores y escenarios y
disjunta de las semillas de entrenamiento (entonces 0, 1, 2 mas el rango del
proceso, como mucho 14; desde la seccion 31.1, como mucho 9528): ningun episodio de prueba comparte realizacion de turbulencia con
uno de entrenamiento. Solo cambia la evaluacion; los modelos entrenados no
se tocan. La cadena es `MROCFixedWingEnv.reset -> FixedWingAircraft.seed ->
PyFly.seed -> Wind.seed -> DrydenGustModel.seed`. Cada fila del CSV lleva la
columna `semilla_eval`. Registrado como desviacion declarada de [C-eval] en
`REFERENCIAS_PROTOCOLO.md` §5.

Verificacion (23 sep 2026). Con el script corregido, dos corridas del
PID sobre los cinco primeros casos de `mroc_severo` dan CSV identicos en las
24 columnas numericas (caso 0: 318 pasos, variacion 0.457; caso 1: 263 y
0.422; caso 2: 237 y 0.743; caso 3: 210 y 0.711; caso 4: 226 y 0.625). Dos
entornos distintos (configuracion PID y configuracion PPO) reseteados con la
misma semilla y el mismo caso producen las mismas cinco primeras muestras de
Dryden, y semillas distintas, muestras distintas. La misma comprobacion
destapo que el viento medio salia 0 en `mroc_severo`: seccion 14.

Resuelto. Los `datos/eval_*_casos.csv` y
`datos/analisis_contrastes.csv` de entonces se generaron sin semilla, y las
tablas de las secciones 7, 9, 10 y 11 corresponden a esa evaluacion. Esos
archivos estan en `datos/archivo_2026-09-23/` (el analisis nuevo escribe
`analisis_principal.csv` y `analisis_secundario.csv`). Hasta el 24 sep 2026
el plan era rehacer la evaluacion de los 19 controladores (PID, 9 agentes de
la matriz, 9 del estudio del curriculo) sobre los 7 escenarios, unos
11 minutos por controlador, y volver a correr `mroc/analisis_resultados.py`;
se sustituyo por reentrenar la matriz completa con 10 semillas
(`REFERENCIAS_PROTOCOLO.md` §9). La evaluacion definitiva de los 61
controladores usa la semilla 10000 + caso (seccion 31).

---

## 14. El viento medio no se aplicaba en la evaluacion (23 de septiembre de 2026)

Hallazgo. Los 100 casos de [C-test] (`test_set_wind_none_step20-20-3.npy`)
incluyen `wind_n`, `wind_e` y `wind_d` en su `state`, los tres a 0.0 en los
100 casos. `PyFly.reset(state)` toma el viento del estado si esta presente
(`pyfly.py`, bloque `wind_init` del `reset`) y `Wind.reset(value=[0, 0, 0])`
lo fija como componente estacionaria sin consultar `mag_min` / `mag_max`.
Resultado: en los siete escenarios la evaluacion corrio con viento medio
0 m/s; solo actuaban la turbulencia de Dryden (W_20 del escenario) y la
densidad. En entrenamiento el reset usa el muestreador del entorno (sin
`state`), y ahi el viento medio si se aplicaba.

Comprobado en el entorno en marcha, caso 0 de `mroc_severo`, semilla 10.000:

| Reset | `\|steady\|` (m/s) |
|---|---|
| con el `state` del test set (como hacia `mroc/evaluar.py`) | 0.000 |
| sin `state` (muestreador, como en entrenamiento) | 7.570 |
| con el `state` del test set sin las tres claves `wind_*` | 7.570; reproducible con la semilla e identico entre el entorno PID y el PPO |

Como lo hizo el paper. El repositorio trae cuatro conjuntos de prueba,
uno por condicion (`examples/test_sets/test_set_wind_{none,light,moderate,severe}_step20-20-3.npy`),
con el viento medio ya escrito en el `state` de cada caso: `|w|` = 0 / 7 /
15 / 23 m/s exactos, orientacion aleatoria en 3D (`wind_d` medio 0.92 /
1.92 / 3.16 m/s). Los 100 casos base (estado sin viento y objetivo) son
distintos en cada conjunto: 0 de 100 coinciden entre `none` y cualquiera
de los otros tres. [P] no evaluo las cuatro condiciones sobre los mismos 100
casos, y su propio texto lo dice en §IV.D: *"For each wind setting, 100 sets
of initial conditions and target setpoints are generated"* (comprobado el 23 sep 2026 en la
version publicada). Los conjuntos `light`, `moderate` y
`severe` traen ademas el ruido de Dryden de cada caso (`turbulence_noise`,
4 x 1500; seccion 13), anadido el 23-04-2020 (commit `cd691e1`), despues del
paper, en el mismo commit que los resultados crudos por caso: eso explica que
esos resultados no coincidan con la Tabla III publicada.
`REFERENCIAS_PROTOCOLO.md` solo registraba `wind_none` como [C-test].

Consecuencias para lo ya reportado.

1. Las tablas de las secciones 7, 9, 10 y 11 describen escenarios "con
   viento medio de modulo fijo y orientacion aleatoria por reset" que en la
   evaluacion no lo tuvieron: los siete escenarios se distinguieron solo por
   W_20 y rho. La fila "Viento medio en evaluacion" de
   `REFERENCIAS_PROTOCOLO.md` §7 era incorrecta para las evaluaciones
   realizadas hasta entonces.
2. Los agentes light y MROC entrenaron con viento medio y se evaluaron sin
   el: un desajuste entre dominio de entrenamiento y de prueba que los
   documentos no declaran y que puede contribuir a que rindan por debajo del
   generalista.
3. La comparacion con la Tabla III de [P] en light y moderate se hizo sin
   los 7 y 15 m/s que [P] si tenia. Sigue en pie la del caso sin turbulencia.

Ademas. El repositorio trae los resultados crudos por caso de la
evaluacion de los autores
(`examples/evaluations/eval_res_{PID,RL_MLP,RL_CNN}_{none,light,moderate,severe}.npy`,
100 casos cada uno, mismas metricas que [C-eval]). No coinciden con la Tabla
III publicada (PID none 100% frente a 98; PID moderate 93 frente a 87;
RL_CNN severe 97 frente a 92), asi que son de otra corrida, pero incluyen
una politica MLP (`RL_MLP`: exito 100 / 100 / 97 / 91%; variacion de
control 0.409 / 0.851 / 1.278 / 1.698 s⁻¹ en none / light / moderate /
severe, sobre los episodios con exito, como [C-eval]), el punto de referencia natural para la desviacion MLP de este
trabajo. No estaban catalogados en `REFERENCIAS_PROTOCOLO.md`.

Decision (23 sep 2026; aplicada en la seccion 18). Quitar las claves
`wind_*` del `state` al hacer reset, de modo que se aplique el modulo del
escenario con orientacion aleatoria sembrada por caso (seccion 13). Mantiene
los mismos 100 casos en todos los escenarios y controladores, que es lo que
sostiene las tres familias de contrastes, y cumple la descripcion textual de
[P] §IV.D. Es una desviacion declarada respecto a [C-eval], que usa casos
base distintos por condicion. Descartado: usar los conjuntos por condicion
del paper para light y moderate (rompe el emparejamiento entre escenarios,
familia F3, y no existe conjunto para los modulos del MROC); mantener viento
medio 0 en evaluacion y corregir la documentacion (elimina la dimension de
viento medio que motiva los escenarios del MROC). Con cualquier eleccion
habia que rehacer las evaluaciones, ya pendientes por la seccion 13.

---

## 15. Diagnostico del hueco del PID sin turbulencia frente a [P] (23 de septiembre de 2026; corregido el 24, seccion 19)

Con los resultados crudos de los autores (seccion 14, `eval_res_PID_none.npy`)
se puede comparar caso a caso: el conjunto es el mismo, no hay viento ni
turbulencia y el PID es determinista.

- El PID de los autores acierta 100 de 100; el de este trabajo, 91 de 100
  (`datos/archivo_2026-09-23/eval_pid_casos.csv`; que la evaluacion fuera sin semilla no importa
  aqui porque en este escenario no hay aleatoriedad).
- Las 9 fallas son todas de `Va`, con alabeo y cabeceo en banda, terminadas
  por agotar los 1500 pasos, con error final de Va entre 3.1 y 4.1 m/s. Todas
  tienen objetivo de Va alto (24.2 a 30.6 m/s; media 28.0 frente a 21.3 en
  los exitos) y |dVa| de 2.8 a 3.2 m/s. De los 32 casos con objetivo >= 24.2
  m/s fallan 9.
- Las trayectorias tampoco coinciden en los casos exitosos: la variacion de
  control por caso correlaciona solo 0.31 entre ambas corridas (medias 0.291
  frente a 0.261) y el tiempo de subida en alabeo 0.65 (medias 133 frente a
  135 pasos).

Lectura: no es un umbral distinto sino una dinamica distinta, concentrada en
el lazo de velocidad a Va alta. Candidatos, ninguno verificado: version de
PyFly (0.1.2 frente a la de 2019), configuracion de `fixed-wing-gym`
posterior al paper (restricciones `Va <= 70` y `omega`, saturaciones de
actuador) o cambios en `pid_controller.py`. La comprobacion barata prevista,
evaluar el PID con `fixed-wing-gym` en el commit del paper (`131fc42`) y, si
persistia, con la version de PyFly de 2019, ya no hace falta: el hueco se
explico mas abajo ("Causa encontrada"), lo confirmo la replica de la seccion 16
y se corrigio en la 19.

Actualizacion (23 sep 2026): comparacion caso a caso con los resultados
crudos de los autores. `evaluate_model_on_set` anade las metricas en el
orden en que terminan los episodios de sus entornos paralelos, no en el
orden de los casos; solo `rewards` se indexa por caso. Simulando su bucle con
las duraciones de episodio que registran esos `rewards`, seis entornos en
paralelo reproducen el orden. Con esa reordenacion, comparado con
`datos/archivo_2026-09-23/eval_pid_casos.csv` (`sin_turbulencia`: mismos casos, sin
aleatoriedad):

| Metrica del PID | Casos identicos |
|---|---|
| exito en alabeo y en cabeceo | 100 de 100 |
| tiempo de subida en cabeceo | 93 de 100 |
| tiempo de establecimiento en cabeceo | 89 de 100 |
| tiempo de establecimiento en alabeo | 76 de 100 |
| tiempo de subida en alabeo | 61 de 93 comparables |
| exito en Va | 91 de 100 |
| tiempo de establecimiento en Va | 55 de 91 comparables |
| variacion de control | 14 de 100 |

Lectura: el entorno reproduce la respuesta en actitud del PID de los autores
en la mayoria de los casos, y la diferencia se concentra en el lazo de
velocidad, donde estan las 9 fallas. Con los conjuntos `light` y `severe`,
su viento y su ruido guardado, el Dryden original de PyFly y densidad 1.225,
varios casos reproducen hasta el cuarto decimal la variacion de control de
los autores.

Causa encontrada (23 sep 2026). Las diferencias con los resultados crudos
de los autores tienen tres causas, y ninguna es del entorno:

1. Defecto de este trabajo en `mroc/evaluar.py`. El PID recibe la
   referencia una sola vez, antes del bucle. El objetivo de Va es de clase
   `compensate` en `fixed_wing_config.json`, y el entorno lo mueve en cada
   paso segun la consigna de cabeceo (`_get_next_target`, `fixed_wing.py`
   944-976): en subida lo lleva hacia la velocidad alcanzable al 85 % de
   acelerador y en bajada lo aumenta para compensar la gravedad. [C-env]
   `__main__`, [C-eval] y `mroc/pid_baseline.py` actualizan la referencia en
   cada paso; `mroc/evaluar.py` copio la llamada fuera del bucle. Con la
   referencia actualizada, el PID acierta Va en 100 de 100 casos, los mismos
   que los autores. De aqui venian las 9 fallas de la seccion 7 y el hueco
   frente a [P]. Los agentes PPO no se ven afectados: su observacion incluye
   el objetivo actual.
2. Defecto de [C-eval]. En el primer paso de cada episodio, salvo los
   seis primeros, `evaluate_model_on_set` pasa al PID `info[i]["target"]`,
   que es el objetivo final del episodio anterior en ese entorno paralelo.
   Reproducido ese primer paso con el calendario reconstruido, coinciden caso
   por caso: exito en Va 100/100, variacion de control 97/100,
   establecimiento en alabeo 97/100 y en Va 97/100, subida en cabeceo 98/100
   y en alabeo 90/93.
3. Orden de los resultados, explicado en el parrafo anterior.

Con esto, `fixed-wing-gym` en `877e4ba` y `pyfly-fixed-wing` 0.1.2
reproducen la evaluacion de los autores de 2020 en esta condicion; no hace
falta la version 0.1.1 que exigia `cd691e1`. Entre `cd691e1` y `877e4ba`
cambian `setup.py` y el README y tambien los
README de los ejemplos, `evaluate_controller.py` (la impresion de resultados
pasa a `print_results` y cambian los argumentos de la linea de comandos, sin
cambio funcional en `evaluate_model_on_set`), la ayuda de un argumento de
`train_rl_controller.py` y dos archivos de requisitos de los ejemplos, y se
borra un conjunto de prueba sin uso, `test_set_wind_23_step20-20-3.npy`;
`fixed_wing.py` no cambia. Comprobado con el diff entre los dos commits de
`fixed-wing-gym`. Resuelto en la seccion 19: corregir
`mroc/evaluar.py` para actualizar la referencia en cada paso y rehacer todas
las evaluaciones del PID. El defecto 2 solo debe reproducirse en el modo
replica, para comparar con los resultados crudos; la evaluacion propia usa
el bucle sin el.

---

## 16. Replica exacta de la evaluacion de los autores (23 de septiembre de 2026)

Que se hizo. `mroc/replica_paper.py` reproduce `evaluate_model_on_set` de
[C-eval] sobre [C-test] y [C-test-cond]: casos, viento medio y ruido de
Dryden de cada caso; Dryden original de PyFly con el preset de cada
condicion; densidad 1.225; protocolo IV.D; y el bucle de los autores con
seis entornos en paralelo y sus dos defectos: el primer paso del PID con el
objetivo del episodio anterior (seccion 15) y la primera accion del PPO
sobre la observacion sin normalizar, porque `env_method("reset")` no pasa
por `VecNormalize`. Sobre las mismas entradas se hicieron dos pasadas mas:
con el Dryden corregido (`MROCDrydenGustModel`, W_20 de 15 / 30 / 45 kt) y
con el bucle correcto. Controladores: el PID y los seis generalistas, que
entrenaron sin viento como [P]. `scripts/replica_paper.sh` lo ejecuta todo
en 32 minutos; `mroc/analisis_replica.py` compara con [C-res] y con la
Tabla III. Salidas en `datos/replica/`.

El orden de [C-res]. Analizados por separado, los doce archivos de los
autores dan seis entornos en paralelo: el tiempo de establecimiento global de
cada exito coincide con su numero de pasos en 80 a 94 casos por archivo. No
cuadran los ultimos episodios de cada entorno, cuyo registro de recompensas
sigue creciendo despues de terminar.

PID: replica exacta en tres de las cuatro condiciones.

| Condicion | Episodios identicos a [C-res], posicion por posicion | Exito, replica / autores | Var. control, replica / autores |
|---|---|---|---|
| none | 100 de 100 | 100 / 100 | 0.291 / 0.291 |
| light | 100 de 100 | 100 / 100 | 0.475 / 0.475 |
| moderate | 100 de 100 | 93 / 93 | 0.702 / 0.702 |
| severe | 49 a 56 de 100 | 84 / 83 | 0.833 / 0.825 |

En `severe` los casos 0 a 15 son identicos. En el caso 16 el episodio de los
autores termina sin exito a los 36 pasos y el de la replica llega a 1500 sin
converger; ambos fallan. Desde ahi cambia el orden de llegada y, con el, el
objetivo equivocado que recibe cada primer paso, y la diferencia se propaga.
La causa del caso 16 queda sin determinar; la candidata es la version de
PyFly (`cd691e1` exigia 0.1.1; aqui se usa 0.1.2). La comparacion por
etiqueta de caso daba 94 a 97 en lugar de 100 por la ambiguedad de los seis
ultimos episodios de cada lista, no por la simulacion.

La Tabla III no sale de estos conjuntos. [C-res], de 2020, y la Tabla
III, de 2019, difieren. PID: exito 100 / 100 / 93 / 83 % frente a 98 / 99 /
87 / 86, y variacion de control 0.291 / 0.475 / 0.702 / 0.825 frente a
0.199 / 0.457 / 0.781 / 1.117. RL_CNN: 100 / 100 / 100 / 97 frente a 100 /
100 / 98 / 92. Lo reproducible es [C-res]; la Tabla III queda como referencia
descriptiva.

Generalistas frente a las politicas de los autores, exito global en %,
con las mismas entradas:

| Condicion | PID | RL_MLP autores | RL_CNN autores | Regla del paper, s0 / s1 / s2 | Regla progresiva, s0 / s1 / s2 |
|---|---|---|---|---|---|
| none | 100 | 100 | 100 | 95 / 65 / 89 | 86 / 76 / 50 |
| light | 100 | 100 | 100 | 98 / 64 / 88 | 87 / 79 / 60 |
| moderate | 93 | 97 | 100 | 92 / 64 / 85 | 89 / 80 / 58 |
| severe | 84 | 91 | 97 | 78 / 78 / 79 | 83 / 87 / 55 |

Ninguna realizacion propia alcanza a la MLP de los autores en ninguna
condicion; la mejor queda entre 2 y 5 puntos por debajo en cada una. Casi
todas las fallas propias son de Va. La variacion de control propia va de
0.15 a 0.59, frente a 0.41 a 1.70 de las politicas de los autores. McNemar
por caso en `datos/replica/mcnemar_generalistas.csv`.

Efecto del defecto de Dryden. Con los mismos casos, viento y ruido, y
cambiando solo el filtro, la turbulencia corregida sube la variacion de
control de todos los controladores: el PID un 13, 19 y 30 % en light,
moderate y severe; los generalistas entre 35 y 63 %, 53 y 92 % y 63 y 102 %.
El exito del PID no cambia de forma significativa, con 0 a 11 casos
discordantes. El de los generalistas depende de la semilla: cambia de forma
significativa en 5 de 18 pares, con caidas de 78 a 42 % (regla del paper s1,
severe), de 87 a 61 % (progresiva s1, severe) y de 64 a 46 % (regla del
paper s1, moderate), y subidas de 60 a 69 % y de 58 a 65 % (progresiva s2,
light y moderate). Los resultados de [C-res] se obtuvieron, por tanto, con
una turbulencia que exige menos a los actuadores que la de MIL-F-8785C.

Efecto de los defectos del bucle de [C-eval]. No cambian el exito: como
mucho 2 casos discordantes. Inflan la variacion de control, que baja al
quitarlos: PID un 17, 8, 4 y 2 %; PPO entre 17 y 31 %, 10 y 18 %, 6 y 11 %
y 3 y 9 %, en none, light, moderate y severe.

No se diagnostico el caso 16 de `severe` con PyFly 0.1.1.

## 17. Perfil de viento de la MIL-F-8785C y densidad de 929 m (23 de septiembre de 2026)

Revisando la bibliografia antes de reentrenar se leyo por primera vez la
MIL-F-8785C en su propio PDF (antes solo se habia verificado a traves de
MathWorks). Confirma todos los parametros de Dryden que usa el codigo: W_20
de 15, 30 y 45 kt (figura 9, p. 52), sigma_w = 0.1 W_20 (3.7.3.4, p. 53) y
las escalas e intensidades de baja altitud (figuras 10 y 11, pp. 55-56).

Tambien define, en 3.7.3.2 (p. 51), su propio perfil de viento medio:
u(h) = u20 ln(h/z0) / ln(20/z0), con z0 = 0.15 ft en las fases de vuelo de
categoria C (despegue, aproximacion y aterrizaje) y 2.0 ft en las demas. El
codigo pasaba el viento METAR de 10 m a 20 ft con la ley de potencia 1/7 de
Peterson y Hennessey (1978), un articulo sobre potencia eolica extrapolada
hacia arriba. [P] no convierte alturas: fija W_20 directamente
(`pyfly/dryden.py`, lineas 66-72), asi que la eleccion es propia en
cualquier caso. [P] no menciona la altitud (FORMULARIO.md D17); en
su codigo de 2019 el Dryden usaba h = 100 m, el valor por defecto de PyFly;
con PyFly 0.1.2 el defecto de la seccion 1.1 la deja en 2.1 m; y la altitud
inicial del avion se sortea entre 20 y 100 m (`pyfly_config.json` lineas
82-84). La eleccion sigue siendo propia.

Decision (23 de septiembre de 2026): perfil de la MIL-F-8785C, categoria
C. Es la misma norma que [P] usa para Dryden (su referencia [45]) y la
categoria C corresponde a la trayectoria de despegue y aproximacion, que es
donde se declara la cizalladura WS R07. Factor 10 m -> 20 ft: 0.908 (con la
ley 1/7 era 0.932).

Cambios:

- `w20_from_metar_wind` (`mroc/dryden_mroc.py`) y `w20_desde_superficie`
  (`mroc/metar_mroc.py`, `mroc/analisis_mroc.py`) usan el perfil
  logaritmico con `Z0_CATEGORIA_C_M = 0.15 * 0.3048`.
- `datos/percentiles.csv` regenerado con
  `python -m mroc.analisis_mroc --csv MROC.csv`. Solo cambia la columna
  `W_20_equivalente_media`; `cobertura_por_anio.csv`, `eventos_ws.csv`,
  `sensibilidad_rumbo.csv` y `viento_procesado.csv` salen identicos byte a
  byte.
- `ESCENARIOS` en `mroc/dryden_mroc.py`: W_20 de `mroc_tipico`, `mroc_severo`
  y `mroc_extremo` pasa de 7.6 / 13.7 / 25.9 kt a 7.5 / 13.4 / 25.2 kt.
  El viento medio no cambia (sale del sostenido de superficie en m/s).
- `RHO_MROC` en `mroc/escenarios.py` pasa de 1.0511 a 1.0501, el valor
  de la elevacion de 929 m (seccion 4). La desviacion se habia aceptado solo
  para no invalidar los agentes ya entrenados; al decidir reentrenar deja de
  tener sentido. Ademas, `escenarios.py` ya escribia "elevacion 929 m" en las
  notas, y regenerar los JSON sin corregir `rho` habria dejado la nota y el
  valor en contradiccion.
- `scenarios/*.json` regenerados con
  `python -m mroc.escenarios --salida scenarios/ --celda-control`: cambian
  `mroc_tipico`, `mroc_severo`, `mroc_extremo` y `control_densidad`.
- `tests/verificar.py`: el valor esperado de W_20 para un METAR de 20 kt
  pasa de 18.635 a 18.163 kt. `python -m tests.verificar --csv MROC.csv`:
  37/37 comprobaciones pasan.

Los agentes entrenados antes de este cambio usan los valores anteriores. Las
tablas historicas de este documento (secciones 1.3, 5 y 9) conservan esos
valores porque describen lo que se ejecuto entonces.

### 17.1 Eventos WS limitados a 2012-2025 (misma fecha)

Las estadisticas de eventos WS incluian 22 reportes de 2026, aunque OE1 y el
resto del analisis usan 2012-2025: `percentiles()` aplicaba la ventana al
viento general pero no a los eventos, y `eventos_ws.csv` tampoco se filtraba.
Asi, `mroc_tipico` salia de 2012-2025 y `mroc_severo` y `mroc_extremo` de
2015-2026. Decision: una sola ventana, 2012-2025. Motivos: 2026 es un
ano incompleto (datos descargados el 9 de septiembre de 2026, con la
temporada de cizalladura pero sin el resto del ano), una ventana de anos
completos se reproduce igual se descarguen los datos cuando se descarguen, y
es la que declara OE1.

- `percentiles()` y la escritura de `eventos_ws.csv` en
  `mroc/analisis_mroc.py` filtran los eventos por la ventana.
- `datos/eventos_ws.csv` pasa de 321 a 299 reportes (255 `WS R07`,
  39 `WS RWY07`, 4 `WS R07 TEMPO`, 1 `WS RWY 07`) y `datos/percentiles.csv`
  se regenera; los demas archivos de `datos/` no cambian.
- `mroc_severo`: sostenido medio 14.71 -> 14.57 kt, W_20 13.4 -> 13.2 kt,
  viento medio 7.57 -> 7.49 m/s. `mroc_extremo`: racha media 27.76 ->
  27.55 kt, W_20 25.2 -> 25.0 kt, viento medio 14.28 -> 14.17 m/s.
- `tests/verificar.py` espera 299 eventos en 2012-2025. 37/37 pasan.

## 18. Viento medio horizontal en entrenamiento y evaluacion (23 de septiembre de 2026)

El viento medio de los agentes light y MROC no era horizontal. El
`Wind.reset` de PyFly 0.1.2 (lineas 678-684) sortea `w_n` y `w_e` y deja
`w_d = sqrt(M^2 - w_n^2 - w_e^2)`, que nunca es negativo. Simulado con el
mismo sorteo, el 62 % del modulo va hacia abajo de media, y en dos de cada
tres episodios mas de la mitad: 4.3 m/s de corriente descendente con 7 m/s
de viento (`generico_light`), 4.6 m/s en `mroc_severo` y 8.7 m/s en
`mroc_extremo`. El 17 de septiembre se adopto ese sorteo para cumplir la
"randomized orientation" de [P] §IV.D; en la seccion 6.3 se leyeron las
lineas 678-683 y no la 684, y `escenarios.py` lo describia como "orientacion
horizontal". [P] no ejecuto ese camino: entrena sin viento y sus casos de
prueba traen el viento en el estado.

Los casos con viento de [C-test-cond] (300, modulo exacto de 7, 15 y 23 m/s)
son casi horizontales: 98.9 % del modulo en horizontal de media, inclinacion
hacia abajo de 8 grados de media y 14 como maximo. Pero todos apuntan al
noreste (direccion entre 0 y 90 grados) y el avion arranca con guinada entre
-60 y 60 grados, asi que respecto al morro el viento nunca llega de frente
(en `light`: 65 / 11 / 0 / 24 casos por cuadrante relativo). El paper no lo
describe y el generador de esos casos no esta en el repositorio.

Decision (23 de septiembre de 2026): viento medio horizontal, modulo del
escenario y direccion uniforme en [0, 360) grados, igual en entrenamiento y
evaluacion. Motivos: los METAR solo miden viento horizontal; "randomized
orientation" no restringe la direccion; en la aproximacion a la pista 07 el
alisio llega de frente, caso que los conjuntos del paper no prueban; y se
elimina el desajuste de entrenar con viento y evaluar sin el (seccion 14).
La comparacion directa con [P] se mantiene en la replica (seccion 16), que
usa sus casos tal cual.

Cambios:

- `MROCFixedWingEnv._viento_medio_horizontal` (`mroc/env.py`) envuelve
  `Wind.reset`: si el estado no trae viento, sortea
  `[M cos(r), M sin(r), 0]` con `r` uniforme en [0, 2 pi) usando
  `Wind.np_random`, el generador sembrado de PyFly. Un viento explicito en el
  estado se respeta (modo replica).
- `mroc/evaluar.py` quita `wind_n/e/d` del estado de cada caso
  (`_estado_del_caso`), de modo que se aplica el viento del escenario con la
  direccion que fija la semilla del caso, como se decidio en la seccion 14.
- Comprobado: modulo 7.49 m/s exacto y `w_d = 0`; direcciones uniformes con
  2.000 semillas (chi cuadrado sobre 8 sectores, p = 0.22) y en un
  entrenamiento sin resembrar (p = 0.32); la misma semilla da el mismo viento.
  En los 100 casos de evaluacion salen 35 / 23 / 17 / 25 por cuadrante,
  variacion normal del azar con n = 100.
- `tests/verificar.py`: cuatro comprobaciones nuevas; 41/41 pasan. Prueba de
  entrenamiento de 30.000 pasos en `mroc_severo`: 978 pasos/s, sin errores.

Los agentes light y MROC entrenados antes de este cambio lo hicieron con la
corriente descendente. Hasta el 24 sep 2026 se preveia reentrenar solo esos
12 agentes, porque los seis generalistas entrenan sin viento; se sustituyo
por reentrenar todos los tipos, generalistas incluidos, con 10 semillas por
tipo (60 agentes; `REFERENCIAS_PROTOCOLO.md` §9). Los 18 anteriores estan en
`modelos/archivo_2026-09-23/`.

## 19. Referencia del PID actualizada en cada paso y commit en cada modelo (24 de septiembre de 2026)

Correccion pendiente de la seccion 15. `evaluar_pid` (`mroc/evaluar.py`)
fijaba la referencia del PID una sola vez al empezar el episodio, pero el
objetivo de Va es de clase `compensate` y el entorno lo mueve durante el
episodio. [C-env] `__main__` (`fixed_wing.py`, linea 1294) y [C-eval]
(`evaluate_controller.py`, lineas 146-149) la actualizan en cada paso. Ahora
`pid.set_reference(...)` va dentro del bucle, antes de cada accion. El
defecto 2 de la seccion 15 (primer paso con el objetivo del episodio
anterior) solo se reproduce en `mroc/replica_paper.py`; la evaluacion propia
usa el bucle correcto. PPO no cambia: el objetivo esta en su observacion.

Comprobacion, PID en `sin_turbulencia` (100 casos, semilla por caso):

| | Exito roll | pitch | Va | todos | Variacion de control (s⁻¹) |
|---|---|---|---|---|---|
| Antes (referencia fija) | 100 | 100 | 91 | 91 | 0.281 |
| Ahora (referencia en cada paso) | 100 | 100 | 100 | 100 | 0.241 |

Coincide con el 100 % de [C-res] en esta condicion. Los resultados anteriores
del PID estan archivados en `datos/archivo_2026-09-23/`; se rehacen en la
evaluacion de cada tanda (`scripts/evaluar_tanda.sh`).

Ademas, `mroc/entrenar_ppo.py` guarda en `protocolo.json` el commit de git
con el que se entrena cada modelo y si habia cambios sin guardar en archivos
versionados (`version_del_codigo`), para ligar cada agente al codigo exacto
que lo produjo.

## 20. Velocidad nominal de los filtros de Dryden: 18 m/s (24 de septiembre de 2026)

`MROCFixedWingEnv` construia el Dryden con `nominal_airspeed_mps=25.0`,
el valor por defecto de `pyfly.dryden.DrydenGustModel` (`V_a=25`). PyFly no
documenta de donde sale; no esta en la MIL-F-8785C (el bloque de MathWorks
usa la velocidad real en cada instante) ni en Beard y McLain (2012, sec. 4.4,
p. 55), que implementan los filtros "assuming a constant nominal airspeed
Va0" y usan 10 m/s en sus ejercicios (pp. 93, 118 y 143, fuera de la sec.
4.4). El codigo de [P] nunca pasa la velocidad: por
el defecto de la seccion 1.1 construye el Dryden con `dt = 2000`, `b = 0.01`
y `h = 2.1` (la envergadura), y `V_a` se queda en 25 por omision. [P] §IV.D
da 18 m/s como velocidad nominal del X8; sus episodios van de 12 a 30 m/s
(Tabla I) [en el codigo, que es lo que se entrena, 10-23.7 m/s de Va inicial
y 15-28 de objetivo: seccion 24].

La velocidad no cambia la intensidad de la turbulencia (la varianza de cada
filtro es sigma^2), sino su escala temporal, `L / V_a`. A 100 m de altura
(`L_u = L_v = 262.8 m`, `L_w = 100 m`):

| | 25 m/s | 18 m/s |
|---|---|---|
| Rafaga longitudinal, `L_u / V_a` | 10.5 s | 14.6 s |
| Rafaga vertical, `L_w / V_a` | 4.0 s | 5.6 s |

Decision (24 de septiembre de 2026): 18 m/s, la velocidad nominal que da
[P] para el X8, siguiendo la practica de Beard y McLain. Descartado:
conservar 25 por fidelidad (no se sostiene: la turbulencia de [P] ya estaba
mal construida y este trabajo ya corrige `dt`, `b` y `h`). No cuesta
entrenamiento extra: todos los agentes que entrenan con turbulencia se
reentrenan y los generalistas entrenan sin ella. Cualquier valor fijo es una
aproximacion, porque la velocidad varia entre episodios; se declara.

Cambios: `nominal_airspeed_mps=18.0` en `mroc/env.py` (guardado tambien en
el atributo `nominal_airspeed_mps`); `mroc/replica_paper.py` pasa 25
explicitamente para que `datos/replica/` se siga reproduciendo;
`tests/verificar.py` comprueba que los filtros inyectados son los de 18 m/s
y no los de 25 (42/42 pasan). Prueba de entrenamiento de 30.000 pasos en
`mroc_severo`: 1.015 pasos/s, sin errores.

Tambien se declara en `REFERENCIAS_PROTOCOLO.md` el nivel de significacion
alfa = 0.05 como convencion, que no tenia fila propia.

## 21. Plan de analisis registrado y preparacion del reentrenamiento (24 de septiembre de 2026)

Plan registrado. El plan estadistico se escribio en
`REFERENCIAS_PROTOCOLO.md` §9 y se registro el 24 sep 2026 a las 00:58,
antes de entrenar ningun agente nuevo, sin ver resultados. 10 semillas por tipo de agente; criterio principal, el
exito; "iguala" = no inferioridad con margen de 5 puntos sobre el limite
inferior del intervalo al 90 % (Walker y Nowacki, 2011); unidad principal, la
semilla, con pruebas t (Colas et al., 2018); McNemar mid-p por semilla como
analisis secundario (Fagerland et al., 2013; su formula reproduce los valores
de su tabla 6; la suite comprueba dos, 0.0391 y 0.0347).

Archivo. Los modelos y resultados de la matriz de 3 semillas pasaron a
`modelos/archivo_2026-09-23/` (43 elementos) y
`datos/archivo_2026-09-23/` (49 archivos, movidos el 24 sep
2026 a las 00:59). Son anteriores a las correcciones de las secciones 13 a 20 y no
son comparables con los nuevos; las tablas historicas de este documento se
refieren a ellos.

Codigo del analisis. `mroc/analisis_resultados.py` implementa el plan:
analisis principal con la semilla como unidad (F1 no inferioridad y
superioridad en la misma familia de Holm, F2 Welch, F3 t pareada), secundario
por semilla con los casos como unidad (McNemar mid-p, Wilcoxon y Cliff solo
para la variacion de control, bootstrap de percentiles con 10.000 remuestreos
y semilla fija por contraste), Holm por (analisis, familia, criterio), tabla
descriptiva y resumen por semillas. `tests/verificar.py` bloque 8 lo
comprueba: mid-p frente a la tabla 6 de Fagerland, pruebas t y Welch frente a
scipy, limite del intervalo al 90 %, convencion de desviacion cero, y un caso
extremo a extremo con datos inventados de resultado conocido.

Evaluacion. `mroc/evaluar.py` fija torch a un hilo al evaluar PPO: se
lanza un proceso por agente, asi no se estorban y el resultado no depende del
numero de hilos de la maquina.

Scripts. `scripts/lote_reentrenamiento.sh` (tanda de entrenamiento; no
arranca con cambios sin commit y guarda en `modelos/COMMIT_ENTRENAMIENTO` el
commit de la primera tanda; las siguientes no arrancan si el codigo de
entrenamiento o los escenarios cambiaron desde entonces),
`scripts/evaluar_tanda.sh`, `scripts/tanda.sh` (las dos cosas seguidas) y
`scripts/medir_paralelo.sh`. `python -m mroc.progreso` muestra el estado de
cada agente.

Cuantos entrenamientos a la vez (`scripts/medir_paralelo.sh`, 60.000 pasos
por agente, i9-13900 con 32 hilos):

| Entrenamientos a la vez | Pasos | Segundos | Pasos/s en total | Frente a 6 |
|---|---|---|---|---|
| 6 | 368.640 | 118.7 | 3.107 | -- |
| 9 | 552.960 | 163.3 | 3.387 | +9 % |
| 12 | 737.280 | 209.5 | 3.519 | +13 % |
| 16 | 983.040 | 276.5 | 3.555 | +14 % |

A partir de 12 apenas mejora: 16 de los 24 nucleos del i9-13900 son de
eficiencia y los 8 de rendimiento comparten dos hilos cada uno. Una tanda de
18 agentes (3 semillas) son unos 36 millones de pasos: con 9 a la vez, dos
oleadas iguales, unas 3 h, lo mismo que con 12 y con menos memoria. Se fija
`PARALELO=9` por defecto. Diez semillas son tres tandas de 3 semillas y una de
1 (6 agentes, alrededor de 1 h): unas 10 h de entrenamiento en total. El
tiempo de evaluacion se midio en la primera tanda (seccion 41). [Con 5M pasos por agente,
decididos el 24 sep: unas 7,4 h por tanda de 18 y unas 25 h en total (unas
26 h con la observacion de 5 pasos, seccion 26);
`REFERENCIAS_PROTOCOLO.md` §4.]

Prueba del analisis con datos reales. Ejecutado sobre los resultados
archivados solo para comprobar que lee sus formatos (no son resultados del
trabajo): 6 s. Los 53 tests pasan.

Techo de 40 kt. En la ventana 2012-2025, 34 reportes pasan del techo (36 si
se incluye 2026; `mroc/analisis_mroc.py`).

GPU (24 de septiembre de 2026). La maquina tiene una RTX 4090, pero el
entrenamiento se queda en CPU. En un entrenamiento de 110.592 pasos en
`mroc_severo` (`collect_rollouts` frente a `PPO.train`), el 85 % del tiempo es
la simulacion (PyFly, fisica en Python, solo CPU) y el 15 % la actualizacion
de la red. Aunque la GPU hiciera instantanea la actualizacion, el entrenamiento
iria como mucho un 18 % mas rapido, y con una MLP de 64 x 64 y minilotes de 64
la transferencia CPU-GPU se come esa ganancia. Stable-Baselines3 lo advierte
en su codigo (`common/on_policy_algorithm.py`, lineas 150-158): con
`MlpPolicy`, PPO *"is primarily intended to run on the CPU"* y en GPU *"the
GPU utilization will be poor and the training might take longer than on
CPU"*. Ademas, torch para CPU mantiene el experimento reproducible en
cualquier maquina, sin GPU ni la pila CUDA.

Entorno de Docker y `setup.sh` (24 de septiembre de 2026; resuelto el mismo dia, seccion 22). Los
dos instalaban `requirements.txt` con Python 3.11, pero el entorno con que se
entrena y se analiza es Python 3.14.7 con `requirements.lock.txt`: NumPy 2.5.3
frente a 2.3.5, SciPy 1.18.1 frente a 1.16.3, pandas 3.0.5 frente a 2.3.3 y
statsmodels 0.15.0 frente a 0.14.6. Quien reprodujera el trabajo con
cualquiera de los dos metodos usaria un software distinto del que genero los
datos. Quedaba pendiente pasar los dos a Python 3.14 y al lock, y reejecutar
`tests.verificar` dentro de la imagen.


---

## 22. Entorno reproducible: `setup.sh` y Docker instalan el lock (24 de septiembre de 2026)

Docker se retiro el mismo dia, y la comparacion de `pip freeze` con el lock
paso a `scripts/comprobar_entorno.py` (seccion 23).

Resuelve lo pendiente de las secciones 2.2 y 21: quien reprodujera el trabajo
con `setup.sh` o con Docker usaba Python 3.11 y los pines viejos de
`requirements.txt`, no el software que genero los datos.

Cambios.

- `scripts/instalar_lock.sh`, comun a `setup.sh` y al `Dockerfile`, instala
  `requirements.lock.txt` tal cual: pip 26.2.1 (el del venv verificado; `pip
  freeze` no se lista a si mismo), torch 2.14.0+cpu desde el indice de CPU de
  PyTorch (esa version no esta en PyPI), el resto del lock desde PyPI con
  `--no-deps`, y `fixed-wing-gym` clonado en el commit que registra el lock,
  con el parche de Gymnasium y sin dependencias. La linea `-e git+...` del
  lock no se instala directamente: daria el repositorio sin el parche y, con
  sus dependencias, el gym clasico. Al final compara `pip freeze` con el lock
  y falla si difieren.
- `setup.sh`: Python 3.14 (antes 3.11) y el script de arriba. Ya no termina
  con `pip freeze > requirements.lock.txt`, que sobrescribia el lock, archivo
  que vigila `scripts/lote_reentrenamiento.sh`.
- `Dockerfile`: `python:3.14.7-slim-trixie` fijada por digest
  (`sha256:caaf356f40667c496d405780745b9ac25771c189a51dfcc42430d531ea09f8a2`;
  Docker Hub, `library/python`, etiqueta actualizada el 19 sep 2026) en lugar
  de `python:3.11-slim`, y el script de arriba en lugar de `requirements.txt`.
  Se quita `pip install --upgrade pip setuptools wheel`: instalaba `wheel`,
  que no esta en el lock, y un setuptools distinto del 78.1.0 del lock.
- `requirements.txt`: las dependencias directas pasan a las versiones del lock
  (numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, requests 2.34.2, statsmodels
  0.15.0) y se anaden gymnasium 1.3.0, torch 2.14.0 y matplotlib 3.11.2, que
  el codigo importa directamente. numpy 2.5.3 y scipy 1.18.1 exigen Python
  >= 3.12 (`Requires-Python` de sus metadatos): con los pines nuevos, la
  imagen de 3.11 ya no se habria podido construir. El venv verificado
  satisface todos los pines (`pip install --dry-run -r requirements.txt` no
  instala nada). `torch==2.14.0` admite `2.14.0+cpu` porque un pin sin
  etiqueta local ignora la del candidato (PEP 440, "Version matching").
- `.dockerignore`: tambien `.venv-dev/` y `.ruff_cache/`.

Comprobado.

| Prueba | Resultado |
|---|---|
| `setup.sh` en una copia limpia del repositorio (Python 3.14.7 de Arch) | "Entorno identico a requirements.lock.txt"; smoke test correcto; `tests.verificar --csv`: 53/53 |
| `docker build -t tfm-mroc .` | Correcto; imagen de 3.09 GB; el script confirma dentro que `pip freeze` es identico al lock |
| `docker run --rm tfm-mroc` (smoke test) | Python 3.14.7, numpy 2.5.3, scipy 1.18.1, gymnasium 1.3.0, SB3 2.9.0, torch 2.14.0+cpu: "Montaje correcto" |
| `docker run --rm -v /ruta/a/MROC.csv:/datos/MROC.csv:ro tfm-mroc python -m tests.verificar --csv /datos/MROC.csv` | 53/53 |

Limitaciones. El lock es para Linux x86_64 y CPython 3.14; en otra
arquitectura o sistema operativo pueden faltar ruedas. El Python de
`setup.sh` es el de la distribucion y el de la imagen el oficial de Docker:
misma version, distinta compilacion.

---

## 23. Sin Docker: instalacion automatica o manual, comprobacion del entorno y descarga del `MROC.csv` (24 de septiembre de 2026)

Por que. Para comprobar que el trabajo se puede reproducir se siguieron al
pie de la letra las instrucciones de instalacion de entonces en dos clones
nuevos del repositorio (24 sep 2026, 10:35), con el `MROC.csv` del TFM.
Resultados:

- `setup.sh`: correcto. `tests.verificar` da 47/47 sin CSV y 53/53 con
  el. `analisis_mroc` regenera identicos los CSV versionados (`git status`
  limpio), y lo mismo `densidad.csv` y los 7 `scenarios/*.json`.
- Docker (`--no-cache`): el build, el smoke test y los 53/53 pasan, pero
  no se podia entrenar. Los procesos de `SubprocVecEnv` fallaban al
  importar numpy, con una cadena que acaba en `cv2/typing/__init__.py`:
  `ImportError: libxcb.so.1`. A la imagen slim le faltan 8 bibliotecas del
  sistema que pide opencv-python 5.0.0.93, que llega con
  `stable-baselines3[extra]` (`ldd`: `libGL`, `libglib-2.0`,
  `libgthread-2.0`, `libSM`, `libICE`, `libX11`, `libXext`, `libxcb`). La
  suite no lanza entornos en paralelo y no lo detectaba. Con 7 paquetes de
  Debian (`libgl1 libglib2.0-0t64 libsm6 libice6 libx11-6 libxext6
  libxcb1`) la imagen entrenaba.
- Descarga del `MROC.csv`: `python -m mroc.metar_mroc` no producia el
  `MROC.csv` que leen `analisis_mroc` y `densidad_mroc`. Pedia 6 columnas por
  bloques de 5 anos, las guardaba en `mroc_metar_crudo.csv` y repetia, con
  otro control de calidad, un analisis propio del viento que no usaba nadie.
  Una sola peticion a IEM con todas las columnas (`data=all`, 1955-01-01 a
  2026-09-10) devuelve un archivo identico byte a byte al del TFM (sha256
  `460f0027...8540`, 385.009 reportes).
- Determinismo: un entrenamiento corto (`mroc_severo`, semilla 0, perfil
  sb3, 24.576 pasos, 2 actualizaciones de PPO), dos veces en el venv con
  distinta carga en la maquina y una en la imagen de Debian 13 arreglada. Los
  13 tensores de la politica, las estadisticas de VecNormalize (`obs_rms` y
  `ret_rms`) y `curriculo.json` salen identicos bit a bit;
  `entrenamiento.csv` solo difiere en la columna del tiempo transcurrido.

Lo que hace reproducible el trabajo es el lock, y la prueba muestra que el
sistema operativo no cambia los resultados. Docker solo le servia a quien no
tuviera Python 3.14, y en esta prueba figuraba como
verificado pero no entrenaba. Por eso se retiro Docker y quedan la
instalacion automatica, la manual y un script que comprueba el entorno.

Cambios.

- Se retiran `Dockerfile` y `.dockerignore`, y se borraron las imagenes
  locales y la cache de build (9,4 GB).
- `scripts/comprobar_entorno.py` (nuevo, solo biblioteca estandar)
  comprueba:
  - Python 3.14 (aviso si no es 3.14.7) y pip 26.2.1;
  - los 56 paquetes del lock, cada uno en su version y ninguno mas, con
    torch `+cpu`;
  - fixed-wing-gym: editable desde `./fixed-wing-gym`, en el commit del lock
    y con el archivo parcheado igual al original mas las tres sustituciones
    del parche (se aplican en Python sobre `git show HEAD:...` y se
    comparan);
  - `pip check`, en el que solo deben faltar `future`, `gym` y `pyglet`;
  - las 11 bibliotecas del sistema que enlazan los binarios de los wheels:
    la lista sale de `readelf -d` sobre `site-packages`, sin el nucleo de
    glibc, y los paquetes que las traen, de `pacman -Qo` en Arch y `dpkg -S`
    en Debian 13.

  Sustituye a la comparacion linea a linea de `pip freeze` con el lock de
  `scripts/instalar_lock.sh`, que fallaba con el fork de respaldo de
  fixed-wing-gym (otra URL en la linea `-e`). torch trae su propio
  `libgomp`: el `libgomp1` que instalaba el `Dockerfile` no hacia falta.
- `scripts/reproducir.sh` (nuevo): el recorrido entero desde un clon. Hace
  `setup.sh`, descarga el `MROC.csv` si no esta, lo comprueba con
  `sha256sum -c`, regenera el analisis, la densidad y los escenarios con
  `git diff --exit-code`, y pasa `tests.verificar --csv`. Con `--entrenar`
  anade las cuatro tandas de `scripts/tanda.sh` y `mroc.analisis_resultados`.
- `REPRODUCIR.md` (nuevo): los mismos pasos a mano, del clon al analisis
  estadistico, con los requisitos (incluidas las bibliotecas del sistema, con
  sus paquetes de Arch y de Debian) y como parar un lote desacoplado.
- `mroc/metar_mroc.py`: solo descarga. Hace una peticion con `data=all` y los
  parametros que reproducen el archivo, escribe los bytes tal cual los sirve
  IEM y compara el sha256 con `datos/MROC.csv.sha256` (nuevo, formato de
  `sha256sum`). Se quita el analisis duplicado. `RUMBO_VERDADERO_PISTA_07`
  y `ALTURA_ANEMOMETRO_M` quedan solo en `analisis_mroc.py`, el que genera
  los CSV versionados.
- `pyproject.toml`: `target-version` de ruff pasa de `py311` (la imagen de
  Docker usaba 3.11) a `py314`, el unico Python del entorno. Siguen sin
  avisos ruff y interrogate (100 %).

Comprobado, desde clones nuevos con este cambio:

| Prueba | Resultado |
|---|---|
| `scripts/reproducir.sh` | Exit 0 en 2 min 7 s, con la cache de pip de la maquina. `comprobar_entorno` 12/12; `metar_mroc` descarga un `MROC.csv` identico (sha256 `460f0027...`); `git diff` sin diferencias tras regenerar; `tests.verificar` 53/53 |
| Los 22 comandos de `REPRODUCIR.md` §2-6, extraidos del documento y ejecutados en orden con `bash -e` | Exit 0 en 3 min 40 s: parche con `1 file changed, 3 insertions(+), 3 deletions(-)`; 12/12; `metar_mroc` y `curl` dan el `MROC.csv` del TFM (`sha256sum -c`: OK); `git status` vacio; 53/53 |
| `scripts/reproducir.sh --entrenar` | Tras los pasos anteriores arranca la tanda de las semillas 0 1 2: 9 agentes a la vez, con 2M pasos, perfil sb3 y las dos reglas, y el commit en `modelos/COMMIT_ENTRENAMIENTO`. Parado a los pocos segundos. Al relanzarlo, los agentes interrumpidos pasan a `modelos/incompletos/` |
| `kill -- -$(pgrep -x -f 'bash scripts/reproducir.sh --entrenar')` y lo mismo con `tanda.sh 0 1 2` | Paran el script y todos sus procesos. `pgrep -x` exige que la linea de comandos coincida entera, asi que no encuentra el shell desde el que se lanzo |
| `comprobar_entorno.py` en el venv del trabajo | 12/12 |
| Y con fallos provocados: `six` en otra version, `tomli` de mas, el parche deshecho, el parche con una linea extra, la imagen Debian sin las bibliotecas de opencv | Falla la comprobacion que toca en cada caso. Sin las bibliotecas, lista las 8 que faltan y el comando para instalarlas en Arch y en Debian; con los 7 paquetes, 12/12 |
| `mroc.evaluar` (PID y PPO) con el modelo corto, 3 casos | Correcto: la forma de los comandos de `REPRODUCIR.md` §8 |

Limitaciones.

- El determinismo se comprobo con un entrenamiento de 24.576 pasos, no de
  2M, y solo en la CPU de esta maquina (i9-13900).
- Los 60 agentes, su evaluacion completa y `analisis_resultados` con
  resultados reales no se ejecutaron: es el propio reentrenamiento, que entonces no
  habia empezado (secciones 41-47). `analisis_resultados` esta probado con datos inventados
  (`tests.verificar`, bloque 8) y con los resultados archivados (seccion 21).
- Solo Linux x86_64: Arch de principio a fin, y Debian 13 hasta el
  entrenamiento corto, en el contenedor, antes de retirarlo.
- Si IEM revisa sus datos, el sha256 dejara de coincidir. `metar_mroc` lo
  avisa, y `tests.verificar --csv` dice si cambian los resultados derivados.

---

## 24. Rangos del curriculo: el codigo de [P] no usa su Tabla I (24 de septiembre de 2026)

Hallazgo. Al comprobar que significa el nivel 1.0 del curriculo se midio
que rangos recorre de verdad el entrenamiento: 2000 reinicios del entorno que
construye `mroc/entrenar_ppo.py` (`fixed_wing_config.json` del paquete,
`steps_max` 2000), en nivel 1.0 y en nivel 0.25:

| Variable | Tabla I de [P] | Nivel 1.0, medido | Nivel 0.25, medido |
|---|---|---|---|
| Alabeo inicial | ±150° | ±110° | ±27.4° |
| Cabeceo inicial | ±45° | ±45° | ±11.2° |
| Guinada inicial | ±60° | ±30° (no escala con el nivel) | ±30° |
| ω (p) inicial | ±60°/s | ±60°/s | ±15°/s |
| α / β iniciales | ±26° | ±25.4° / ±26° | ±4.8° / ±4.7° |
| Va inicial | 12-30 m/s | 10-23.7 m/s | 14.9-18.2 m/s |
| Alabeo objetivo | ±60° | ±60° | ±15° |
| Cabeceo objetivo | ±30° | ±25° | ±6.2° |
| Va objetivo | 12-30 m/s | 15-28 m/s | siempre 19.9 m/s |

Los rangos salen de `fixed_wing_config.json` de [C-env]; la guinada, de
`pyfly_config.json` de [PyFly], porque la configuracion del entorno no la
fija y por eso el curriculo tampoco la escala. α y β no tienen rango propio:
salen de las componentes de la velocidad (u 10-23, v y w ±5 m/s). La
configuracion tiene los mismos rangos en el commit del paper (`131fc42`,
14-11-2019, *"add correct config file"*) y en el que se usa (`877e4ba`); en
otras claves si cambia (seccion 8). Los propios autores entrenaron con estos
rangos: es su Tabla I la que no coincide con su codigo.

Que hace el nivel (`fixed_wing.py`, `set_curriculum_level`, lineas
224-285). Multiplica el semiancho de cada rango alrededor de su punto medio, y
tambien el `delta` del objetivo, que se sortea a no mas de `delta` del estado
inicial (lineas 486-489): 180°, 45° y 6 m/s en nivel 1.0. En nivel 0.25 el
rango de Va objetivo es 19.875-23.125 m/s, el `delta` es 1.5 m/s y la Va
inicial no pasa de 18.2 m/s, asi que el objetivo queda siempre en el minimo,
19.875 m/s: en los primeros niveles, el agente siempre tiene que acelerar
hasta esa velocidad.

Decision (24 sep 2026): se mantienen los rangos del codigo. Sigue el
criterio del resto del protocolo, replicar lo que hace el codigo, como con la
normalizacion de la recompensa (`REFERENCIAS_PROTOCOLO.md` §1), y son los
rangos de todos los resultados hasta la fecha. No cambia ningun archivo del
entrenamiento, salvo un comentario en `mroc/entrenar_ppo.py`. Se declara como tercera
discrepancia articulo/codigo.

El conjunto de prueba no cabe entero en los rangos del codigo. Los 100
casos de [C-test] van de ±60° de alabeo inicial, ±25° de cabeceo, ±59.8° de
guinada y 17-28 m/s de Va inicial, con objetivos de ±15°, ±10° y 14.0-30.8
m/s. El alabeo y el cabeceo caben. La Va no:

- en 36 casos la Va inicial supera los 24.06 m/s, el maximo posible en
  entrenamiento (sqrt(23^2 + 5^2 + 5^2));
- en 22 casos el objetivo cae fuera de 15-28 m/s, 10 por debajo y 12 por
  encima.

En total, 46 casos tienen alguna Va que el agente no vio al entrenar. En
54, la guinada inicial supera los ±30°. El conjunto encaja con la Tabla I
(guinada ±60°, Va 12-30), no con la configuracion del codigo.

Que pesa, en los resultados archivados (21 controladores, 7 escenarios,
obtenidos antes de las correcciones de las secciones 13-20, asi que solo
sirven como orientacion):

| Grupo | Exito en los 54 casos dentro | En los 46 fuera |
|---|---|---|
| PID | 97.6 % | 85.7 % |
| PPO regla paper (3 dominios) | 46.4-81.8 % | 43.1-80.5 % |
| PPO regla progresiva (3 dominios) | 60.1-79.7 % | 58.2-71.4 % |

Los casos fuera de rango son mas dificiles para todos, y quien mas pierde es
el PID (12 puntos). El PPO pierde entre 1 y 8 puntos, y un grupo sube 7. En el
exito de Va, el PPO pierde de 1 a 10 puntos, menos que el PID: no hay una
caida propia del PPO que apunte a un problema fuera de distribucion. Ademas,
el agente de [P] obtuvo el 100 % en este mismo conjunto entrenando con estos
rangos (Tabla III). Se mantiene la decision y se declara, con estas cifras.

Comprobado. `tests/verificar.py` bloque 4, tres comprobaciones nuevas:
- en nivel 1.0, sobre 500 reinicios, los rangos son los del codigo;
- en nivel 0.25 el objetivo de Va es siempre 19.875 m/s;
- 46 de los 100 casos de [C-test] tienen una Va fuera del rango de
  entrenamiento.

La suite pasa entera: 50/50 sin CSV y 56/56 con el.

Limitaciones. La tabla usa resultados archivados. Con el
reentrenamiento, el mismo desglose (dentro y fuera de rango) se calcula
como descriptivo, sin contraste (`exito_por_rango.csv`; se anadio al plan el
mismo dia, seccion 30 y punto 9).

---

## 25. La observacion no era la del paper: errores en lugar del objetivo, sin α ni β (24 de septiembre de 2026)

Hallazgo. El entrenamiento leia la configuracion del paquete
(`gym_fixed_wing/fixed_wing_config.json`). Al revisarla el 17 de septiembre
(seccion 8) solo se comparo con su propio historial, en el que la seccion
`observation` no cambio desde el commit del paper. No se miraron ni las
configuraciones de los dos modelos que los autores entrenaron y publicaron
junto a los ejemplos (`examples/models/{mlp,cnn}_controller/fixed_wing_config.json`,
commit `b00938c`, 22-04-2020) ni el texto del paper sobre la observacion:

| Que ve el agente | [P] §V.A (p. 530) | Modelo CNN de los autores | Modelo MLP de los autores | Paquete (lo usado hasta el 24 sep 2026) |
|---|---|---|---|---|
| Objetivo | los errores (*"the state errors"*) | errores (`relative`) | errores (`relative`) | el valor del objetivo (`absolute`) |
| α y β | no: *"only the essential components"*; nota 6: serian esenciales *"in the more extreme and nonlinear regions of the state space"* | no | no | si |
| Pasos previos | cinco (*"five was found to a good choice"*) | 5 (`length: 5`) | 1 | 1 |

El paper dice que esa eleccion *"proved to be significant for its rate of
improvement during training and its final performance"*, y que la version
reducida aprendio *"significantly faster than other, larger observation
vectors"*. Los agentes archivados se entrenaron con el vector mas grande y sin
los errores. Eso podria explicar parte de la distancia entre sus resultados
(por debajo del PID) y los del paper, pero no se ha comprobado.

Decision (24 sep 2026). Pasar a los errores y quitar α y β. El texto, la
nota 6 y los dos modelos de los autores coinciden en las dos cosas, asi que no
dependen del criterio para decidir entre fuentes. Los pasos previos se dejaron
en 1 hasta la comprobacion de la configuracion, que el mismo dia los fijo en 5
(seccion 26).

Cambios.
- `config/fixed_wing_config.json` (nuevo): el archivo del paquete en
  `877e4ba` con dos ediciones, los tres objetivos pasan a `"value":
  "relative"` y salen las entradas de `alpha` y `beta`. El diff y los motivos
  estan en `config/README.md`.
- `mroc/env.py`: `CONFIG_ENTORNO` (el archivo nuevo), `CONFIG_PAQUETE` y
  `config_de_modelo(carpeta)`, en lugar de las cinco rutas que habia en
  `entrenar_ppo.py`, `evaluar.py`, `replica_paper.py`, `pid_baseline.py` y
  `tests/verificar.py`.
- `mroc/entrenar_ppo.py`: copia la configuracion a
  `modelos/<nombre>/fixed_wing_config.json`, como [C-train] (lineas
  220-221), y apunta su sha256 en `protocolo.json`. Al continuar un agente,
  usa su propia copia.
- `mroc/evaluar.py`: el PPO se evalua con la copia de su carpeta, como
  [C-eval] (linea 209). Los agentes archivados no tienen copia y usan la del
  paquete, con la que se entrenaron. El PID usa la nueva, pero no lee la
  observacion: su resultado no cambia.
- `mroc/replica_paper.py` sigue con la del paquete para el PID y con la del
  modelo para el PPO, asi que `datos/replica/` se sigue reproduciendo.
- `scripts/lote_reentrenamiento.sh`: `config` pasa a la lista de archivos
  que no pueden cambiar entre tandas.

Lo que encontro la comprobacion nueva. El signo del error no es el mismo
en todas las variables. En cabeceo y Va, el codigo da objetivo − estado. En el
alabeo, que da la vuelta a ±180° igual que la guinada (`"wrap"` en
`pyfly_config.json`), `_get_angle_dist(objetivo, estado)` devuelve estado −
objetivo (`fixed_wing.py` lineas 890-913). La recompensa usa el valor
absoluto (linea 739), y para la red un signo fijo es indiferente. Es el codigo
de los autores, igual en sus dos modelos: se replica y se declara.

Tambien se declara otra discrepancia entre texto y codigo, igual en las tres
configuraciones: [P] §IV (p. 527) habla de *"a moving average of previous
actuator setpoints"*, y el codigo da, por cada actuador, la suma de los
cambios de su consigna en los ultimos 5 pasos (linea 826).

Comprobado, sin entrenar.

| Prueba | Resultado |
|---|---|
| `tests/verificar.py` bloque 4, tres comprobaciones nuevas: 12 entradas sin α ni β; los errores coinciden con los calculados a partir del simulador tras 20 pasos, con el signo de cada variable; el archivo nuevo es el del paquete con los dos cambios y nada mas | Pasan. La suite entera, 59/59 con `--csv` |
| Montaje del entrenamiento con `fabrica_env`: 6 entornos en paralelo, VecNormalize y PPO con el perfil sb3, sin `learn` | Observacion (6, 12) y accion (6, 3). `protocolo()` apunta el sha256 del archivo (`1d78f8b6...`) y 5M pasos |
| `mroc.evaluar` con ese modelo sin entrenar y su copia de la configuracion, 2 casos | Carga la configuracion del modelo y evalua |
| `mroc.evaluar` con un agente archivado (`ppo_sb3_sin_turbulencia`, 14 entradas), 2 casos | Usa la del paquete; 100 % en los dos casos |

Limitaciones.
- No se habia entrenado con la observacion nueva: su efecto en el aprendizaje se
  veria en la tanda 1.
- Los resultados archivados se obtuvieron con la observacion anterior: una
  razon mas para no compararlos con los nuevos.
- Quedaban pendientes los pasos previos y el resto de diferencias con los
  modelos de los autores: la velocidad angular maxima (±360 frente a
  ±720°/s), la banda de exito en entrenamiento (3° en su MLP, 5° aqui) y el
  escalado de la accion (`scale_space: false` en su MLP). Se resolvieron en
  la seccion 26: 5 pasos previos, y el resto como en el modelo CNN.

---

## 26. Comparacion de la configuracion frente a los modelos de los autores; cinco pasos previos (24 de septiembre de 2026)

Se compararon, clave por clave, cinco configuraciones:
- la del reentrenamiento (`config/fixed_wing_config.json`);
- las de los dos modelos entrenados de los autores (MLP y CNN);
- la de `examples/fixed_wing_config.json`;
- la del paquete en el commit del paper (`131fc42`).

Las entradas de las listas se agrupan por nombre y tipo. La primera
comparacion, del mismo dia, las agrupaba solo por nombre: fundia la entrada de
estado y la de objetivo de cada variable y atribuyo al CNN un ±360°/s que no
tiene.

Hay 47 claves en que la del reentrenamiento difiere del MLP o del CNN. La
mayoria no tiene efecto, comprobado en `fixed_wing.py`:
- `mean` y `var` de cada entrada solo se usan con `observation.normalize`,
  que esta apagado en todas (linea 59);
- el bloque `noise` con varianza 0 suma cero (linea 837);
- `integration_window` solo actua con observaciones o terminos de recompensa
  de tipo integrador, y aqui no hay ninguno;
- `bounds_outside_cost` del CNN no lo lee el codigo;
- el tope de Va de la observacion del CNN (60 en vez de 70) solo cambia
  `observation_space`.

Los limites `high`/`low` de la accion si importarian. El CNN los deja en
`None`, y con el codigo actual eso acota `action_space` a los rangos fisicos
de los actuadores (lineas 145-175). SB3 recorta la accion a `action_space`
(`on_policy_algorithm.py`, linea 216) antes de que el entorno la recorte a
[-1, 1] y la escale (`step`): el acelerador, por ejemplo, quedaria en [0, 1]
de la escala [-1, 1]. Junto con `bounds_outside_cost`, que el codigo actual no
lee, indica que ese archivo es de una version anterior del codigo. Se mantiene
`"max"` (sin limite para SB3), como el paquete y el MLP. El recorte a [-1, 1]
lo hace el entorno, como dice [P] §IV.B (*"clipped to this range, and
subsequently scaled"*). El historial guarda la accion sin recortar, que es la
que usan la observacion de los cambios de la accion y el termino de la
recompensa.

Quedan cuatro que importan:

| | Texto de [P] | Modelo CNN | Modelo MLP | Reentrenamiento |
|---|---|---|---|---|
| Pasos previos (`observation.length`) | cinco (§V.A) | 5 | 1 | 1 → 5 |
| Velocidad angular maxima (`constraint`) | no lo dice | ±720°/s | ±360°/s | ±720°/s |
| Banda de exito de alabeo y cabeceo al entrenar | no lo dice | 5° | 3° | 5° |
| Accion escalada a [-1, 1] (`scale_space`) | si (§IV.B) | si | no | si |

`examples/fixed_wing_config.json`, el que lee [C-train] si no se le pasa
otro, es una tercera variante: ±360°/s, 5°, `length` 1 y una recompensa sin
el recorte de *"L1 norm and clipping"* de [P] §V.A. No es la de ninguno de los
dos modelos.

Resultados crudos de los autores ([C-res], seccion 16), exito en none /
light / moderate / severe:
- MLP de 1 paso: 100 / 100 / 97 / 91 %;
- CNN de 5 pasos: 100 / 100 / 100 / 97 %.

Los dos modelos tambien difieren en la red, asi que la diferencia no se puede
atribuir solo a los pasos.

Decision (24 sep 2026). Se sigue la configuracion del entorno del modelo
principal del paper, el de la capa convolucional, con la observacion como vector
(`shape: vector`) para la red MLP, que no tiene esa capa. Coincide con el texto en la observacion
y en el escalado de la accion; en los rangos, la recompensa y la media de las
acciones difiere del texto, como el resto del codigo. Frente a lo que habia,
solo cambia `length` de 1 a 5: velocidad angular, bandas y escalado ya
eran los del CNN. La configuracion del MLP de los autores queda como
referencia descriptiva: contradice el texto en el escalado de la accion, y le
faltan claves que el codigo actual si tiene, asi que puede ser de una version
anterior.

Cambios.
- `config/fixed_wing_config.json`: `"length": 5` (tercer cambio frente al
  paquete; `config/README.md`). Con `shape: vector` la observacion son los 5
  bloques de 12 entradas seguidos, del paso actual hacia atras: 60 valores.
- `mroc/env.py`, `_corregir_limites_de_acciones`: corrige las entradas de
  accion en los 5 bloques; antes solo recorria el primero. Ademas, con varios
  pasos, el codigo suma a cada entrada un ruido uniforme de ±dt al reiniciar
  (lineas 792-795 y 831-832). El acelerador parte de -1, asi que la
  observacion del reset llegaba a -1.01 y `check_env` la rechazaba (28 de 50
  reinicios). Los limites de esas entradas pasan a [-1 - dt, 1 + dt]. La
  observacion no cambia. Ni SB3 ni VecNormalize usan estos limites
  (`preprocessing.py`, lineas 117-120, solo convierte a float;
  `vec_normalize.py` no los lee), asi que tampoco cambia el entrenamiento.

Comprobado, sin entrenar.

| Prueba | Resultado |
|---|---|
| `tests/verificar.py`: la observacion es 12 entradas x 5 pasos = 60; cada bloque es el paso anterior (en el paso t, el bloque j es identico al bloque 0 del paso t - j); limites de las acciones corregidos en los 5 bloques; el archivo es el del paquete con los tres cambios y nada mas; `check_env` | Pasan. La suite entera, 61/61 con `--csv` |
| Velocidad de simulacion, un entorno con acciones al azar, 6000 pasos | 533 pasos/s con 1 paso y 513 con 5 (-4 %). Estimacion: unas 26 h de entrenamiento en lugar de 25 |
| Montaje del entrenamiento: 6 entornos en paralelo, VecNormalize y PPO, sin `learn` | Observacion (6, 60); `protocolo()` guarda el sha256 nuevo (`1db6a359...`) |
| `mroc.evaluar` con un modelo sin entrenar y su copia de la configuracion, y con un agente archivado | Los dos cargan su propia configuracion y evaluan |

Limitaciones.
- No se habia entrenado con la observacion nueva (el primer entrenamiento con
  ella es el de la seccion 27).
- Los limites declarados de las entradas de accion solo describen su valor
  del reset (la posicion del actuador). Despues son la suma de los cambios de
  la consigna en 5 pasos, que puede pasar de 1. No afecta al entrenamiento
  (ver arriba). Es una imprecision del codigo de los autores, que en un principio se
  describio como si las entradas fueran la accion escalada.

---

## 27. Registro de las metricas internas de PPO y del tiempo de cada entrenamiento (24 de septiembre de 2026)

Decision. Registrar las metricas internas de PPO, que solo se pueden
capturar mientras se entrena y sirven para explicar colapsos, y,
en un archivo facil de leer, la duracion de cada entrenamiento, que hasta
entonces estaba repartida entre la columna `segundos` de `entrenamiento.csv`, el
texto del log y las marcas de hora de la tanda.

Cambios en `mroc/entrenar_ppo.py`.
- Registro CSV de SB3 en `modelos/<nombre>/metricas_ppo/progress.csv`,
  una fila por actualizacion. Al continuar un agente se escribe en
  `metricas_ppo_desde_<pasos>/`, porque SB3 abre el archivo en modo `"w+"`
  (`logger.py`, linea 333) y borraria el anterior.
- Volcado final. SB3 vuelca antes de cada actualizacion
  (`on_policy_algorithm.py`, `learn`): sin el, las metricas de la ultima
  actualizacion se perderian.
- `Monitor` en cada entorno, como [C-train] (`make_env`, linea 153). Sin
  el, SB3 no puede dar la recompensa ni la duracion media por episodio.
- `tiempo.csv`, con una fila por sesion: inicio, fin, duracion, pasos,
  pasos/s, maquina y CPUs.

Comprobado.

| Prueba | Resultado |
|---|---|
| El mismo entorno, con la misma semilla y las mismas acciones, 3000 pasos con y sin `Monitor` | Observaciones y recompensas identicas; `Monitor` anota los 3 episodios |
| `env_method("set_curriculum_level")` a traves de `SubprocVecEnv` con `Monitor` | Funciona (SB3 usa `get_wrapper_attr`, `subproc_vec_env.py`, linea 57) |
| El mismo agente (`mroc_severo`, semilla 0, perfil sb3, regla del paper, 24.576 pasos) con el codigo del 24 sep 2026 a las 14:12 (sin registro) y con el nuevo | Pesos identicos bit a bit (13 tensores); VecNormalize, `curriculo.json` y `entrenamiento.csv` (sin la columna de tiempo) identicos. La primera capa del actor recibe 60 entradas: es el primer entrenamiento con la observacion de la seccion 26, y corre |
| `metricas_ppo/progress.csv` de ese agente | 3 filas x 17 columnas: 11 de `train/`, 2 de `rollout/` (recompensa media por episodio, -1958.6 y -1949.5; duracion media, 793 y 834 pasos) y 4 de `time/`. La tercera fila es el volcado final, con las metricas de la segunda actualizacion |
| `tiempo.csv` | 28.0 s, 24.576 pasos, 878 pasos/s, maquina `omarchy`, 32 CPUs |

Limitaciones. Con el perfil sb3, SB3 no registra `clip_range_vf`,
porque no se fija. La recompensa por episodio es la del entorno, sin
normalizar: `Monitor` esta dentro de VecNormalize.

---

## 28. Regla para los agentes que fallan (24 de septiembre de 2026)

Por que. No habia ninguna regla, y el sistema fallaba en silencio:
- si un entrenamiento terminaba con error, el lote lo anotaba y seguia;
- en cada relanzamiento lo repetia, indefinidamente si el error se
  reproducia;
- `evaluar_tanda.sh` saltaba los agentes sin modelo;
- `analisis_resultados.py` analizaba los archivos que hubiera: con un agente
  de menos habria trabajado con 9 semillas sin avisar, y el plan fija 10.

Decision. La regla es el punto 11 del plan (`REFERENCIAS_PROTOCOLO.md`
§9):
- un corte externo se repite desde cero y da el mismo agente bit a bit;
- un error del programa se reintenta una vez y, si se repite, es un fallo
  declarado que cuenta con 0 % de exito;
- aprender mal no es un fallo.

Descartado: reanudar desde el ultimo checkpoint. Perderia como mucho unos
minutos por agente, pero el agente reanudado no seria identico al que se
habria entrenado sin corte: se pierden los episodios en curso y el estado
aleatorio de los simuladores (seccion 6.4). Con 5M pasos y 9 agentes a la vez,
lo maximo que se puede perder por un corte es una oleada, unas 3,7 h de
computo. Los agentes terminados no se pierden nunca.

Cambios.
- `scripts/lote_reentrenamiento.sh`:
  - dos intentos por agente;
  - se guarda el log de cada intento fallido
    (`modelos/entrenar_<nombre>_intento<k>.log`);
  - tras dos errores escribe `modelos/<nombre>/FALLO`, con el codigo de
    salida y el final del log;
  - en los relanzamientos se salta los agentes con fallo declarado.
- `scripts/evaluar_tanda.sh`: los agentes con fallo declarado no se evaluan.
- `mroc/analisis_resultados.py`:
  - `agentes_esperados`: los 60 nombres del plan;
  - `fallos_declarados`: lee los `FALLO`;
  - `completar_agentes`: no arranca si falta un agente sin fallo declarado, y
    pone 0 % de exito, sin variacion de control, a los que lo tienen;
  - la tabla descriptiva tambien los incluye con 0 %;
  - escribe `datos/fallos.csv`;
  - nueva opcion `--modelos`.

Comprobado, sin entrenar.

| Prueba | Resultado |
|---|---|
| El lote en un clon temporal, con un Python falso que no entrena (semilla 0, 6 agentes). Tres casos: un agente cortado de antes, uno que falla una vez (exit 137) y uno que falla siempre (exit 1) | El cortado pasa a `incompletos/` y se entrena una vez. El que falla una vez se reintenta y termina bien. El que falla siempre tiene 2 intentos y queda con `FALLO`. Los otros 3, una llamada cada uno |
| Relanzar ese lote | Los 6 se saltan (5 terminados y 1 con fallo declarado); ninguna llamada de mas |
| `tests/verificar.py` bloque 8, datos inventados con los 60 agentes y el PID en dos escenarios, quitando uno | Sin `FALLO`, el analisis no arranca y nombra el agente que falta. Con `FALLO`, ese agente entra con 200 filas al 0 % de exito y sin variacion de control. La suite, 63/63 |

---

## 29. OE5: contraste entre las dos reglas del curriculo (F4) y su potencia (24 de septiembre de 2026)

Por que. OE5 promete *"cuantificar la varianza entre semillas y el efecto
de la regla del curriculo sobre ella"*. El plan registrado solo resumia cada
tipo de agente (media, desviacion, minimo y maximo), y ninguna familia de
contrastes comparaba la regla progresiva con la del paper.

Potencia con 10 semillas por grupo (simulacion, 20.000 repeticiones
normales, semilla 20260924). No se sabe cuanto variaran las semillas; se
prueban desviaciones entre semillas de 15 y 25 puntos de exito:

| Diferencia real | Welch, un contraste (alfa 0.05) | 21 contrastes con Holm (el mas exigente, 0.05/21) | 3 contrastes con Holm (0.05/3) |
|---|---|---|---|
| 10 puntos | 29 % / 13 % | 4 % / 1 % | 15 % / 6 % |
| 20 puntos | 79 % / 38 % | 31 % / 6 % | 62 % / 22 % |
| 30 puntos | 99 % / 71 % | 79 % / 23 % | 95 % / 52 % |

Contraste de varianzas, Brown-Forsythe (`scipy.stats.levene` con
`center="median"`):

| Una desviacion... | Potencia con alfa 0.05 | Con 0.05/3 |
|---|---|---|
| 1.5 veces la otra | 12 % | 5 % |
| el doble | 31 % | 14 % |
| 2.5 veces | 49 % | 25 % |

Decision (24 sep 2026).
- Contraste de las medias por dominio: Welch bilateral sobre el exito
  medio de cada semilla en todos los escenarios, y sobre su variacion de
  control media. Son 3 contrastes por criterio, con Holm.
- La varianza entre semillas es solo descriptiva: desviacion por regla y
  razon entre las dos.

Descartado: todo descriptivo (no permite afirmar si una regla da mas exito);
un contraste por escenario (con 21 contrastes y Holm casi nada saldria);
contrastar tambien las varianzas (con esta potencia, un resultado "no
significativo" se leeria como ausencia de efecto).

Se anade al plan (`REFERENCIAS_PROTOCOLO.md` §9, punto 6 y familia 4) antes
de entrenar ningun agente del plan.

Cambios en `mroc/analisis_resultados.py`.
- F4 dentro de `analisis_principal`, familia
  `F4_regla_progresiva_vs_paper`. La estimacion es progresiva − paper.
- `medias_por_semilla`: la media de cada semilla en los escenarios, que pesan
  igual porque todos tienen los mismos 100 casos.
- `variabilidad_por_regla`, que escribe `datos/variabilidad_reglas.csv`.

Comprobado (`tests/verificar.py` bloque 8, datos inventados
deterministas). Con la regla progresiva 40 puntos mejor en un dominio e
iguales en otro:
- F4 da 2 contrastes de exito, estima exactamente +40 y 0, y solo rechaza el
  primero tras Holm;
- su p coincide con `scipy.stats.ttest_ind(equal_var=False)`;
- la razon de desviaciones es la progresiva entre la del paper;
- los datos inventados de antes siguen dando los 20 contrastes de F1-F3.

La suite, 66/66.

---

## 30. Modelo evaluado, archivos congelados y exito por rango de Va (24 de septiembre de 2026)

Decisiones, anadidas al plan antes de entrenar (`REFERENCIAS_PROTOCOLO.md`
§9, puntos 9 y 12):

- Se evalua el modelo final de cada agente, no el mejor checkpoint. Ya
  era asi (`mroc/evaluar.py` carga `modelo.zip`); ahora esta escrito en el
  plan. Elegir el checkpoint mirando [C-test] seria seleccionar con el
  conjunto de prueba.
- Archivos congelados, en una sola lista, `config/congelados.txt`, que
  leen el lote y `entrenar_ppo.py`. Antes eran siete rutas escritas en el
  lote, sin la evaluacion, el conjunto de prueba ni los propios scripts. Se
  anaden:
  - `mroc/evaluar.py` y `datos/test_set_wind_none_step20-20-3.npy`;
  - `patches/apply_gymnasium_patch.sh`;
  - `scripts/lote_reentrenamiento.sh`, donde esta `PASOS`, y
    `scripts/evaluar_tanda.sh`, donde estan los escenarios de evaluacion.

  La lista esta en `config/`, que esta en ella, asi que tambien queda
  congelada.
- La comprobacion de cambios sin commit, solo sobre esos archivos. La del
  arranque del lote y la marca de `protocolo.json`
  (`cambios_sin_commit_en_congelados`) antes miraban todo el repositorio:
  editar la memoria durante una tanda marcaba a los agentes de la segunda
  oleada, que arrancan unas 3,7 h despues, como entrenados con cambios sin
  guardar.
- Exito dentro y fuera del rango de Va del entrenamiento, descriptivo:
  `exito_por_rango.csv`. La mascara (`casos_fuera_de_rango`) lee los rangos
  de `config/fixed_wing_config.json`, y la usan el analisis y la
  comprobacion de la seccion 24.

Comprobado, sin entrenar.

| Prueba | Resultado |
|---|---|
| `casos_fuera_de_rango` con la configuracion del reentrenamiento | 46 de 100, como en la seccion 24 |
| `exito_por_rango` sobre los resultados archivados | PID: 97.6 % dentro y 85.7 % fuera de media en los 7 escenarios, las cifras de la seccion 24 |
| El lote en un clon temporal con un Python falso: (1) la memoria con cambios sin commit | Arranca; `protocolo.json` da `cambios_sin_commit_en_congelados: False` |
| (2) `mroc/evaluar.py` con cambios sin commit | No arranca y lo nombra; la marca da `True` |
| (3) un cambio de `mroc/evaluar.py` con commit, despues de la primera tanda | La siguiente tanda no arranca y muestra el diff |
| (4) deshecho ese cambio y con otro commit a la memoria | Arranca y entrena los 6 agentes de la semilla |
| `tests/verificar.py`: exito por rango con datos de resultado conocido (100 % dentro, 0 % fuera), y la comprobacion de los 46 casos con la misma mascara del analisis | Pasan. La suite, 67/67 |

---

## 31. Comprobaciones antes de entrenar: semillas, F1, potencia y robustez (24 de septiembre de 2026)

Antes de la tanda 1 se comprobo todo el repositorio, sin
entrenar nada:
- una reproduccion completa desde un clon nuevo del repositorio (24 sep
  2026, 15:13): 2 min 36 s, 67/67, entorno 12/12 y salidas identicas a las
  versionadas;
- ruff, interrogate y shellcheck;
- una relectura del codigo de entrenamiento y evaluacion, del analisis
  frente al plan, de la documentacion y de los parametros frente a sus
  fuentes.

Cada posible error se comprobo antes de corregirlo; uno no lo era (que ningun caso de [C-test] cumple los 3-4 m/s del
paper: cumple el 53 %). Esta seccion recoge lo que se corrige en el codigo y
en el plan.

### 31.1 Las replicas compartian simuladores

Hallazgo.
- `entrenar_ppo.py` sembraba el actor *r* del agente de semilla *s* con
  *s + r*, como [C-train], y SB3 hace lo mismo (`base_vec_env.py`, linea
  308): dos semillas consecutivas compartian 5 de sus 6 simuladores, con los
  mismos estados iniciales, viento y turbulencia en cada episodio.
- PyFly siembra su variable de estado *i* con `seed + i` (`pyfly.py`, lineas
  984-993), asi que dos actores contiguos de un mismo agente tambien
  compartian flujos.
- Los 6 agentes de una semilla compartian pesos iniciales y simuladores, y la
  regla progresiva y la del paper son identicas hasta el primer ajuste del
  curriculo. Aun asi, F2 y F4 usaban Welch, que supone muestras
  independientes.

Cambio.
- `semilla_de_actor(s, r) = 1000 s + 100 r`, que el envoltorio
  `SemillaDeActor` pone en lugar de la semilla de SB3.
- La semilla *s* sigue siendo comun a los 6 agentes: es un diseno
  emparejado declarado, y F2 y F4 pasan a la t pareada por semilla
  (`REFERENCIAS_PROTOCOLO.md` §1, fila *Semillas*, y §9, punto 6).
- La semilla mas alta usada es 9528, por debajo de las de evaluacion
  (10000 + caso).
- `protocolo.json` registra las 6 semillas de los actores.

Comprobado (`tests/verificar.py` bloque 5):
- ningun flujo de PyFly se repite entre los 60 simuladores distintos (10
  semillas x 6 actores, 1740 flujos), que los 6 agentes de cada semilla
  comparten a proposito (diseno emparejado; precisado el 25 sep 2026, §37);
- el actor usa su semilla y no la que pasa SB3;
- los 12 actores de dos semillas consecutivas empiezan en 12 estados
  distintos.

### 31.2 F1 casi no podia concluir "iguala"

Hallazgo.
- F1 hacia un contraste por tipo y escenario: 84 pruebas de exito en una
  familia de Holm (6 tipos x 7 escenarios x no inferioridad y superioridad).
- Si un PPO iguala de verdad al PID (diferencia real 0), con 10 semillas y
  una desviacion entre semillas de 15 puntos, "iguala" saldria el 25 % de las
  veces sin corregir y el 0.7 % con Holm sobre 84; con una desviacion de 10,
  el 42.7 % y el 2.0 %.
- El punto 4 del plan decidia con el intervalo al 90 % y el punto 8 con la p
  corregida: un tipo podia tener el limite inferior por encima de -5 y salir
  "no concluyente".

Decision.
- Se mantienen Holm y las 10 semillas.
- F1 pasa a un contraste por tipo, con la media de cada semilla en los 7
  escenarios: 12 pruebas de exito. El detalle por escenario queda descriptivo
  en `f1_por_escenario.csv`: diferencia media e intervalo al 90 % sin
  corregir, sin p.
- Se decide con la p corregida por Holm, y el intervalo se informa sin
  corregir y marcado como tal (`conclusiones_f1.csv`).
- La baja potencia se declara (plan, punto 13).

No se cambia la correccion: con Benjamini-Hochberg la probabilidad de
"iguala" pasaria del 3.5 % al 4.1 % por tipo (6 tipos que igualan de verdad
al PID, desviacion 15, 10 semillas y las 12 pruebas de exito de F1 en una
familia; simulacion no versionada; otra, con 20.000 repeticiones, tipos
independientes y `statsmodels` `multipletests`, da 3.4 % y 4.0 %;
`mroc/potencia.py` no la reproduce; FORMULARIO.md D26), y sin
correccion el techo seria el 25 %. El limite esta en el diseno: 10 semillas,
margen de 5 puntos y dispersion entre semillas de 10 a 25.

Potencia (`mroc/potencia.py`). La potencia de la prueba t unilateral al
nivel alfa se calcula con la t no central:

- lambda = sqrt(n) (mu − delta0) / sigma;
- potencia = 1 − F_t'(n−1, lambda)(t_{1−alfa, n−1}), con alfa/m en el primer
  paso de Holm.

`tests/verificar.py` comprueba que coincide con statsmodels (`TTestPower`,
misma formula, `stats/power.py` lineas 117-134) y con una simulacion de
20.000 repeticiones, por ejemplo 25.2 % frente a 25.2 %, 3.8 frente a 3.7 y
77.3 frente a 77.4. Cohen (1988) se verifico en Crossref
(doi:10.4324/9780203771587, reedicion de Routledge de 2013). `python -m
mroc.potencia` imprime las tablas:

| Contraste (10 semillas) | Dispersion 10 | Dispersion 15 | Dispersion 25 |
|---|---|---|---|
| F1 "iguala" si el PPO iguala al PID, sin corregir / Holm 12 | 42.7 / 9.0 % | 25.2 / 3.8 % | 14.5 / 1.7 % |
| F1 "supera" con +10 / +20 / +30 puntos, Holm 12 | 47 / 99 / 100 % | 18 / 77 / 99 % | 6 / 28 / 66 % |
| F4 con 10 / 20 / 30 puntos entre reglas, t pareada bilateral, Holm 3 (dispersion de las diferencias) | 60 / 100 / 100 % | 27 / 87 / 100 % | 9 / 40 / 78 % |

(Nota del 24 sep 2026, FORMULARIO.md D25: las cifras "Holm" de esta tabla, y
las del hallazgo de arriba con Holm sobre 84, son la potencia al umbral del
primer paso de Holm, alfa/m: una cota inferior de la probabilidad de
rechazar con Holm, que en los pasos siguientes usa umbrales mayores
(Holm, 1979, p. 67). La cota superior es la cifra sin corregir. Para F1
"iguala": entre el 1.7-9 % y el 14.5-42.7 %, segun la dispersion.)

### Correcciones del analisis (`mroc/analisis_resultados.py`)

- Completitud estricta (plan 11). El analisis no arranca:
  - si sobra algun controlador, por ejemplo una evaluacion de prueba dejada
    en `datos/`, o un nombre antiguo sin semilla que se contaria como semilla
    0;
  - si un controlador no tiene exactamente los escenarios y casos del PID;
  - si hay filas repetidas.

  Antes solo comprobaba que estuvieran los 60 nombres: con un escenario de
  menos, el contraste perdia una semilla sin avisar.
- Bootstrap de la suavidad sobre los 100 casos (plan 7). Antes
  remuestreaba solo los casos con exito de ambos, a veces menos de 20 (32 de
  318 contrastes en la matriz archivada), y daba intervalo con n = 2.
- Convencion de desviacion cero. El exito por semilla se calcula exacto
  (`100 * aciertos / casos`). Diferencias iguales salvo el redondeo cuentan
  como desviacion cero: con 7 % frente a 12 % salia d = -4.999999999999999 y
  p = 0, y con 2 % frente a 7 %, d = -5.000000000000001 y p = 1.
- Salidas nuevas: `conclusiones_f1.csv` (antes solo se imprimia) y
  `f1_por_escenario.csv`. Se quita la prueba de Welch, que ya no se usa.
- `RUTA_TEST_SET` (`mroc/evaluar.py`) es relativa al repositorio: el
  analisis ya no falla si no se ejecuta desde la raiz.

### Correcciones del entrenamiento y los scripts

- Curriculo como en [C-train]. El enfriamiento solo baja en
  actualizaciones en que termino algun episodio (`train_rl_controller.py`,
  lineas 45 y 80-87). Con el perfil sb3 es equivalente, porque siempre
  termina alguno; con el del paper no. Hace falta para la prueba de
  hiperparametros del paper (seccion 34).
- `entrenamiento.csv` se escribe en cada actualizacion. Antes solo al
  terminar: se perdia si se cortaba y no se veia mientras entrenaba.
- `protocolo.json` registra los hiperparametros del perfil usado. Antes
  escribia siempre los del perfil paper bajo `hiperparametros`, tambien en
  los agentes sb3. Registra tambien las semillas de los actores, los
  parametros de VecNormalize y el sha256 de `fixed_wing.py`, `pyfly.py`,
  `dryden.py` y `pyfly_config.json`, que no estan en el repositorio.
- `entrenar_ppo.py` no entrena encima de una carpeta con un entrenamiento.
  Al continuar (fuera del plan) exige los mismos escenario, semilla, perfil y
  regla que el guardado, arranca en su nivel de curriculo y escribe
  `protocolo_desde_<pasos>.json` en lugar de sobrescribir el protocolo.
- `scripts/lote_reentrenamiento.sh`:
  - no arranca sin git ni si falla `comprobar_entorno.py`, que comprueba el
    parche del simulador;
  - un solo lote a la vez (`flock`);
  - si recibe INT o TERM, termina todos sus procesos;
  - los intentos fallidos se cuentan en `modelos/intentos/`, asi que un
    corte entre dos intentos ya no da uno de mas;
  - el log de un agente cortado se mueve con su carpeta a `incompletos/`;
  - antes de lanzar comprueba que los agentes ya terminados son del plan:
    pasos, perfil, regla y configuracion.
- `tanda.sh`, `evaluar_tanda.sh` y `reproducir.sh`, igual que el lote,
  tienen todo dentro de `main()`: editarlos mientras corren no cambia lo que
  hacen.
- `config/congelados.txt` lista archivos concretos (`scenarios/*.json`,
  `config/fixed_wing_config.json`, `config/congelados.txt`) en lugar de las
  carpetas enteras, cuyos README bloqueaban las tandas si se corregian, y
  anade `tanda.sh` y `reproducir.sh`.
- Scripts de la matriz archivada, que generaban nombres del plan con 2M
  pasos: pasan a `scripts/archivo/`. `replica_paper.sh` apunta a
  `modelos/archivo_2026-09-23/`, porque habria sobrescrito `datos/replica/`
  con los agentes nuevos.
- `progreso.py` reconoce los fallos declarados, distingue "evaluando" de
  "terminado" y no lista los logs de intentos como agentes.
- Limites de las entradas de accion de la observacion: pasan a
  [-1 - dt, +inf). Tras el primer paso son la suma de los cambios de la
  consigna (`fixed_wing.py`, lineas 821-828), que puede pasar de 1. El
  docstring decia que elevador y aleron eran simetricos y que VecNormalize
  usaba esos limites, cosa que no hace: el elevador va de -30 a 35 y el
  aleron de -32.5 a 32.5, con 0 en el reset (FORMULARIO.md D2).
- Viento de `mroc_severo`: 7.50 m/s en lugar de 7.49. Se convertian
  14.57 kt ya redondeados; ahora se usa 14.5738, de `percentiles.csv`. El
  factor 0.5144 es el `knots2mpers` de PyFly (`dryden.py`, linea 63), y su
  error es 4.4e-5 m/s por nudo, no 9e-6. La media del sostenido es sobre 298
  de los 299 reportes WS: uno no trae viento sostenido.

Comprobado, sin entrenar.

| Prueba | Resultado |
|---|---|
| `tests/verificar.py` | 75/75 con `--csv` (69 sin): semillas, curriculo con llamadas simuladas al callback, F1 por familia, composicion de Holm, las dos ramas de la convencion de desviacion cero, orden del bootstrap, completitud (de mas, incompleto, repetido), F4 frente a `scipy.stats.ttest_rel` con una referencia calculada aparte, y la potencia |
| Montaje del entrenamiento sin `learn` | Observacion (6, 60); semillas de los actores 3000-3500 para la semilla 3; `env_method` del curriculo a traves de `Monitor` y `SemillaDeActor`; `protocolo.json` con los hiperparametros sb3 y la huella del simulador |
| El lote en un clon con un Python falso que solo intercepta `mroc.entrenar_ppo` | (1) una tanda con un fallo que se repite, uno pasajero y un agente cortado de antes: el fallo queda declarado tras 2 intentos, el pasajero termina en el segundo y el cortado se mueve con su log. (2) Al relanzar, los 6 se saltan, sin ninguna llamada de mas. (3) Un modelo de 2M pasos con nombre del plan: no arranca. (4) Una segunda tanda a la vez: no arranca. (5) `kill` al PID del lote: 0 procesos vivos despues. (6) Con un intento fallido ya contado: solo queda uno, y despues el fallo declarado |

### Correcciones de la documentacion y de los comentarios

Sin cambios de codigo que se ejecute: solo texto, comentarios y docstrings.

- Documentos (README, `REPRODUCIR.md`, `datos/README.md`): el plan tal
  como queda (F1 con la media de cada semilla, t pareada en F2 y F4, puntos 11
  a 13), las salidas nuevas del analisis (`conclusiones_f1.csv`,
  `f1_por_escenario.csv`) y `mroc/potencia.py`, las salvaguardas del lote,
  los recuentos de la suite (75 y 69) y `flock` entre las herramientas. La
  ablacion de la seccion 8 se hizo con la observacion del paquete, que no era
  la del paper, y no con una "identica al paper". `viento_procesado.csv`
  ocupa 106 MB (110.845.711 bytes), no 105 ni 109.
- REFERENCIAS_PROTOCOLO.md §9, punto 6: la potencia de F4 que se citaba
  (6-31 % y 22-62 %) era la de Welch; con la t pareada y 3 contrastes es del
  40 al 100 % para 20 puntos, segun la desviacion de las diferencias
  (`python -m mroc.potencia`).
- Potencia: la formula de Cohen (1988) se comprueba con statsmodels y por
  simulacion.
- Comentarios del codigo:
  - `densidad_mroc.py`: 929 m (no "unos 920"); 8.314472 / 0.02896546 =
    287.048 (el comentario decia 287.043; el valor que se usa siempre fue el
    calculado); 273.15 K y la conversion de Fahrenheit, con su fuente
    (NIST SP 811, 2008, seccion 4.2.1.1 y apendice B.8, comprobados en el
    PDF, igual que el factor del inHg); la omision de Z pasa a
    simplificacion declarada, porque el "1e-4" no tenia fuente.
  - `escenarios.py`: la variacion estacional de rho, 1.0469 (abril) a
    1.0518 (octubre), medida con `densidad_mroc`, que la imprime y no la
    guarda.
  - `dryden_mroc.py`: dt = 300 s con la configuracion por defecto de PyFly,
    y 2000 s dentro de gym-fixed-wing.
  - `analisis_mroc.py`: el docstring lista `sensibilidad_rumbo.csv`; el
    corte de 400 min del intervalo de reporte y el techo de 60 kt de la
    racha se marcan como decisiones propias.
  - `evaluar.py`: la cita exacta de la guia de SB3 2.9.0
    (`docs/guide/examples.md`, lineas 440-443).
  - `entrenar_ppo.py`: las citas de [P] §IV.C, completas.

`tests/verificar.py --csv`: 75/75. ruff e interrogate, sin avisos.


## 32. Correcciones de la comprobacion del formulario, antes de la tanda 1 (24 de septiembre de 2026)

`FORMULARIO.md` (24 sep 2026 19:34, seccion 11) registro 28
diferencias sin documentar entre el codigo, sus fuentes y la documentacion.
Tres tocan archivos de `config/congelados.txt` o el protocolo y se corrigen
antes de la primera tanda, para que las 10 semillas se entrenen igual: D19
(§32.1), D12 (§32.2) y D10 (§32.3).

### 32.1 D19: QNH imposibles en la densidad del MROC

Que habia. `mroc/densidad_mroc.py` no filtraba el reglaje altimetrico.
En 2012-2025, 53 de los 129.344 reportes con temperatura, punto de rocio y
QNH tenian un QNH de entre 2.0 y 1693 hPa, que daban densidades de -0.009 a
1.77 kg/m3 y entraban en la media. El viento si tenia su techo de
plausibilidad (40 kt, `REFERENCIAS_PROTOCOLO.md` §10).

Correccion. Se descartan los QNH fuera de los extremos mundiales de la
presion al nivel del mar evaluados por la OMM: 870 hPa (tifon Tip, 12 oct
1979) y 1083.8 hPa por debajo de 750 m (31 dic 1968), tabla *Records of
Weather and Climate Extremes* al 31 jul 2025, p. 1 (OMM, 2025; PDF
descargado de wmo.int el 24 sep 2026). Es una cota con fuente, no un
intervalo mas estrecho elegido a mano, y descarta exactamente los mismos 53
reportes que 950-1050 hPa; el QNH que queda va de 981.4 a 1021.7 hPa.

Efecto. n = 129.291; la densidad media a 100 m pasa de 1.050073 a
1.050216 kg/m3 (+0.014 %), y `RHO_MROC` de 1.0501 a 1.0502
(`mroc/escenarios.py`; regenerados `scenarios/mroc_*.json`,
`control_densidad.json` y `datos/densidad.csv`). En superficie, 1.0608. La
media mensual va de 1.0470 (abril) a 1.0523 (octubre), el mismo 0.5 %.

Ademas (D18, la parte del codigo). El comentario de las constantes
atribuia R, M_a y M_v a la "tabla 1" de Picard et al. (2008); estan en el
texto de la seccion 2.1, pp. 150-151. El docstring de `densidad_aire_humedo`
decia que el efecto de tomar Z = 1 "no se ha cuantificado"; ahora declara
tambien f = 1 y la presion de vapor de Magnus en lugar de la ec. A1.1, y da
el efecto conjunto medido: -0.031 % (1.050216 frente a 1.050540 con la
formula CIPM-2007 completa, ecs. A1.1-A1.4, p. 153; Z medio 0.99964). Punto
a punto: -0.031 % a 22.2 C, 17.6 C de rocio y 897 hPa; -0.041 % con aire
seco a 15 C y 1013.25 hPa.

Comprobacion. `tests/verificar.py`, bloque 6: `RHO_MROC` es la media de
`datos/densidad.csv` redondeada a 4 decimales; bloque 7 (con `--csv`):
`densidad.csv` se reproduce desde `MROC.csv` y no queda ningun QNH fuera de
870-1083.8 hPa. 78/78.

### 32.2 D12: ruido cruzado en las rafagas angulares de Dryden

Que habia. `DrydenGustModel.simulate` (`pyfly/dryden.py`, lineas
191-193) alimenta el filtro de $q_g$ ($H_w$ filtrado) con el ruido de $H_v$
(fila 1), y el de $r_g$ ($H_v$ filtrado) con el de $H_w$ (fila 2). La
MIL-F-8785C (3.7.5, p. 58) define $q_g$ a partir de $w_g$ y $r_g$ a partir
de $v_g$, y en la p. 60 dice: *"u_g, v_g, w_g and p_g shall be considered
mutually independent ... q_g is correlated with w_g, and r_g is correlated
with v_g"*. Los espectros de cada componente eran correctos; fallaba la
correlacion entre componentes. `MROCDrydenGustModel` heredaba `simulate`,
asi que afectaba a todos los escenarios con turbulencia del entrenamiento y
de la evaluacion.

Correccion. `MROCDrydenGustModel.simulate` es una copia del original con
un solo cambio: $H_q$ recibe la fila 2 (la de $H_w$) y $H_r$ la fila 1 (la de
$H_v$). `diff` contra `pyfly/dryden.py` (lineas 158-202, ignorando los finales
de linea CRLF del original): solo cambian esas dos lineas y el comentario que
lo explica.

Efecto medido (10 semillas de 1000 s, $W_{20}$ = 13.2 kt, $h$ = 100 m,
$V$ = 18 m/s): corr($q_g$, $w_g$) pasa de -0.002 a -0.198 y corr($r_g$,
$v_g$) de -0.004 a 0.107; la espuria corr($r_g$, $w_g$), de 0.252 a 0.002.
Las desviaciones no cambian ($q_g$ y $r_g$ en torno a 2.8 grados/s, $p_g$ 4.8
grados/s). $u_g$, $v_g$, $w_g$ y $p_g$ salen identicas bit a bit.

Comprobacion. `tests/verificar.py`, bloque 3: con el ruido de $v_g$ a
cero, en el modelo corregido $r_g$ es nula y $q_g$ no (maximo 0.18 rad/s), y
en el original de PyFly al reves; $u$, $v$, $w$ y $p$ coinciden con el
original.

Limitacion. La replica con `--dryden corregido`
(`mroc/replica_paper.py`) usa `MROCDrydenGustModel`, asi que sus resultados
en `datos/replica/` (`*_corregido_*`) son anteriores a esta correccion. La de
`--dryden original`, la que se compara con [C-res], no cambia.

### 32.3 D10: la perdida del critico del perfil paper

Que habia. El perfil paper fijaba `clip_range_vf=0.2` para recortar el
critico como SB PPO2, pero entrenaba con el `PPO` de SB3, cuya perdida es
`F.mse_loss(R, V_clip)` (`stable_baselines3/ppo/ppo.py`, linea 244, v2.9.0):
solo el termino recortado y sin factor 1/2. La de SB PPO2, con la que
entreno el paper, es `.5 * mean(max((V - R)^2, (V_clip - R)^2))`: fork de
Bøhn, `stable_baselines/ppo2/ppo2.py`, lineas 180-182 (commit `ece376f`,
https://github.com/eivindeb/stable-baselines), y la misma en
hill-a/stable-baselines (lineas 176-178 del commit `45beb24`; esa linea
viene de OpenAI Baselines, `2dd7d30`, 16 nov 2017, y `cliprange_vf` existe
desde `fefff48`, 5 jun 2019, antes del paper). `REFERENCIAS_PROTOCOLO.md` §1
daba la traduccion por exacta. No afecta al perfil sb3, que no recorta y era
entonces el del plan de la tanda 1 (el 25 sep se paso al perfil paper, §34). Si a la ablacion archivada del §8: los agentes
con el perfil paper, frente a los que se adopto sb3, no tenian la perdida de
PPO2.

Correccion. `mroc/critico_ppo2.py`: `PPOCriticoPPO2` hereda de `PPO` y
su `train` es una copia de `PPO.train` de SB3 2.9.0 (`ppo/ppo.py`, lineas
184-300) con esa sola linea sustituida por la de PPO2. `entrenar_ppo.py`
elige la clase por perfil (`CLASES_PPO`: paper, `PPOCriticoPPO2`; sb3,
`PPO`), tambien al continuar (`PPO.load` devolveria un `PPO` y perderia la
perdida). `mroc/evaluar.py` y `mroc/replica_paper.py` siguen cargando con
`PPO.load`: evaluar no llama a `train`. Sin recorte los dos terminos
coinciden y la perdida es 0.5 x MSE, como PPO2 con `cliprange_vf` negativo.
`train/value_loss` registra la perdida nueva, con el factor 1/2, como el
`vf_loss` de PPO2.

protocolo.json. Registra ademas `clase_ppo`, `perdida_critico` (formula
y fuente) y, en `politica`, `net_arch` = `{"pi": [64, 64], "vf": [64, 64]}`
con `actor_y_critico`: dos MLP [64, 64] sin capas compartidas, como la
`MlpPolicy` de SB (`common/policies.py`, lineas 553-555); lo unico comun es el
`FlattenExtractor` de SB3, sin parametros (`torch_layers.py`, lineas 31-41 y
247-248; `policies.py`, 509-511). `mroc/critico_ppo2.py` entra en
`config/congelados.txt`.

Comprobacion. `tests/verificar.py`, bloque 5, cuatro comprobaciones
nuevas:

- las fuentes de `PPO.train` (la del SB3 instalado) y
  `PPOCriticoPPO2.train`, sin comentarios ni lineas en blanco, difieren solo
  en la linea de la perdida: falla si se cambia la version de SB3 sin
  rehacer la copia;
- en Pendulum-v1 (64 pasos, una epoca, un minilote), con $V_{old}$
  desplazado +-1 tras recoger los datos para que el recorte actue en todas
  las muestras, la perdida registrada es 3020.4788 y la de PPO2 calculada
  aparte 3020.4789; sin el max seria 2994.8873 y la de SB3, 5989.7746, que es
  la que registra el `PPO` de SB3 (5989.7744);
- `CLASES_PPO` es la del plan;
- `protocolo()` escribe actor y critico separados y una politica construida
  con `POLICY_KWARGS` lo cumple: [64, 64] en cada red, ningun parametro
  comun y 0 parametros en el extractor.

85/85 con `--csv` (77 sin el). No se entreno nada: el efecto de la perdida
corregida en el aprendizaje lo mide la prueba de los hiperparametros del
paper (§34).

## 33. Revision de las formulas pendientes del formulario y de las cifras de la comprobacion (24 de septiembre de 2026)

Alcance: las cinco formulas del
formulario con algo por comprobar y las cifras de su comprobacion sin
recalcular. Todo contra el PDF de la fuente (paginas impresas; las
ecuaciones, en la imagen de la pagina cuando el texto extraido no bastaba) o
contra el codigo. No cambia ningun archivo congelado.

| Punto | Resultado | Cambio |
|---|---|---|
| Ec. 2.12, signo de $H_q$ y $H_r$ | milf8785c, p. 58, si fija el signo: $q_g=\partial w_g/\partial x$, $r_g=-\partial v_g/\partial x$, la rama superior de MathWorks, *"Continuous Dryden (+q -r)"*. PyFly usa la inferior (`pyfly/dryden.py`, lineas 114-115), pero resta la rafaga angular (`pyfly.py`, 1184-1186), lo que da el mismo efecto (equivalencia propia) | Fuente y nota de la ec. 2.12; seccion 12 |
| Ec. 2.14, factor $\sqrt{\pi/\Delta t}$ | Se deduce de la pagina *Band-Limited White Noise* de MathWorks (varianza = *Noise power* / tc; densidad unilateral π veces menor). hoblit1988, p. 171, imprime $\sqrt{\tau/\eta}$, errata por $\sqrt{\tau/\pi}$. La comprobacion 0.982/0.985/0.992/0.982 se reproduce con las semillas 100-119 (0.983 en p); la atenuacion de p por la interpolacion es 1.5 % (prevista 0.9845), no 1.8 % | Fuente de 2.11 y 2.14; `REFERENCIAS_PROTOCOLO.md` §3 (menores del Dryden) |
| Ec. 5.1, signos del PDF | En el PDF de ICUAS (p. 529) faltan los signos menos de los subindices; el preprint (arXiv v1) los imprime: cinco diferencias, $t-i$ y $t-1-i$. *"all negative rewards in the normalized range of -1 to 0"* esta en la p. 529, no en la 528 | Fuente y nota de la ec. 5.1; `REFERENCIAS_PROTOCOLO.md` §3 |
| Ec. 7.6, exponente de schulman2017 | Errata real en las dos versiones de arXiv (p. 5): $T-t+1$ en las ecs. (10) y (11); lo correcto es $T-t-1$ (la suma truncada y la ec. 14 de schulman2016gae con $k=T-t$) | Nota de la ec. 7.6 |
| Ecs. 10.6-10.7, pagina de walker2011 | p. 193, cita literal (nivel $1-2\alpha$ y el IC al 90 %); p. 194, prueba unilateral; p. 192, superioridad con $\delta$ = 0. El margen de 5 puntos es propio. PDF de PMC (PMC3019319). Ademas, aickin1996, p. 727, da la forma de los p ajustados de Holm | Fuente de 10.6, 10.7 y 10.13; seccion 12 |
| D20, coeficientes del X8 | Las cuatro cifras son correctas; faltaban $C_{Y_0}=C_{l_0}=C_{n_0}$ = 0 y otros sin fuente. El repositorio que enlaza gryte2018 (p. 834, nota 7; github.com/krisgry/x8) justifica $C_{n_r}$, $C_{m_{\delta_e}}$, los tres ceros y $S$; $C_{m_0}$ = 0.018 y $C_{m_\alpha}$ = -0.2524 no tienen fuente. "$C_{m_q}$ con $b$, como gryte2018" es inexacto: solo la ec. (6) impresa usa $b$; su tabla IV y el codigo de los autores usan $c$ | D20 ampliada; notas de las ecs. 1.6 y 1.7; seccion 12 |
| D3, minimo de la recompensa | La conclusion (sin cota inferior) es correcta; el -3.25 no se reproduce (con acciones N(0, 1) el minimo crece con los pasos muestreados) y -1999 es una cota. El espacio de acciones es ±3.4e38 y la recompensa usa la accion sin recortar | Nueva comprobacion en `tests/verificar.py`, bloque 4: acciones alternas ±1 dan -0.701 y ±10, -29.801; nota de la ec. 5.5, D3, `VERIFICACION.md` §8 y `REFERENCIAS_PROTOCOLO.md` §3 |
| Paginas de beard2012 | Todas correctas salvo §6.4.4, pp. 111-113 (no 111-112; la ley del acelerador esta en la p. 113). Los 10 m/s de §20 de este documento estan en ejercicios de las pp. 93, 118 y 143 | FORMULARIO; §20 de este documento |
| Paginas de andrychowicz2021 | Todas correctas (version de ICLR, texto principal). §3.6 no da la formula de la ec. 6.6; el apendice B.4 del preprint describe otro tratamiento | Fuente de la ec. 6.6 |

86/86 con `--csv` (78 sin el).

## 34. Prueba 1.d: los hiperparametros del paper con la observacion corregida (25 de septiembre de 2026)

Diseno y criterio registrados
antes de lanzarla en `REFERENCIAS_PROTOCOLO.md` §1 ("Prueba 1.d", 25 sep
2026 10:33): perfil paper (con la perdida del critico de SB PPO2; `FORMULARIO.md` D10) frente a sb3,
`sin_turbulencia`, regla del curriculo del paper, 5M pasos, semillas 0 y 1,
decidido solo con la ultima fila de `entrenamiento.csv`. Scripts:
`scripts/prueba_1d.sh` y `scripts/decidir_prueba_1d.py`.

Antes de lanzarla. El script corrio entero con 122.880 pasos por agente
(4 a la vez, 661-711 pasos/s por agente) y la regla se probo con registros
sinteticos en sus ocho ramas: gana paper, empate (lo gana paper), paper peor
en una semilla, paper que llega a 1.0 sin el margen de 216.000 pasos, paper
que no llega, sb3 que no llega, sb3 con FALLO y paper con FALLO. El decisor
rechaza los agentes de la prueba corta por su presupuesto.

Ejecucion. 25 sep, de 10:34 a 12:51, sin fallos ni reintentos. Paper,
129,4 y 129,7 min (644 y 643 pasos/s); sb3, 137,5 y 137,2 min (606 y 608
pasos/s).

| Agente | Cambios de nivel | Nivel final | Exito final | Exito a ese nivel: minimo / maximo | Media del ultimo millon |
|---|---|---|---|---|---|
| `ppo_paper_sin_turbulencia_s0` | 0,25 → 0,52 (0,39M) → 1.0 (0,56M) | 1.00 | 0,92 | 0,14 (0,78M) / 0,96 | 0,90 |
| `ppo_sb3_sin_turbulencia_s0` | 0,25 → 0,92 (0,32M) | 0,92 | 0,49 | 0,09 / 0,73 | 0,27 |
| `ppo_paper_sin_turbulencia_s1` | 0,25 → 0,52 (0,52M) → 1.0 (0,70M) | 1.00 | 0,95 | 0,38 (0,91M) / 0,99 | 0,94 |
| `ppo_sb3_sin_turbulencia_s1` | 0,25 → 1.0 (0,32M) | 1.00 | 0,45 | 0,11 / 0,82 | 0,46 |

`DECISION.txt`: PARAR (sb3 con la semilla 0 no termina en nivel 1.0).
Decision (25 sep 2026): el perfil paper para los 60 agentes, con los
motivos de `REFERENCIAS_PROTOCOLO.md` §1.

Resultado.

1. El perfil paper ya no se hunde al llegar a 1.0. El agente fiel de la
   seccion 8 (observacion del paquete, perdida del critico de SB3, 2M) cayo de
   0,55 a 0,03 tras el salto y no se recupero. Los dos de ahora bajan tras el
   salto (0,14 y 0,38) y se recuperan hasta 0,90-0,94 de media en el ultimo
   millon. La causa no se puede separar: cambiaron a la vez la observacion
   (§25-26), la perdida del critico (`FORMULARIO.md` D10, §32.3), el enfriamiento del
   curriculo (§31) y el presupuesto.
2. Con sb3 y la regla del paper, el curriculo puede atascarse. El
   enfriamiento cuenta actualizaciones, no pasos (`CallbackCurriculo`,
   `REFERENCIAS_PROTOCOLO.md` §3): la primera revision llega a las 25
   actualizaciones, 307.200 pasos con sb3 y al menos 19.200 con paper. Con
   paper el nivel sube en cuanto el exito pasa el umbral, y a nivel 0,52 un
   exito por encima de 0,52 ya da 1.0. Con sb3 el exito llega a la primera
   revision con el valor que tenga: 0,46 en la semilla 0, que da el nivel
   0,92; para seguir hace falta mas de un 92 % de exito a ese nivel. No lo
   alcanzo en 4,7M pasos (maximo 0,73) y termino sin haber entrenado a
   dificultad completa. En las 9 realizaciones sb3 de la matriz archivada no
   paso: todas llegaron a 1.0.
3. El sb3 que si llega a 1.0 aprende peor que los paper en esta prueba:
   0,45 de exito final y 0,46 de media en el ultimo millon, frente a
   0,90-0,94.

Limitaciones. Son dos semillas por perfil, en un solo dominio y sin
el conjunto de prueba. La regla progresiva no se probo con el perfil paper.

Cambios del mismo dia, antes de la tanda 1. El perfil paper pasa a ser el
del reentrenamiento: `scripts/lote_reentrenamiento.sh` (perfil, comprobacion
del perfil de los agentes terminados y nombres `ppo_<dominio>_s<n>` y
`ppo_prog_<dominio>_s<n>`), `scripts/evaluar_tanda.sh`, `mroc/progreso.py`,
`mroc/analisis_resultados.py`, `scripts/medir_paralelo.sh`, los comentarios
de `mroc/entrenar_ppo.py` y los nombres de las pruebas sinteticas de
`tests/verificar.py`, sin cambiar el numero de lineas de ningun archivo (las
citas por linea de FORMULARIO.md y de este documento siguen valiendo). 86/86
con `--csv`.

## 35. Reproduccion antes de la tanda 1 desde un clon nuevo, con el lote y la evaluacion de la tanda (25 de septiembre de 2026)

En un clon nuevo del repositorio
local del 25 sep 2026 a las 13:10 (el perfil paper):

| Que | Resultado |
|---|---|
| `scripts/reproducir.sh` | Exit 0 en 3 min 23 s: entorno 12/12; `MROC.csv` descargado de IEM y `sha256sum -c` OK; analisis, densidad y escenarios regenerados sin diferencias con los versionados; 86/86 |
| `scripts/lote_reentrenamiento.sh 0`, real, con `PASOS=60000` en un commit de prueba dentro del clon (lo unico distinto) | Exit 0 en 1 min 52 s: los 6 agentes con los nombres nuevos (`ppo_<dominio>_s0`, `ppo_prog_<dominio>_s0`); cada `protocolo.json` con perfil paper, `PPOCriticoPPO2`, su regla, 60.000 pasos, el commit del clon y sin cambios en los congelados; `COMMIT_ENTRENAMIENTO` escrito. Al relanzar, los 6 se omiten y pasan la comprobacion del perfil |
| `scripts/evaluar_tanda.sh 0` con un Python falso que solo intercepta `mroc.evaluar` (un agente con `FALLO` y otro sin `modelo.zip`) | 5 llamadas: el PID y los 4 agentes entrenados, con sus carpetas, los 7 escenarios y `--salida datos/`; el del `FALLO` y el no entrenado se omiten con su aviso. Al relanzar, ninguna llamada nueva |
| `mroc.evaluar` real con un modelo del perfil paper (`modelos/prueba_1d/ppo_paper_sin_turbulencia_s0`, 5 casos de `sin_turbulencia`) | Carga con `PPO.load` y evalua: 6,5 s. Es un agente de la prueba 1.d, fuera del analisis; se hizo despues de la decision y la salida quedo fuera del repositorio |

No se probo a escala la evaluacion completa (7 escenarios x 100 casos por
controlador), cuyo codigo no cambio; se hizo despues, antes de la tanda 1 (§37).

## 36. Velocidad inicial respecto al aire con viento sorteado (25 de septiembre de 2026, antes de la tanda 1)

Error detectado al revisar los datos antes de la tanda 1 (§37). PyFly calcula `Va = |v - R_bv w - turbulencia|` (`pyfly.py`,
lineas 1376-1393), con `v` la velocidad respecto a tierra en ejes cuerpo. El
muestreador del entorno (`velocity_u`, rangos del curriculo) y los casos de
[C-test] dan esa velocidad para aire en calma, y `_viento_medio_horizontal`
sumaba el viento sorteado sin tocarla: la Va inicial dejaba de ser la
prevista en todos los escenarios con viento.

| Donde | Antes | Despues |
|---|---|---|
| Entrenamiento, nivel 0.25, 400 reinicios: `sin_turbulencia` | Va inicial 14.95-18.16 m/s; objetivo de Va 19.875 en el 100 % | igual |
| Entrenamiento, nivel 0.25: `generico_light` / `mroc_severo` | 8.24-24.94 / 7.74-25.43 m/s; el 24 / 27 % por debajo de 12 m/s; objetivo de Va 19.875 en el 55 / 54 % | 14.96-18.16 m/s; 19.875 en el 100 % |
| Evaluacion, 100 casos de [C-test]: `generico_moderate` / `mroc_extremo` | Va inicial 5.6-42.9 / 6.2-42.1 m/s; error de Va del objetivo hasta 18.0 / 17.2 m/s | Va inicial = la del caso (diferencia < 1e-14); error 2.75-3.25 m/s |
| Evaluacion del PID, 100 casos: `generico_moderate` / `mroc_extremo` | 92 / 92 % (con la correccion desactivada) | 100 / 100 % |

Como lo hicieron los autores. En sus conjuntos con viento
(`test_set_wind_{light,moderate,severe}_step20-20-3.npy`, 300 casos) la Va
del estado es exactamente `|v - R_bv w|` (diferencia maxima 7e-15) y el
objetivo de Va esta a 2.75-3.25 m/s de ella, como en el de sin viento y como
pide [P] §IV.D (*"3-4 m/s deviation from the initial state"*); con el viento
cambia la velocidad respecto a tierra (hasta 22.7 m/s en severe). [P]
entreno sin viento, asi que en entrenamiento no hay referencia; el
comportamiento anterior es el del codigo de los autores con viento activado,
un camino que ellos no ejecutaron.

Correccion. `mroc/env.py`, `_velocidad_respecto_al_aire` (lineas
249-277), llamada desde el gancho del sorteo del viento (lineas 156-163)
solo cuando el viento lo sortea el entorno: la velocidad del estado se toma
respecto al aire y se le suma el viento medio en ejes cuerpo,
`v_suelo = v_aire + R_bv w`, antes de que PyFly calcule Va, alfa y beta. La
turbulencia vale cero al empezar el episodio y no entra en la cuenta. No
consume numeros aleatorios: con la correccion desactivada, el mismo reset da
el mismo viento y la misma turbulencia. Con el viento explicito en el estado
(la replica, `mroc/replica_paper.py`) no se toca nada. Las lineas anteriores
de `mroc/env.py` no cambian de numero.

Comprobado. `tests/verificar.py`, bloque 9 (7 comprobaciones nuevas):
la tabla de arriba, el camino del viento explicito y que el viento y la
turbulencia no cambian; 93/93 con `--csv`. Un entrenamiento real de 12.288
pasos en `mroc_severo` corre (1.055 pasos/s) y el PID en los 100 casos da la
ultima fila de la tabla.

Que cambia y que no. Cambian el entrenamiento de `generico_light` y
`mroc_severo` y la evaluacion de los 6 escenarios con viento; no
`sin_turbulencia` (sin viento), ni la prueba 1.d, que solo uso ese dominio,
ni la replica. Los agentes de la matriz archivada (secciones 9-11)
entrenaron light y MROC con la Va inicial ampliada y se evaluaron sin viento
medio (seccion 14): puede ser parte de por que fallaban sobre todo en Va,
sin que se haya comprobado.

## 37. Revision de los datos y del flujo antes de la tanda 1 (25 de septiembre de 2026)

Hecha antes de lanzar los 60 entrenamientos, para no tener que repetir
ninguno. Se revisaron el entorno y los datos de los escenarios, el pipeline
de entrenamiento, la evaluacion y si los datos bastan para el analisis, y
cada posible error se comprobo antes de corregirlo.
Estado inicial: el del 25 sep 2026 a las 13:50.

| Hallazgo | Si se descubria despues | Que se hizo |
|---|---|---|
| Velocidad inicial respecto a tierra con viento sorteado | reentrenar 40 agentes y reevaluar | Corregido (seccion 36, 25 sep 2026 15:34) |
| `modelo.zip` era lo primero que se guardaba y el lote da el agente por terminado en cuanto existe: un corte en ese momento dejaba un agente incompleto que parecia hecho | reentrenar ese agente a mano | Corregido: se guarda el ultimo, escrito aparte y renombrado (`mroc/entrenar_ppo.py`, lineas 633-638) |
| El log de la evaluacion imprimia siempre "exit 0" (el `$?` de `date`) | nada, pero un fallo pasaba por correcto en el log | Corregido (`scripts/evaluar_tanda.sh`, `evaluar`) |
| La evaluacion, horas despues del entrenamiento, no comprobaba los archivos congelados, no guardaba el commit y no tomaba el bloqueo | reevaluar si se editaba algo entretanto | Corregido: mismas salvaguardas que el lote, el commit en la primera linea de cada log y `modelos/.lote.lock` |
| La turbulencia arranca en cero en cada episodio (0.28-0.48 de la sigma en el primer segundo) | nada si se declara; es PyFly, como en [P] | Declarado (`FORMULARIO.md` D30; `REFERENCIAS_PROTOCOLO.md` §7) |
| `mroc_severo` cuenta 3 reportes VRB que `mroc_tipico` excluye (1 % en el viento medio y en W_20) | nada si se declara | Declarado (`FORMULARIO.md` D31; `REFERENCIAS_PROTOCOLO.md` §7) |
| Defecto latente de `lsim` al encadenar tramos de Dryden | nada: no se activa | Declarado (`FORMULARIO.md` D32) |
| Redaccion: como cuenta el curriculo de [C-train], el presupuesto (5.000.448 frente a 4.999.680 del PPO2 del fork) y "360 actores" (son 60 simuladores) | nada | Precisado en `mroc/entrenar_ppo.py`, `REFERENCIAS_PROTOCOLO.md` §1, §3 y §4, `tests/verificar.py` y §31 |

Las citas nuevas del fork de Bøhn (`ppo2.py`, lineas 323, 352 y 513) se
comprobaron sobre el archivo del commit `ece376f` descargado de GitHub. Las
cifras de D30 y D31 se midieron de nuevo aparte: rms de las rafagas en los
100 casos de `mroc_severo` y, en 2000 s continuos, 1.003 / 1.011 / 1.009
veces la sigma declarada; 3 VRB de 1, 2 y 3 kt entre los 298 eventos.

Comprobado de nuevo, sin cambios: hiperparametros del
modelo construido y perdida del critico (identica a la del fork, lineas
180-182); VecNormalize al guardar y al evaluar; el curriculo en un
entrenamiento real (nivel en los 6 actores, rangos a 0.25 y 1.0); semillas
sin solapes (1740 flujos) y determinismo bit a bit con procesos en paralelo;
presupuesto de 5.000.448 pasos y 20 checkpoints; el lote en un clon (fallos,
cortes, kill, archivos congelados); `MROC.csv` y todas las cifras de los
escenarios recalculadas desde el crudo; densidad, modulo y horizontalidad
del viento; sigma de Dryden; observacion; metricas recalculadas; PID y PPO
ven exactamente lo mismo; evaluacion determinista; conjunto de prueba con el
sha256 del de los autores; el analisis corre sobre datos con la forma real y
da todas sus salidas.

Pruebas de los cambios de esta seccion, en un clon nuevo del
25 sep 2026 a las 15:47: el lote real con 12.288 pasos entrena los 6 agentes con
todos sus archivos y sin restos de `modelo_parcial.zip`; `evaluar_tanda.sh`
con un Python falso escribe el commit en la primera linea de cada log,
reporta el exit 3 de un agente que falla y se niega a arrancar con un
archivo congelado modificado sin commit y con el bloqueo tomado. 93/93 con
`--csv`.

Evaluacion completa a escala (lo unico que no se habia ejecutado entero):
el PID y el agente `modelos/prueba_1d/ppo_paper_sin_turbulencia_s0` en los 7
escenarios x 100 casos, con `mroc.evaluar`, dos procesos a la vez. Los dos
terminan sin error: 700 filas cada uno, 100 casos por escenario, sin
repetidos, `success_all` igual a terminar en exito y las mismas semillas por
caso en los dos. PID, 423 s: 99-100 % en los 7. PPO, 654 s: 94-97 %, con
todos los fallos por tiempo en cabeceo. El agente es de la prueba 1.d y no
entra en el analisis; la salida quedo fuera del repositorio. Con 11 min por
agente en un proceso, la evaluacion de una tanda (18 agentes y el PID, hasta
24 a la vez) deberia llevar del orden de 15-25 min.

Determinismo frente a la prueba 1.d. Con el codigo actual,
`sin_turbulencia`, semilla 0 y 30.720 pasos reproducen bit a bit las
primeras 40 actualizaciones de `modelos/prueba_1d/ppo_paper_sin_turbulencia_s0`:
`entrenamiento.csv` sin la columna de segundos y las 14 columnas de
`train/` y `rollout/` de `metricas_ppo/progress.csv` (perdidas, entropia, KL,
std, varianza explicada, recompensa). Por eso la tanda 1 debia dar los agentes
`ppo_sin_turbulencia_s0` y `_s1` identicos a los de la prueba, y los dio (§41 y §42).

Operativo, para las cuatro tandas: no actualizar el sistema. `.venv`
usa el Python del sistema (`/usr/bin/python3.14`), y un `pacman -Syu` podria
cambiarlo entre tandas (una 3.14.x nueva solo da un aviso en
`comprobar_entorno.py`). Tampoco correr `mroc.evaluar` sin `--salida`
mientras duren: escribe en `datos/`, y la tanda daria por hecho, por
ejemplo, el PID.

Checkpoints: los checkpoints (`ckpt_<n>_steps.zip`, cada
249.996 pasos) no se evaluan directamente con `mroc/evaluar.py`; una curva de
aprendizaje en el conjunto de prueba necesitaria un script (no congelado) que les ponga al
lado la configuracion del agente. No falta ningun dato del entrenamiento.

## 38. La condicion severa de [P], solo descriptiva (25 de septiembre de 2026, antes de la tanda 1)

Que cambia. Se anade el escenario `generico_severe`, la cuarta condicion
de [P]: W_20 = 45 kt (el preset `severe` de PyFly), viento medio de 23 m/s
([P] §IV.D) y rho = 1.225. Se evalua como los demas, con los mismos 100
casos y las mismas semillas por caso, y sale en las tablas por escenario
(`f1_por_escenario.csv`, `tabla_descriptiva.csv`, `resumen_semillas.csv`,
`exito_por_rango.csv`), pero no entra en F1-F4, en el analisis secundario ni
en las medias de `variabilidad_reglas.csv`. El entrenamiento no cambia: los
tres dominios siguen siendo los mismos.

Por que. Al contrastar la memoria (version del 25 sep 2026 20:48) con el
codigo se vio que se evaluaban tres de las cuatro condiciones de [P] y que
el motivo de dejar fuera la severa no constaba en ningun sitio: la seleccion
venia del planteamiento inicial del 14 sep 2026. La severa es la unica
condicion de la Tabla III en la que el RL supera al PID a la vez en exito y
en variacion de control (en exito lo supera en las cuatro); sin ella, la
evaluacion podia leerse como una seleccion favorable al PID. Va como
descriptiva porque dentro de F1 o F4 no daria ninguna conclusion sobre ella
(solo cambiaria la media de los escenarios), porque queda muy por encima del
rango del MROC y porque asi el plan registrado no cambia. Motivos completos:
`REFERENCIAS_PROTOCOLO.md` §9, punto 14.

Orden. Primero la decision, registrada como punto 14 del plan el
25 sep 2026 a las 21:03, sin haber evaluado nada con la severa; despues
la implementacion y las comprobaciones de esta seccion. Ningun agente del
plan estaba entrenado y la tanda 1 no se habia lanzado.

Implementacion, sin mover ninguna linea citada por numero. Los archivos
tocados estan en `config/congelados.txt`; como la tanda 1 no habia empezado,
basta con registrar el cambio.

| Archivo | Cambio |
|---|---|
| `mroc/dryden_mroc.py` | `ESCENARIOS["generico_severe"]` al final del archivo, aparte del diccionario (cuyas lineas 220-248 cita FORMULARIO.md) |
| `scenarios/generico_severe.json` | Nuevo, generado con `python -m mroc.escenarios --salida scenarios/ --celda-control`; los otros 7 salen identicos |
| `scripts/evaluar_tanda.sh` | La lista de escenarios y el comentario de cabecera, en su sitio |
| `mroc/analisis_resultados.py` | `ESCENARIOS_DESCRIPTIVOS` y `solo_familias` en una seccion nueva antes de `main` (la ultima linea citada es la 660); `analisis_principal`, `analisis_secundario` y `variabilidad_por_regla` los quitan en su primera linea de datos, y el docstring y los comentarios dicen "los escenarios de las familias", reescritos en su sitio. `main` avisa de los escenarios solo descriptivos |
| `tests/verificar.py` | Recuentos de escenarios (6 con turbulencia, 8 en total) y viento de 23 m/s, en su sitio; bloque 10 nuevo antes de `main` |

Comprobado.

- `tests/verificar.py --csv`: 101/101 (las 93 de antes y 8 del bloque 10):
  el escenario tiene W_20 45 kt, 23 m/s, rho 1.225 y turbulencia; el JSON
  versionado es el que se genera; W_20 = 45 kt reproduce el preset `severe`
  de PyFly en u, v, w y p con el mismo ruido; `evaluar_tanda.sh` evalua los
  8 escenarios de `scenarios/`; con datos inventados en los que la severa es
  muy distinta del resto (PID al 5 %, agentes al 99 %), F1-F4, el secundario
  y `variabilidad_reglas` salen identicos a los calculados sin ella, y la
  severa sale en `f1_por_escenario` y `resumen_semillas`.
- Las tres comprobaciones de la exclusion fallan si se vacia
  `ESCENARIOS_DESCRIPTIVOS`, como deben.
- `python -m mroc.analisis_resultados` entero, con datos inventados de los
  61 controladores en los 8 escenarios (fuera del repositorio): corre, avisa
  de que `generico_severe` es solo descriptivo y da todas sus salidas. Las
  familias del principal tienen el tamano del punto 8 (F1 12 y 6, F2 28 y
  28, F3 36 y 36, F4 3 y 3); la severa no aparece en el principal ni en el
  secundario y si en las cuatro tablas por escenario.
- El PID en `generico_severe`, 100 casos, con `mroc.evaluar` y la salida
  fuera de `datos/` (para que la tanda no lo de por evaluado): 66 s, 100 %
  de exito (alabeo, cabeceo y Va, 100 % cada uno) y variacion de control de
  0.972 s⁻¹. Como referencia, en la replica con el conjunto `severe` de los
  autores el PID acierta el 84 % (§16) y en la Tabla III el 86 %, con
  1.117 s⁻¹. No se ha analizado de donde sale la diferencia: los protocolos
  difieren en los casos (`wind_none` con la Va inicial respecto al aire,
  §36), en la semilla por caso, en el Dryden corregido a 18 m/s y en el
  viento horizontal. Consecuencia: con este protocolo el PID
  acierta el 99-100 % en los 8 escenarios (§37 y esta seccion), asi que no
  hay ninguna condicion en la que falle de forma apreciable.
- Coste: unos 66 s mas por controlador con el PID y unos 90 s con un agente
  (§37: 654 s en 7 escenarios); la evaluacion de una tanda pasa de 15-25 a
  unos 17-29 min.

Que no cambia. El entrenamiento (ningun archivo del entrenamiento ni
dominio cambia), el determinismo frente a la prueba 1.d (`sin_turbulencia`
no se toca), la replica, los 7 escenarios anteriores, los contrastes y las
familias de Holm (punto 8) y la potencia declarada (punto 13).


## 39. Diagnostico: por que el PID acierta mas con este protocolo que con el de los autores (25 de septiembre de 2026, antes de la tanda 1)

Pregunta. Con el protocolo de este trabajo el PID acierta el 99-100 % en
moderada y en severa (§37 y §38); con los casos de los autores, en la
replica, el 92-93 % y el 84-85 % (§16), y en la Tabla III el 87 y el 86 %.
Descartado ya: la correccion del Dryden (en la replica deja al PID en 92 y
85 %), el bucle de evaluacion (§16) y la configuracion del entorno (la del
paquete y `config/fixed_wing_config.json` solo difieren en la observacion,
que el PID no usa). Los cuatro conjuntos de los autores tienen los mismos
objetivos de alabeo y cabeceo; cambian las velocidades (en severa, Va
inicial de 24 a 28 m/s). En la replica, los fallos del PID en severa no se
concentran en los objetivos de Va altos (93.5 % de exito con objetivo por
encima de 28 m/s, 81 % por debajo).

Diseno, registrado antes de ejecutarlo. Solo el PID, deterministico; no
se evalua ningun agente. Factorial completo de cuatro factores, cada uno con
el valor de los autores (A) o el de este trabajo (P), en moderada y en
severa: 2 x 16 evaluaciones de 100 casos. W_20 del preset (30 / 45 kt),
rho 1.225, Dryden corregido, bucle con la referencia en cada paso y semilla
10000 + indice en todas.

| Factor | A (autores, replica) | P (este trabajo) |
|---|---|---|
| Casos (estado inicial y objetivo) | los de la condicion ([C-test-cond]) | los de `wind_none` ([C-test]), con el mismo indice |
| Viento medio | el vector del caso de la condicion (siempre del noreste, casi horizontal) | horizontal, modulo de la condicion y direccion uniforme sorteada con la semilla del caso |
| Ruido de Dryden | el guardado en el caso (`turbulence_noise`) | sembrado con la semilla del caso |
| Velocidad nominal del Dryden | 25 m/s | 18 m/s |

En todas, la Va inicial es la del caso respecto al aire (§36): con viento
explicito se da v_suelo = v_aire + R_bv w; con el sorteado lo hace el
entorno. Dos controles de la herramienta: AAAA debe dar lo que la replica
con el Dryden corregido (92 y 85 %) y PPPP lo que la evaluacion de este
trabajo, caso a caso en severa (100 %, §38). Si alguno no sale, el
diagnostico no vale.

Limitaciones. No hay regla de decision: el resultado dice que factor
lleva al PID de un nivel al otro. Si se decide cambiar algo de la
evaluacion, se registra aparte y antes de evaluar ningun agente.
`mroc/diagnostico_pid.py`; salidas en `datos/diagnostico_pid/`.

Resultado (`python -m mroc.diagnostico_pid`, 7 min con 16 procesos;
`datos/diagnostico_pid/resumen.csv` y `casos.csv`). Exito del PID (%), por
combinacion de casos, viento, ruido y velocidad nominal:

| Casos | Viento, ruido y V_a (las 8 combinaciones) | Moderada | Severa |
|---|---|---|---|
| A (los de la condicion) | AAA ... PPP | 92-93 | 88-90 |
| P (los de `wind_none`) | AAA ... PPP | 100 en las 8 | 100 en las 8 |

Todo el efecto esta en los casos. El viento, el ruido y la velocidad
nominal del Dryden mueven el exito como mucho 2 puntos; con los casos de
`wind_none` el PID acierta el 100 % en las 16 combinaciones.

Controles. PPPP reproduce la evaluacion de este trabajo caso a caso (los
100 episodios con los mismos pasos y la misma variacion de control que en
§38). AAAA reproduce caso a caso la replica con el Dryden corregido y el
bucle correcto (92 y 88 %, los 100 episodios con los mismos pasos;
comprobado con `mroc.replica_paper --dryden corregido --bucle correcto`, con
la salida fuera del repositorio). El 85 % en severa que el diseno daba como
referencia era con el bucle de los autores (`c_eval`), que arrastra el
objetivo del episodio anterior en el primer paso (§15): con el Dryden
corregido eso cambia 5 casos en severa. El diagnostico es valido; lo
que estaba mal elegido era la referencia del diseno.

Por que los casos de los autores son mas dificiles. Los cuatro conjuntos
tienen los mismos alabeos y cabeceos iniciales y los mismos objetivos de
alabeo y cabeceo; cambian la velocidad y el viento. En los conjuntos con
viento, el avion arranca con el aire entrando muy inclinado: medidos en el
simulador justo despues del reinicio (PyFly calcula alfa y beta con la
velocidad y el viento del caso), alfa va de -59 a 41 grados y beta de -59 a
28 en moderada, y alfa de -76 a 58 y beta de -68 a 42 en severa, frente a
-16 a 13 y -13 a 15 grados en `wind_none` (y en todas las combinaciones con
los casos de este trabajo). La Tabla I de [P] da ±26 grados para alfa y beta
iniciales, y el entrenamiento recorre ±25.4 y ±26 (§24). Arrancan con alfa o
beta por encima de 26 grados 41 casos de moderada y 59 de severa, y ahi
estan todos los fallos:

| Condicion (AAAA) | Exito con alfa y beta dentro de ±26° | Exito fuera | Fallos fuera de ±26° |
|---|---|---|---|
| Moderada | 100 % (59 casos) | 80.5 % (41) | 8 de 8 |
| Severa | 100 % (41) | 79.7 % (59) | 12 de 12 |

Los alfa y beta escritos en el estado de los casos de los autores no son
estos: no cuadran con sus propias velocidades (en severa llegan a ±150
grados) y el simulador no los usa, porque los recalcula al reiniciar. Con los
escritos saldrian 28 y 53 casos fuera de rango y 11 de 12 fallos en severa. No se sabe como se generaron esos casos: el generador no
esta en el repositorio de los autores (§18) y [P] no describe estos
arranques; dice que los objetivos se generan a 20-30 grados y 3-4 m/s del
estado inicial, y su curriculo termina en *"the entirety of Table I"*.

Que quiere decir.

- Con el protocolo de este trabajo todos los casos quedan dentro de la
  Tabla I (la velocidad del caso sin viento se toma respecto al aire, §36),
  y el PID acierta el 99-100 % en los 8 escenarios. Con los casos de los
  autores solo falla en arranques con alfa o beta fuera de su propia Tabla
  I. Las dos cosas son coherentes: dentro de la Tabla I el PID acierta el
  100 % con cualquiera de los dos protocolos. El viento medio (su direccion
  y su inclinacion) no influye: con los casos de los autores, cambiarlo por
  el horizontal en cualquier direccion deja el exito igual (AAAA y APAA: 92
  y 92 % en moderada, 88 y 88 % en severa).
- Consecuencia para el analisis registrado: con el PID en el 99-100 %, un
  PPO no puede quedar por encima en exito; en F1, "supera" es practicamente
  imposible y lo informativo sera "iguala" o "no concluyente" en exito y la
  comparacion de suavidad.
- Nada de esto cambia por si solo el protocolo: la evaluacion con los casos
  de los autores se registro aparte, antes de evaluar ningun agente (§40).

## 40. Evaluacion descriptiva con los casos de los autores: implementacion (26 de septiembre de 2026, antes de la tanda 1)

Implementa el punto 15 del plan (`REFERENCIAS_PROTOCOLO.md` §9, registrado
el 25 sep 2026 a las 21:55, antes de escribir el codigo): el PID y
los 60 agentes se evaluan, ademas, sobre los casos de `light`, `moderate` y
`severe` de [C-test-cond] tal cual, con la combinacion AAAA de §39. Solo
descriptivo.

| Archivo | Que hace |
|---|---|
| `mroc/evaluar_casos_autores.py` | Un controlador en las tres condiciones con `mroc/replica_paper.py` (`--dryden corregido --bucle correcto`); anade a cada caso alfa y beta al arrancar, calculados de la velocidad del caso respecto al aire, y si quedan fuera de ±26 grados (Tabla I de [P]) |
| `scripts/evaluar_casos_autores.sh` | Copia de `scripts/evaluar_tanda.sh` con sus salvaguardas (congelados sin cambios, `modelos/.lote.lock`, commit en la primera linea del log, codigo de salida real, un proceso por agente, 24 a la vez, fallos declarados y agentes sin entrenar omitidos); salida en `datos/casos_autores/`. Se ejecuta al terminar cada tanda |
| `mroc/analisis_casos_autores.py` | Tabla descriptiva por tipo de agente y condicion (media, minimo y maximo sobre las semillas), dentro y fuera de la Tabla I, con [C-res] (calculado de los archivos de los autores: PID 100 / 93 / 83, RL_MLP 100 / 97 / 91, RL_CNN 100 / 100 / 97) y la Tabla III al lado. Exige los 60 agentes o su `FALLO` (0 %); con `--parcial`, los que haya |

Congelados en `config/congelados.txt` antes de la tanda 1: los dos de la
evaluacion (`mroc/evaluar_casos_autores.py` y `scripts/evaluar_casos_autores.sh`;
el analisis, como `mroc/analisis_resultados.py`, no) y, por depender de ellos,
`mroc/replica_paper.py` y `mroc/diagnostico_pid.py`. La
lista admite comentarios en cualquier linea: la leen `grep -vE` en los
scripts y `archivos_congelados` en `mroc/entrenar_ppo.py`.

Comprobado.

- `tests/verificar.py --csv`, bloque 11: 107/107. Alfa y beta
  calculados del caso son los que tiene el simulador tras el reinicio en los
  300 casos (diferencia < 1e-6 grados); el PID reproduce caso a caso la
  combinacion AAAA de `datos/diagnostico_pid/casos.csv` en los 8 primeros
  casos de moderada y severa; el analisis rechaza un agente que falta sin
  `FALLO`, cuenta con 0 % uno con `FALLO` y da 21 filas (PID y 6 tipos en 3
  condiciones) con 10 semillas por tipo y las referencias; los scripts estan
  congelados. La primera version de esa comprobacion suponia mal cual es el
  ultimo agente de la lista y fallaba; se corrigio la prueba, no el codigo.
- `scripts/evaluar_casos_autores.sh 0`, real, el 26 sep 2026 a las
  02:48: sin agentes entrenados, omite los 6 con su aviso y evalua el PID en
  5 min (log con el commit en la primera linea, exit 0). PID: 100, 92 y
  88 % en ligera, moderada y severa, identico caso a caso (exito y pasos,
  100 de 100) a AAAA en moderada y severa. Relanzado, lo omite ("ya
  evaluado"). `datos/casos_autores/eval_pid_*.csv` queda versionado: es la
  evaluacion del PID de este punto, con el codigo congelado.
- Arrancan fuera de ±26 grados 5 casos de ligera, 41 de moderada y 59 de
  severa. El PID acierta el 100 % dentro en las tres, y fuera el 100, 80.5 y
  79.7 %.
- El camino del PPO, con el agente `modelos/prueba_1d/ppo_paper_sin_turbulencia_s0`
  (perfil paper, fuera del analisis) en los 12 primeros casos de cada
  condicion: carga su configuracion y su `vecnormalize.pkl` y evalua sin
  error, 1.3 s por caso. La salida quedo fuera del repositorio.
- `mroc.analisis_casos_autores --parcial` sobre los datos reales del PID:
  corre y da sus columnas.

Coste medido. Unos 5 min el PID y unos 6-7 min cada agente en un
proceso (300 casos); con 19 procesos a la vez, unos 10-15 min por tanda de
18 agentes, y del orden de 7 h de CPU para los 60 (la estimacion del 25 sep,
5-6 h, se quedaba corta).

## 41. Tanda 1, semilla 0: entrenamiento, evaluaciones y revision de integridad (26 de septiembre de 2026)

La tanda 1 se hace por semillas (`scripts/tanda.sh 0`, luego 1 y 2), no con
las tres a la vez, para repartirla en tramos de unas 3 h. Da los mismos
agentes: el entrenamiento es determinista con cualquier numero de agentes en
paralelo (§37). Los archivos congelados quedan fijados el 26 sep 2026 a las 02:55
(`modelos/COMMIT_ENTRENAMIENTO`).

Tiempos. Entrenamiento de los 6 agentes a la vez, de 12:02 a 14:43: 2 h
37 min a 2 h 41 min por agente (la medida corta daba 2,6 h). Evaluacion
principal, de 14:43 a 15:11: 28 min (PID 11 min; agentes 17-28 min, siete
procesos a la vez; se estimaban 17-29 min por tanda de 18). Evaluacion con
los casos de los autores (`scripts/evaluar_casos_autores.sh 0`, el PID ya
estaba), de 15:11 a 15:23: 7.5-11.5 min por agente.

Revision de integridad (solo integridad, sin
comparar agentes: el analisis va con las 10 semillas):

| Comprobacion | Resultado |
|---|---|
| Determinismo | `ppo_sin_turbulencia_s0` es identico bit a bit a `modelos/prueba_1d/ppo_paper_sin_turbulencia_s0`: `entrenamiento.csv` sin la columna de segundos (6511 filas), las 14 columnas `train/` y `rollout/` de `metricas_ppo/progress.csv` y los 13 tensores de la politica en `modelo.zip`. `_s1`, con la semilla 1, en §42 |
| Fallos | Ninguno: los 6 terminaron al primer intento (exit 0), sin `FALLO` ni `modelos/incompletos/` |
| Curriculo | Los 6 terminan en el nivel 1.0 |
| Procedencia | Los 6 con 5.000.448 pasos, perfil paper, su regla (3 paper, 3 progresiva), los archivos congelados de este repositorio y `cambios_sin_commit_en_congelados: false` en `protocolo.json`; las evaluaciones, con el mismo codigo (primera linea de cada log) |
| PID | 99-100 % en los 8 escenarios (99 % en `mroc_tipico`, 100 % en el resto), como en §37-38; en `generico_severe`, 100 % y 0.972 s⁻¹, lo mismo que en §38 |
| Fallos por Va en agentes con viento | No: en los 6 agentes, como mucho 10 de los fallos de un agente tienen la Va fuera de banda; casi todos son de cabeceo, como en el agente de la prueba 1.d (§37). El sintoma del defecto de §36 no aparece |
| Evaluacion con los casos de los autores | Los 6 agentes con sus 300 casos (100 por condicion), sin duplicados, exit 0; `mroc.analisis_casos_autores --parcial` corre |

Datos versionados: `datos/eval_pid_*`, `datos/eval_ppo*_s0_*` y
`datos/casos_autores/eval_ppo*_s0_*`.

## 42. Tanda 1, semillas 1 y 2: entrenamiento, evaluaciones y revision de integridad (27 de septiembre de 2026)

Las dos semillas de una vez, con la evaluacion con los casos de los autores
encadenada: `scripts/tanda.sh 1 2 && scripts/evaluar_casos_autores.sh 1 2`,
lanzado a las 01:34. Entrenamiento y evaluaciones con los mismos archivos de
`config/congelados.txt` que la semilla 0 (`git diff`, la misma comprobacion
que hace el lote antes de arrancar). Con esto la tanda 1 (semillas 0, 1 y 2, 18 agentes) queda
completa.

Tiempos. Entrenamiento de 01:34 a 07:16 (5 h 42 min): los 9 primeros a la
vez, 3 h 34 min a 3 h 40 min por agente (`tiempo.csv`; con 6 a la vez, en la
semilla 0, eran 2 h 40 min); los 3 `ppo_prog_*_s2`, que entraron a las
05:08-05:11 con la CPU casi libre, 2 h 04-05 min. Evaluacion principal, de
07:16 a 07:53: 37 min (el PID ya estaba y se omitio; agentes 17,5-37 min,
los 12 a la vez). Evaluacion con los casos de los autores, de 07:53 a 08:11:
18 min (8,7-18 min por agente, los 12 a la vez).

Incidente: un intento cortado con SIGKILL. A las 02:38:24,
`ppo_prog_generico_light_s1` termino con exit 137 (128 + 9, SIGKILL) tras
1.569.024 pasos; tres de sus seis actores dejaron en el log un
`ConnectionResetError`, consecuencia de la muerte del proceso principal. No
se identifico la causa: el journal de esa hora no tiene ningun aviso del OOM
killer del kernel ni de `systemd-oomd`, y la maquina no estaba en uso. El
lote hizo lo previsto: movio el intento, con su log, a
`modelos/incompletos/ppo_prog_generico_light_s1_20260927_023824/`, guardo una
copia del log en `modelos/entrenar_ppo_prog_generico_light_s1_intento1.log`
y lo entreno de nuevo desde cero (02:38-05:54, exit 0). No alargo la tanda:
la segunda oleada termino despues, a las 07:16. Los archivos del intento
cortado se conservan.

El plan 11 (`REFERENCIAS_PROTOCOLO.md` §9) separa el corte externo, que no
cuenta como intento, del error del programa, que tiene un solo reintento. El
lote solo ve el codigo de salida, asi que un SIGKILL al proceso de Python lo
cuenta como intento fallido (`modelos/intentos/`, que se borra al terminar
bien). Aqui no cambia nada, porque el segundo intento termino; solo habria
importado si tambien hubiera fallado: se habria declarado el `FALLO` con un
intento de menos. El agente es el mismo que da un entrenamiento sin corte:
el tramo comun de los dos intentos es identico (`entrenamiento.csv` sin la
columna de segundos, 2043 filas, hasta el paso 1.569.024).

Revision de integridad (solo integridad, sin
comparar agentes: el analisis va con las 10 semillas):

| Comprobacion | Resultado |
|---|---|
| Determinismo | `ppo_sin_turbulencia_s1` es identico bit a bit a `modelos/prueba_1d/ppo_paper_sin_turbulencia_s1`: `entrenamiento.csv` sin la columna de segundos (6511 filas), las 14 columnas `train/` y `rollout/` de `metricas_ppo/progress.csv` y los 13 tensores de la politica en `modelo.zip`. Con `_s0` (§41), los dos agentes de la prueba 1.d se reproducen bit a bit, como preveia §37 |
| Fallos | Ninguno declarado: sin `FALLO`, y los 12 con todos sus archivos (`modelo.zip`, `vecnormalize.pkl`, `curriculo.json`, `fixed_wing_config.json`, `progress.csv` y los dos logs de evaluacion). Un intento cortado con SIGKILL, reentrenado (arriba) |
| Curriculo | Los 12 terminan en el nivel 1.0 |
| Procedencia | Los 12 con 5.000.448 pasos, perfil paper, su regla (6 paper, 6 progresiva), los archivos congelados de este repositorio y `cambios_sin_commit_en_congelados: false` en `protocolo.json`; las dos evaluaciones de cada agente, con el mismo codigo (primera linea del log) |
| PID | No se volvio a evaluar: los dos scripts lo omiten porque ya tenia resultados, y `datos/eval_pid_*` y `datos/casos_autores/` del PID no cambiaron (`git status`). Vale lo de §41 |
| Fallos por Va en agentes con viento | No: como mucho 23 de los 800 casos de un agente tienen la Va fuera de banda (`ppo_generico_light_s1`, de sus 58 fallos) y 21 (`ppo_mroc_severo_s2`, de 158); en los otros 10, entre 0 y 4. Casi todos los fallos son de cabeceo, salvo en `ppo_prog_sin_turbulencia_s1` y `ppo_sin_turbulencia_s2`, donde la mayoria son de alabeo (253 de 327 y 182 de 293). Todos llegan al final del episodio (terminacion `steps`), ninguno por una restriccion. El sintoma del defecto de §36 no aparece |
| Evaluacion con los casos de los autores | Los 12 agentes con sus 300 casos (100 por condicion), sin duplicados, exit 0; `mroc.analisis_casos_autores --parcial` corre |

Datos versionados: `datos/eval_ppo*_s[12]_*` y
`datos/casos_autores/eval_ppo*_s[12]_*` (48 archivos).

## 43. Reproduccion desde un clon nuevo tras la tanda 1 (27 de septiembre de 2026)

Registrada el 28 de septiembre de 2026 a partir del log de la ejecucion. Clon
nuevo del
repositorio local del 27 sep 2026 a las 12:41, con `scripts/reproducir.sh`.

| Paso | Inicio | Resultado |
|---|---|---|
| 1. Entorno (`setup.sh` con el lock) | 12:47:35 | Python 3.14.7, torch 2.14.0+cpu y fixed-wing-gym en el commit del lock (`877e4ba`); 12/12 comprobaciones del entorno; entorno identico a `requirements.lock.txt` |
| 2. METAR del MROC | 12:48:25 | Descargados de IEM (1955-01-01 a 2026-09-10) al primer intento; sha256 `460f002728eb595d8368c1e45b3dc2173fa486d7af6a934abe7648de64378540`, identico a `datos/MROC.csv.sha256` |
| 3. Analisis, densidad y escenarios | 12:49:49 | Los 8 escenarios escritos; salidas identicas a las versionadas |
| 4. `tests.verificar --csv` | 12:49:56 | 107/107 |
| Fin | 12:51:24 | Exit 0; 229 s (3 min 49 s) en total |

Sustituye como ultima reproduccion completa a la de la seccion 35 (3 min 23 s,
86/86, 25 sep 2026 13:10). Como aquella, no incluye entrenamiento
ni evaluacion.

## 44. Tanda 2, semillas 3, 4 y 5: entrenamiento, evaluaciones y revision de integridad (28 de septiembre de 2026)

Las tres semillas de una vez, con la evaluacion con los casos de los autores
encadenada: `scripts/tanda.sh 3 4 5 && scripts/evaluar_casos_autores.sh 3 4
5`, lanzado a las 00:24. Entrenamiento y evaluaciones con los mismos archivos de
`config/congelados.txt` que la tanda 1 (la comprobacion del lote antes de
arrancar; tambien `scripts/comprobar_entorno.py`, 12/12).

Tiempos. Entrenamiento de 00:24 a 08:01 (7 h 37 min), en dos oleadas de 9
agentes a la vez: 3 h 33-41 min por agente, y 3 h 19 min los dos repetidos
tras el corte, que terminaron con menos agentes a la vez (`tiempo.csv`: unos
420 pasos/s, frente a unos 380 los demas).
Evaluacion principal, de 08:01 a 08:36: 35 min (el PID ya estaba y se omitio).
Evaluacion con los casos de los autores, de 08:36 a 08:54: 18 min. En total,
8 h 30 min, lo estimado.

Incidente: dos intentos cortados. A las 04:40:34 y 04:42:29,
`ppo_prog_sin_turbulencia_s4` y `ppo_prog_generico_light_s4` terminaron con
exit 1, a los 1.081.344 y 1.079.808 pasos. En los dos, el proceso principal
se quedo sin respuesta de uno de sus actores (`EOFError` y `ConnectionResetError`
en `subproc_vec_env.py`), sin traza de error del actor, que murio en seco. No
se identifico la causa: el journal de esa hora no tiene avisos del OOM killer
del kernel ni de `systemd-oomd`, no hay volcados de memoria de Python
(`coredumpctl`), quedaban unos 32 GB de memoria libres, el swap estaba sin
usar y la maquina no estaba en uso. Es el mismo tipo de corte que el SIGKILL
de §42. El lote hizo lo previsto: movio cada intento a
`modelos/incompletos/` (`..._20260928_044034` y `..._20260928_044229`),
guardo el log en `modelos/entrenar_<agente>_intento1.log` y lo entreno de
nuevo desde cero (04:40-07:59 y 04:42-08:01, exit 0). El tramo comun de cada
intento cortado con su repeticion es identico (`entrenamiento.csv` sin la
columna de segundos: 1408 y 1406 filas). Como en §42, el lote conto cada corte
como un intento; solo habria importado si el segundo tambien hubiera fallado.

Revision de integridad (solo integridad, sin
comparar agentes: el analisis va con las 10 semillas):

| Comprobacion | Resultado |
|---|---|
| Fallos | Ninguno declarado: sin `FALLO`, y los 18 con todos sus archivos (`modelo.zip`, `vecnormalize.pkl`, `curriculo.json`, `fixed_wing_config.json`, `metricas_ppo/progress.csv`, `protocolo.json`, `entrenamiento.csv`, `tiempo.csv` y los dos logs de evaluacion). Dos intentos cortados, reentrenados (arriba) |
| Curriculo | Los 18 terminan en el nivel 1.0 |
| Procedencia | Los 18 con 5.000.448 pasos, perfil paper, su regla (9 paper, 9 progresiva), los archivos congelados de este repositorio y `cambios_sin_commit_en_congelados: false` en `protocolo.json`; las dos evaluaciones de cada agente, con el mismo codigo (primera linea del log) |
| PID | No se volvio a evaluar: los dos scripts lo omiten porque ya tenia resultados, y `datos/eval_pid_*` y los del PID en `datos/casos_autores/` no cambiaron (`git status`). Vale lo de §41 |
| Fallos por Va en agentes con viento | No: como mucho 29 de los 800 casos de un agente tienen la Va fuera de banda (`ppo_prog_mroc_severo_s5`, que solo falla por Va: 29 fallos) y 10 (`ppo_prog_mroc_severo_s3`, de 40); en los otros 16, entre 0 y 2. En los demas, casi todos los fallos son de cabeceo; ninguno de alabeo. Todos llegan al final del episodio (terminacion `steps`), ninguno por una restriccion. El sintoma del defecto de §36 no aparece |
| Evaluacion con los casos de los autores | Los 18 agentes con sus 300 casos (100 por condicion), sin duplicados, exit 0; `mroc.analisis_casos_autores --parcial` corre (con la salida fuera del repositorio) |

Datos versionados: `datos/eval_ppo*_s[345]_*` y
`datos/casos_autores/eval_ppo*_s[345]_*` (72 archivos). Con esto hay 36 de los
60 agentes.

## 45. Tanda 3, semillas 6, 7 y 8: entrenamiento, evaluaciones y revision de integridad (28 de septiembre de 2026)

`scripts/tanda.sh 6 7 8 && scripts/evaluar_casos_autores.sh 6 7 8`, lanzado el
28 sep a las 09:58, con los mismos archivos congelados que la tanda 1 (la
comprobacion del lote antes de arrancar).

Tiempos. Entrenamiento de 09:58 a 18:17 (8 h 19 min): 3 h 34-42 min por
agente con 9 a la vez (`tiempo.csv`); el ultimo, `ppo_prog_mroc_severo_s8`,
entro a las 17:09 con la maquina casi libre y tardo 68 min. Sin el corte de
abajo, la tanda habria durado lo mismo que la 2. Evaluacion principal, de
18:17 a 18:52 (34 min); con los casos de los autores, de 18:52 a 19:09 (17
min). En total, 9 h 11 min.

Incidente: un intento cortado con SIGKILL. A las 13:30:35,
`ppo_prog_mroc_severo_s6` termino con exit 137 (SIGKILL) tras 4.821.504 pasos,
el 96 % del entrenamiento; sus actores dejaron `ConnectionResetError`, como en
§42. Sin avisos del OOM killer del kernel ni de `systemd-oomd` (activo, sobre
`app.slice`, sin ninguna accion registrada), sin volcados de memoria, con unos
30 de 62 GB de memoria en uso y el swap sin usar. El lote lo movio a
`modelos/incompletos/ppo_prog_mroc_severo_s6_20260928_133035/` y lo entreno
de nuevo desde cero (13:30-17:11, exit 0); el tramo comun es identico
(`entrenamiento.csv` sin la columna de segundos, 6278 filas). Costo unas 3 h
de reloj: el reintento ocupo el hueco del ultimo agente.

Observacion sobre los cuatro cortes (§42, §44 y este): los cuatro
coinciden, a menos de 1 s, con actividad del sistema registrada en el
journal. El SIGKILL de §42 (27 sep, 02:38:24) y el segundo corte de §44 (28
sep, 04:42:29), con el arranque de la limpieza de instantaneas de Snapper
(02:38:24 y 04:42:28; `snapper-cleanup` se ejecuta cada hora, §46); el primero de §44
(04:40:34) y este (13:30:35), con un escaneo de la tarjeta Wi-Fi de
NetworkManager (04:40:33 y 13:30:34). La maquina usa cable (`eno2`); la
tarjeta Wi-Fi (`wlo1`) escanea cada 6 min 53 s (140 escaneos el 28 sep), asi
que solo 2 de unos 140 escaneos coincidieron con un corte. No se ha
establecido una relacion causal: es una coincidencia temporal que se deja
registrada.

Revision de integridad (solo integridad, sin
comparar agentes):

| Comprobacion | Resultado |
|---|---|
| Fallos | Ninguno declarado: sin `FALLO`, y los 18 con todos sus archivos (los mismos de §44). Un intento cortado con SIGKILL, reentrenado (arriba) |
| Curriculo | Los 18 terminan en el nivel 1.0 |
| Procedencia | Los 18 con 5.000.448 pasos, perfil paper, su regla (9 paper, 9 progresiva), los archivos congelados de este repositorio y `cambios_sin_commit_en_congelados: false`; las dos evaluaciones de cada agente, con el mismo codigo (primera linea del log) |
| PID | No se volvio a evaluar (lo omiten los dos scripts); `datos/eval_pid_*` y los del PID en `datos/casos_autores/` no cambiaron (`git status`). Vale lo de §41 |
| Fallos por Va en agentes con viento | No: como mucho 21 de los 800 casos de un agente tienen la Va fuera de banda (`ppo_mroc_severo_s8`, de sus 154 fallos) y 19 (`ppo_mroc_severo_s6`, de 26); en los otros 16, entre 0 y 2. Casi todos los fallos son de cabeceo, salvo en `ppo_mroc_severo_s7`: de sus 121, 32 de cabeceo, 10 de alabeo (los unicos de alabeo de esta tanda) y 79 en que cada variable cumple por separado, pero no las tres a la vez (como los 9 fallos de `ppo_prog_sin_turbulencia_s6`). Todos llegan al final del episodio (terminacion `steps`), ninguno por una restriccion. El sintoma del defecto de §36 no aparece |
| Evaluacion con los casos de los autores | Los 18 agentes con sus 300 casos (100 por condicion), sin duplicados, exit 0; `mroc.analisis_casos_autores --parcial` corre (con la salida fuera del repositorio) |

Datos versionados: `datos/eval_ppo*_s[678]_*` y
`datos/casos_autores/eval_ppo*_s[678]_*` (72 archivos). Con esto hay 54 de los
60 agentes.

## 46. Tanda 4, semilla 9: entrenamiento, evaluaciones y revision de integridad (28-29 de septiembre de 2026)

`scripts/tanda.sh 9 && scripts/evaluar_casos_autores.sh 9`, lanzado el 28 a
las 23:45, con los mismos archivos congelados que la tanda 1.

Tiempos. Entrenamiento de 23:45 a 02:25 (2 h 40 min), los 6 agentes a la
vez: 155-160 min por agente (`tiempo.csv`), como la semilla 0 (§41).
Evaluacion principal, de 02:25 a 02:49 (24 min); con los casos de los autores,
de 02:49 a 02:59 (10 min). En total, 3 h 14 min. Sin cortes: ningun exit
distinto de 0 en `modelos/tanda_s9.log`.

Datos nuevos sobre los cortes de §42-45. La limpieza de
Snapper (`snapper-cleanup`, «Daily Cleanup of Snapper Snapshots») no es diaria:
se ejecuta cada hora (41 veces entre el 27 a la 01:34 y el 28 a las 18:17,
mientras corrian las tandas 1 a 3). Durante el entrenamiento de esta tanda
hubo 3 limpiezas (23:54, 00:54 y 01:54) y 23 escaneos Wi-Fi, y ningun corte.
Asi, de unas 44 limpiezas y unos 160 escaneos durante las tandas, 2 y 2
coincidieron con un corte. Aun asi, que un corte caiga por azar a menos de
1 s de uno de esos eventos tiene una probabilidad del orden del 0,5 %
(dominada por los escaneos, cada 6 min 53 s), y han caido los cuatro: apunta
a una relacion, aunque la inmensa mayoria de esos eventos no corta nada. No
se ha establecido el mecanismo.

Revision de integridad (solo integridad, sin
comparar agentes):

| Comprobacion | Resultado |
|---|---|
| Fallos | Ninguno: sin `FALLO` ni intentos fallidos, y los 6 con todos sus archivos (los mismos de §44) |
| Curriculo | Los 6 terminan en el nivel 1.0 |
| Procedencia | Los 6 con 5.000.448 pasos, perfil paper, su regla (3 paper, 3 progresiva), los archivos congelados de este repositorio y `cambios_sin_commit_en_congelados: false`; las dos evaluaciones de cada agente, con el mismo codigo (primera linea del log) |
| PID | No se volvio a evaluar; sus datos no cambiaron (`git status`). Vale lo de §41 |
| Fallos por Va en agentes con viento | Dos agentes con mas fallos de Va que en las tandas 1-3 (maximo alli, 29): `ppo_generico_light_s9`, 52 de sus 59 fallos, y `ppo_prog_sin_turbulencia_s9`, 57 de 158 (con 26 de alabeo). No es el sintoma del defecto de §36, que solo aparecia con viento: los fallos de Va se reparten por los ocho escenarios y el que mas tiene es `sin_turbulencia` (9, empatado con `mroc_tipico`, y 14). Es el comportamiento de esos agentes en ciertos casos, no un problema de integridad. En los otros 4, cero. Todos llegan al final del episodio (terminacion `steps`), ninguno por una restriccion |
| Evaluacion con los casos de los autores | Los 6 agentes con sus 300 casos (100 por condicion), sin duplicados, exit 0; `mroc.analisis_casos_autores --parcial` corre (con la salida fuera del repositorio) |

Datos versionados: `datos/eval_ppo*_s9_*` y `datos/casos_autores/eval_ppo*_s9_*`
(24 archivos). Con esto estan los 60 agentes del plan (3 dominios x 2 reglas
x 10 semillas), sin ningun `FALLO` declarado.

## 47. Analisis con las 10 semillas (29 de septiembre de 2026)

Con los 60 agentes (§46), el 29 sep 2026 a las 09:38:
`.venv/bin/python -m mroc.analisis_resultados --datos datos/ --salida datos/`
(34 s, exit 0) y `.venv/bin/python -m mroc.analisis_casos_autores` (exit 0).
El codigo del analisis (`mroc/analisis_resultados.py`,
`mroc/analisis_casos_autores.py`, `mroc/potencia.py`) y el plan
(`REFERENCIAS_PROTOCOLO.md` §9) no cambiaron desde antes de entrenar: su
ultimo cambio es anterior al 26 sep 2026 a las 02:55, cuando quedaron fijados
los archivos del entrenamiento (§41), y el primer entrenamiento, el 26 sep a
las 12:02, uso los mismos archivos (`git diff`). Se
aplico el plan tal como estaba registrado.

Entrada: 61 controladores (el PID y los 60 agentes), 8 escenarios, 0 con
fallo declarado; `generico_severe`, solo descriptiva (plan 14). Principal:
152 contrastes, 43 rechazos tras Holm; secundario: 2120 contrastes, 1182
rechazos.

F1, exito frente al PID (media de los 7 escenarios, margen de 5 puntos,
IC al 90 % sin corregir, Holm; `datos/conclusiones_f1.csv`):

| Agente | Diferencia (pts) | IC 90 % | Conclusion |
|---|---|---|---|
| `ppo_prog_generico_light` | -1,64 | [-2,96; -0,32] | iguala |
| `ppo_sin_turbulencia` | -8,11 | [-15,05; -1,18] | no concluyente |
| `ppo_generico_light` | -8,26 | [-13,39; -3,12] | no concluyente |
| `ppo_prog_sin_turbulencia` | -10,01 | [-17,62; -2,40] | no concluyente |
| `ppo_mroc_severo` | -10,61 | [-16,29; -4,94] | no concluyente |
| `ppo_prog_mroc_severo` | -11,70 | [-17,20; -6,20] | no concluyente |

Por familia (`datos/analisis_principal.csv`, rechazos tras Holm / contrastes):
F1 exito 1/12 y suavidad 6/6 (el PPO tiene mas variacion de control que el
PID en los 6 tipos, de 0,21 a 0,35 s^-1); F2, el agente del MROC frente a los
otros dos, 0/28 y 0/28; F3, dentro frente a fuera del dominio, 0/36 en exito y
36/36 en suavidad (con signos mezclados); F4, regla progresiva frente a la del
articulo, 0/3 y 0/3. Variabilidad entre semillas (OE5,
`datos/variabilidad_reglas.csv`): desviacion tipica del exito con la regla del
articulo y con la progresiva, 11,97 y 13,13 puntos sin perturbacion, 8,86 y
2,28 con turbulencia ligera, 9,80 y 9,48 con la del MROC. La severa,
descriptiva (`datos/f1_por_escenario.csv`): los 6 tipos por debajo del PID, de
-1,7 a -11,2 puntos.

Salidas versionadas: `datos/analisis_principal.csv`,
`datos/analisis_secundario.csv`, `datos/conclusiones_f1.csv`,
`datos/f1_por_escenario.csv`, `datos/tabla_descriptiva.csv`,
`datos/resumen_semillas.csv`, `datos/variabilidad_reglas.csv`,
`datos/exito_por_rango.csv`, `datos/fallos.csv` y `datos/casos_autores/tabla.csv`.

## 48. Verificacion de la turbulencia de Dryden con el criterio de Yeager (29 de septiembre de 2026)

La implementacion de Dryden se verifica con el
criterio de Yeager (1998, pp. 35, 53): en simulaciones largas, comparar la
desviacion tipica de cada componente con la de la norma y la densidad
espectral de potencia simulada con la teorica. Las comprobaciones de
`tests/verificar.py` (bloques 2 y 3) solo verificaban la linealidad y el
escalado con W_20, es decir, en relativo. Esta seccion hace la comparacion
absoluta.

Metodo (`mroc/verificar_dryden.py`). El modelo del trabajo
(`MROCDrydenGustModel`) con la configuracion de los entornos: paso de 0,01 s,
altitud nominal de 100 m, velocidad nominal de 18 m/s y envergadura del X8 de
2,1 m (`x8_param.mat` de PyFly). 2.000.000 de pasos (20.000 s) por escenario,
semilla 0, descartando los primeros 300 s (mas de 20 constantes de tiempo,
L_u/V = 14,6 s). Teoria: MIL-F-8785C, 3.7.3.4 (p. 53) para sigma y escalas por
debajo de 1000 ft, y 3.7.1.2 (p. 47) para los espectros, unilaterales
(`FORMULARIO.md` 2.10); densidad espectral simulada con `scipy.signal.welch`
(segmentos de 2^16 muestras), comparada entre 0,005 y 2 Hz.

Resultado (`datos/verificacion_dryden.csv`), para los W_20 de los seis
escenarios con turbulencia (7,5, 13,2, 15, 25, 30 y 45 kt):

| Componente | sigma simulada / teorica | Espectro: mediana (p10-p90) de simulada / teorica |
|---|---|---|
| u_g | 0,995 | 0,992 (0,83-1,18) |
| v_g | 1,010 | 0,997 (0,83-1,18) |
| w_g | 1,006 | 1,002 (0,84-1,19) |

Los cocientes son los mismos en los seis escenarios porque la realizacion del
ruido es la misma y el modelo es lineal en W_20. La dispersion p10-p90 del
espectro es la propia de la estimacion de Welch. Con el preset ligero (15 kt),
sigma_w = 0,772 m/s y sigma_u = sigma_v = 1,065 m/s teoricas frente a 0,776,
1,060 y 1,076 simuladas. El script escribe tambien la figura del cap. 4 de la
memoria, `cap4_verificacion_dryden.pdf` (espectros de u_g, v_g y w_g con el
preset ligero, simulado frente a teorico). Las rafagas angulares (p_g, q_g y
r_g) no entran en esta comparacion; su correlacion con v_g y w_g se comprueba
en `tests/verificar.py`, bloque 3 (`FORMULARIO.md` D12).

Figuras de simulacion para la memoria (`mroc/figuras_simulacion.py`, sin
cambiar ningun resultado): `cap4_defecto_dryden.pdf` (un episodio de 1500
pasos con el modelo de PyFly 0.1.2, construido como en `pyfly.py`:648, frente
al corregido, misma semilla, preset ligero) y `cap5_episodio.pdf` (el caso 39
de `mroc_tipico` volado por el PID y por `ppo_prog_generico_light_s7`, elegidos
con la regla escrita en el script; los pasos, 228 y 231, y el exito coinciden
con `datos/eval_*_casos.csv`, lo que confirma de nuevo el determinismo de la
evaluacion).

## 49. Sensibilidad al viento a la altura de vuelo (6 de diciembre de 2026)

Analisis anadido despues del plan y a la vista de los resultados,
sin reentrenar. Los escenarios del MROC usan
el viento medio del METAR, medido a 10 m (`REFERENCIAS_PROTOCOLO.md` §7). En
`scenarios_100m/` estan los tres escenarios del MROC con el viento medio
llevado a 100 m con el perfil logaritmico de la MIL-F-8785C (factor 1,427:
6,02, 10,71 y 20,23 m/s en lugar de 4,22, 7,50 y 14,17), y el mismo W_20.
`scripts/evaluar_viento_100m.sh` evalua el PID y los 60 agentes con los 100
casos de [C-test] y las mismas semillas; salida en `datos/viento_100m/`.

Resultado (`python -m mroc.analisis_viento_100m`): en los 18.300 pares de
controlador y caso el exito es el mismo; la mayor diferencia relativa es la de
la variacion de control, 0,38 %. El viento se aplica: en `mroc_extremo` la
velocidad respecto al suelo pasa de 24,77 a 30,03 m/s, y la velocidad respecto
al aire es la misma, 12,985 m/s. Un viento medio uniforme no cambia la
velocidad respecto al aire, que es lo que entra en las fuerzas y momentos
aerodinamicos.

## 50. Evaluacion con referencias exigentes (6 de diciembre de 2026)

Analisis descriptivo anadido despues del plan,
sin reentrenar ni contrastes. `mroc/casos_exigentes.py` (semilla 2026) toma
los 100 estados iniciales de [C-test] y sortea referencias de alabeo de 45 a
60 grados y de cabeceo de 25 a 30, con signo al azar, dentro de los rangos del
entrenamiento; escribe `datos/test_set_exigente.npy`.
`scripts/evaluar_exigentes.sh` evalua el PID y los 60 agentes en
`sin_turbulencia` y `mroc_severo`; salida en `datos/exigentes/`.

Resultado (`python -m mroc.analisis_exigentes`): el PID acierta el 33 %
sin turbulencia y el 42 % con `mroc_severo`. Medias por tipo de agente, de
25,8 a 38,6 % y de 14,9 a 29,4 %; superan al PID 31 y 7 de los 60 agentes.
El PID sigue siendo mejor en cabeceo (92-95 % frente a 61-82 %) y mas suave
(variacion de control 0,11 y 0,31 frente a 0,23-0,37).

## 51. Fallos sin turbulencia (6 de diciembre de 2026)

`python -m mroc.analisis_sin_turbulencia` lee
las evaluaciones existentes, sin simular nada. En `sin_turbulencia`, los
agentes fallan 656 de los 6000 pares de agente y caso (10,9 %); el 74 % de esos
fallos es solo de cabeceo y todos terminan por tiempo, con un error de cabeceo
final de 5,1, 5,7 y 6,6 grados (cuartiles 25, 50 y 75), justo fuera de la
banda de 5. Los mismos pares aciertan el 19 % en `generico_light`, el 22 % en
`mroc_tipico` y el 31 % en `generico_moderate`.
