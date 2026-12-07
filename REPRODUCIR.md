# Reproducir el TFM de principio a fin

Hay dos formas de reproducirlo:

- Automatico: `scripts/reproducir.sh` hace los pasos 2 a 6; con
  `--entrenar`, tambien del 7 al 9, salvo la evaluacion con los casos de los
  autores y su tabla (secciones 7 y 9), que ni `reproducir.sh` ni
  `scripts/tanda.sh` ejecutan.
- Manual: los comandos de cada seccion, uno a uno. Son los mismos que
  ejecutan los scripts.

Los dos caminos se probaron el 24 de septiembre de 2026 desde un clon nuevo,
en Arch Linux con Python 3.14.7. El automatico se repitio desde clones nuevos
el 25 sep, antes de la tanda 1, y el 27 sep, tras ella (la ultima: 107/107 con
`--csv`, 3 min 49 s). Lo que se comprobo esta en la seccion 11 y en
`VERIFICACION.md` §23, §35 y §43.

## 0. Requisitos

| Que | Detalle |
|---|---|
| Sistema | Linux x86_64. Probado en Arch Linux; en Debian 13 se probaron la instalacion, `tests.verificar` y un entrenamiento corto (`VERIFICACION.md` §23) |
| Python | 3.14, verificado con 3.14.7. El lock es para 3.14; numpy 2.5.3 y scipy 1.18.1 exigen al menos 3.12. En Arch: `sudo pacman -S python` |
| Herramientas | `git`, `curl`, `sha256sum` (coreutils), `bash`, `flock` (util-linux; lo usa el lote de entrenamiento) |
| Bibliotecas del sistema | Las que enlazan los binarios de los wheels y no vienen dentro (tabla abajo). En un escritorio suelen estar ya; en un servidor minimo pueden faltar las de opencv, y sin ellas el entrenamiento no arranca. `scripts/comprobar_entorno.py` las comprueba |
| Disco | 1,7 GB el venv, 75 MB `fixed-wing-gym/`, 66 MB `MROC.csv`, 106 MB `viento_procesado.csv`, unos 466 MB `modelos/` (viene con el clon) |
| CPU | Los tiempos de este documento son de un i9-13900 con 32 hilos. No hace falta GPU: el entrenamiento va en CPU (`VERIFICACION.md` §21) |

Bibliotecas del sistema (lista sacada con `readelf -d` sobre `site-packages`;
los paquetes, con `pacman -Qo` y `dpkg -S`):

| Biblioteca | Arch | Debian 13 / Ubuntu | La pide |
|---|---|---|---|
| `libgcc_s.so.1`, `libstdc++.so.6` | `libgcc`, `libstdc++` | `libgcc-s1`, `libstdc++6` | numpy, scipy, torch y otros |
| `libz.so.1` | `zlib` | `zlib1g` | numpy, scipy, pillow, opencv |
| `libGL.so.1` | `libglvnd` | `libgl1` | opencv |
| `libglib-2.0.so.0`, `libgthread-2.0.so.0` | `glib2` | `libglib2.0-0t64` | opencv |
| `libSM.so.6`, `libICE.so.6` | `libsm`, `libice` | `libsm6`, `libice6` | opencv |
| `libX11.so.6`, `libXext.so.6`, `libxcb.so.1` | `libx11`, `libxext`, `libxcb` | `libx11-6`, `libxext6`, `libxcb1` | opencv |

opencv-python llega con `stable-baselines3[extra]`. El codigo del TFM no lo
usa, pero Stable-Baselines3 lo importa, y si falla, los procesos de
`SubprocVecEnv` no arrancan.

## 1. Clonar

```bash
git clone git@github.com:SmoothPixels/tfm-mroc.git
cd tfm-mroc
```

## Camino automatico

```bash
scripts/reproducir.sh
```

Hace los pasos 2 a 6 y se para en el primer fallo. Termina con
`N/N comprobaciones pasan` (107 con `--csv` el 27 sep 2026, `VERIFICACION.md`
§43). Tarda unos minutos, casi todos en descargar paquetes y el `MROC.csv`.

Para seguir hasta el final (pasos 7 a 9), desacoplado de la terminal:

```bash
mkdir -p modelos && setsid nohup scripts/reproducir.sh --entrenar > modelos/reproducir.log 2>&1 &
python -m mroc.progreso        # avance, con el venv activo
kill -- -$(pgrep -x -f 'bash scripts/reproducir.sh --entrenar')   # parar el script y todos sus procesos
```

Se saltan los agentes terminados (con `modelo.zip`) y los controladores ya
evaluados (con `datos/eval_<nombre>_resumen.csv`). Un clon ya trae los 60
agentes y sus evaluaciones, pero el lote necesita `modelos/COMMIT_ENTRENAMIENTO`
reescrito y, sin eso, no arranca: en un clon
recien hecho `--entrenar` se para en la primera tanda. Con ese archivo
reescrito como dice "Reentrenar desde cero" (seccion 7), no entrena ni evalua
nada y solo repite el analisis estadistico (seccion 9); para entrenar de
verdad, la misma seccion. Los agentes
interrumpidos pasan a `modelos/incompletos/` y se entrenan de nuevo desde
cero.

El resto del documento es el camino manual, y explica que hace cada paso.

## 2. Entorno

`./setup.sh` hace todo lo de esta seccion. A mano:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install pip==26.2.1
```

pip 26.2.1 es el del venv en que se verifico el trabajo.

torch de CPU, desde el indice de PyTorch. El lock fija `2.14.0+cpu`, que
no esta en PyPI; desde PyPI, Stable-Baselines3 arrastraria la pila CUDA, que
este proyecto no usa:

```bash
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.14.0+cpu
```

El resto del lock, con `--no-deps`, para que pip instale exactamente lo
que dice el lock sin resolver versiones por su cuenta. Se excluyen la linea de
torch (ya instalado) y la linea `-e` de fixed-wing-gym (va aparte):

```bash
python -m pip install --no-deps $(grep -vE '^(-e |torch==)' requirements.lock.txt)
```

fixed-wing-gym, que no esta en PyPI. Se clona en el commit que registra
el lock (`877e4ba`, 27 abr 2020, el ultimo de ese repositorio):

```bash
git clone https://github.com/eivindeb/fixed-wing-gym.git
git -C fixed-wing-gym checkout 877e4badf1e53be742027efa1717f05e9343af72
```

Si el repositorio original desaparece, hay un fork completo con el mismo
commit y la autoria e historial de Eivind Bøhn:
`https://github.com/SmoothPixels/fixed-wing-gym`.

Parche de Gymnasium. El modulo importa el `gym` clasico, que no se
instala. `bash patches/apply_gymnasium_patch.sh` hace estas tres
sustituciones:

```bash
F=fixed-wing-gym/gym_fixed_wing/fixed_wing.py
sed -i 's/^import gym$/import gymnasium as gym/' $F
sed -i 's/^from gym\.utils import seeding$/from gymnasium.utils import seeding/' $F
sed -i 's/gym\.GoalEnv/object/' $F
git -C fixed-wing-gym diff --stat      # 1 file changed, 3 insertions(+), 3 deletions(-)
```

Las diferencias de API entre Gym y Gymnasium (firma de `reset`, tupla de
`step`) no se tocan aqui: se resuelven por herencia en `mroc/env.py`.

Instalacion de fixed-wing-gym, editable y sin dependencias: su
`install_requires` arrastra el `gym` clasico, que romperia gymnasium.

```bash
python -m pip install --no-deps -e ./fixed-wing-gym
```

## 3. Comprobar el entorno

```bash
python scripts/comprobar_entorno.py
```

Comprueba:

- Python 3.14 (con otra 3.14.x que no sea 3.14.7 da un aviso) y pip 26.2.1.
- Los 56 paquetes del lock, cada uno en su version, y ninguno mas. torch debe
  ser el de CPU.
- fixed-wing-gym: instalado en modo editable desde `./fixed-wing-gym`, en el
  commit del lock y con el parche exacto, sin otros cambios.
- `pip check`: solo deben faltar `future`, `gym` y `pyglet`, que
  gym-fixed-wing declara y se omiten a proposito.
- Las 11 bibliotecas del sistema. Si falta alguna, dice que paquete instalar
  en Arch y en Debian.

Debe terminar con `12/12 comprobaciones del entorno pasan`. `setup.sh` lo
ejecuta al final.

## 4. Datos METAR del MROC

El CSV crudo de Iowa Environmental Mesonet (IEM), 66 MB y 385.009 reportes
del 4 jul 1955 al 9 sep 2026, no esta versionado. Su sha256 si:
`datos/MROC.csv.sha256`.

```bash
python -m mroc.metar_mroc --salida datos/
```

O a mano, con la misma peticion:

```bash
curl -fo datos/MROC.csv 'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=MROC&network=CR__ASOS&data=all&sts=1955-01-01T00:00:00Z&ets=2026-09-10T00:00:00Z&tz=Etc/UTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no'
```

Tambien vale copiar un `MROC.csv` que ya se tenga. En cualquier caso:

```bash
(cd datos && sha256sum -c MROC.csv.sha256)      # MROC.csv: OK
```

El 24 sep 2026, IEM devolvio para esta peticion un archivo identico byte a
byte al del TFM. Si algun dia revisa sus datos y el sha256 deja de coincidir,
el paso 6 dice si cambian los resultados derivados.

## 5. Analisis de los METAR, densidad del aire y escenarios

```bash
python -m mroc.analisis_mroc --csv datos/MROC.csv --salida datos/     # unos 5 s
python -m mroc.densidad_mroc --csv datos/MROC.csv --salida datos/
python -m mroc.escenarios --salida scenarios/ --celda-control
git status --short datos scenarios      # no debe listar nada
```

- `analisis_mroc` escribe `cobertura_por_anio.csv`, `percentiles.csv`,
  `sensibilidad_rumbo.csv`, `eventos_ws.csv` y `viento_procesado.csv` (este
  ultimo no esta versionado).
- `densidad_mroc` escribe `densidad.csv` y `densidad_mensual.csv`.
- `escenarios` escribe los 8 `scenarios/*.json`.

Todas las salidas versionadas deben salir identicas: por eso `git status` no
lista nada. Los valores de `mroc/dryden_mroc.py` (W_20 y viento medio de
cada escenario) salen de `percentiles.csv`, y `tests.verificar` comprueba que
coinciden.

## 6. Verificacion

```bash
python -m tests.verificar --csv datos/MROC.csv
```

Deben pasar todas: `N/N comprobaciones pasan`, 107 con `--csv` el 27 sep 2026
(`VERIFICACION.md` §43). Sin `--csv` se omite el bloque del analisis METAR.

## 7. Entrenamiento: 60 agentes

Son 3 dominios de entrenamiento x 2 reglas de curriculo x 10 semillas, con 5M
pasos (el default del codigo de los autores; `REFERENCIAS_PROTOCOLO.md` §4) y el perfil `paper` (los hiperparametros del paper, con la perdida del
critico de PPO2, desde la prueba 1.d; `REFERENCIAS_PROTOCOLO.md` §1,
`VERIFICACION.md` §34). Cada numero tiene su fuente en
`REFERENCIAS_PROTOCOLO.md`.

Con los scripts, por tandas de 3 semillas. Tiempos medidos: 8 h 30 min y
9 h 11 min las tandas de 18 agentes (semillas 3-5 y 6-8) y 3 h 14 min la de
la semilla 9, con sus dos evaluaciones (`VERIFICACION.md` §44-46); la tanda 1
se hizo en dos tramos, la semilla 0 y las semillas 1 y 2 (§41-42):

```bash
mkdir -p modelos
setsid nohup scripts/tanda.sh 0 1 2 > modelos/tanda_s0-2.log 2>&1 &
# despues 3 4 5, 6 7 8 y 9
kill -- -$(pgrep -x -f 'bash scripts/tanda.sh 0 1 2')   # parar la tanda
```

`scripts/tanda.sh` entrena con `scripts/lote_reentrenamiento.sh` y evalua con
`scripts/evaluar_tanda.sh`. Despues de cada tanda,
`scripts/evaluar_casos_autores.sh <semillas>` evalua sus agentes con los casos
con viento de los autores (`REFERENCIAS_PROTOCOLO.md` §9, punto 15), con las
mismas salvaguardas que `evaluar_tanda.sh`. Salvaguardas (detalle en la cabecera de
`lote_reentrenamiento.sh`):

- No arranca sin git, si el entorno no coincide con el lock, si algun archivo
  de `config/congelados.txt` (entrenamiento, escenarios, configuracion,
  evaluacion, conjunto de prueba, lock y los propios scripts) tiene cambios
  sin commit, ni si alguno cambio desde la primera tanda
  (`modelos/COMMIT_ENTRENAMIENTO`). La memoria y la documentacion se pueden
  editar mientras entrena.
- Se salta los agentes ya terminados, despues de comprobar que son del plan
  (pasos, perfil, regla y configuracion); si alguno no lo es, no arranca.
- Un agente cortado (apagon, reinicio) se mueve con su log a
  `modelos/incompletos/` y se repite desde cero: sale el mismo bit a bit.
- Si un agente termina con error, se repite una vez; si vuelve a fallar, se
  escribe `modelos/<nombre>/FALLO` y el analisis lo cuenta con 0 % de exito
  (`REFERENCIAS_PROTOCOLO.md` §9, punto 11).
- Una sola tanda a la vez (`modelos/.lote.lock`); parar el lote para tambien
  sus procesos.

Reentrenar desde cero. Un clon ya trae los 60 agentes (`modelos/`) y sus evaluaciones: el lote se salta los
agentes con `modelo.zip`, `evaluar_tanda.sh` los controladores con
`datos/eval_<nombre>_resumen.csv` y `evaluar_casos_autores.sh` los que tienen
`datos/casos_autores/eval_<nombre>_resumen.csv`. Para repetirlo todo, en un
clon aparte, quitar antes los agentes y las evaluaciones (siguen en git:
`git checkout -- modelos datos` los recupera):

```bash
rm -r modelos/ppo_*_s[0-9]
rm datos/eval_*_casos.csv datos/eval_*_resumen.csv datos/casos_autores/eval_*
```

`modelos/COMMIT_ENTRENAMIENTO` guarda el commit de desarrollo con que se
entreno la tanda 1 (README, "Procedencia"). Los
archivos de `config/congelados.txt` de este repositorio tienen el mismo
codigo que esa version. `lote_reentrenamiento.sh`, `evaluar_tanda.sh` y
`evaluar_casos_autores.sh` comparan con git los congelados contra ese commit
y, sin el, no arrancan; para reentrenar o volver a evaluar en un clon de este
repositorio, antes: `git rev-parse HEAD > modelos/COMMIT_ENTRENAMIENTO`.
Desde ahi, el lote no arranca si algun archivo congelado cambia.
Con las evaluaciones borradas, `scripts/reproducir.sh` se para en su paso 3
(el `git diff` sobre `datos/` las ve): las tandas se lanzan con
`scripts/tanda.sh`, como arriba, y despues `scripts/evaluar_casos_autores.sh`
y el analisis (seccion 9).

A mano, un agente cada vez (de 1 h a 1 h 15 min cada uno, unas 60-75 h los 60):

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in 0 1 2 3 4 5 6 7 8 9; do
  for d in sin_turbulencia generico_light mroc_severo; do
    python -m mroc.entrenar_ppo --escenario $d --pasos 5000000 --perfil paper \
        --curriculo paper --semilla $s --nombre ppo_${d}_s$s
    python -m mroc.entrenar_ppo --escenario $d --pasos 5000000 --perfil paper \
        --curriculo progresivo --semilla $s --nombre ppo_prog_${d}_s$s
  done
done
```

Entrenar varios a la vez no cambia el resultado. Cada agente fija su semilla y
torch usa un hilo: dos entrenamientos de la misma semilla, con distinta carga
en la maquina, dieron pesos identicos bit a bit (`VERIFICACION.md` §23).
Cada modelo guarda en `modelos/<nombre>/protocolo.json` el commit con que se
entreno. Para que sea trazable, hay que entrenar desde un arbol sin cambios y
con la carpeta `.git`.

## 8. Evaluacion

El protocolo es el de Bøhn et al. §IV.D: los mismos 100 casos de su conjunto
de prueba en los 8 escenarios, para el PID y para cada agente. `tanda.sh` ya
lo hace. A mano:

```bash
E="sin_turbulencia generico_light generico_moderate generico_severe mroc_tipico mroc_severo mroc_extremo control_densidad"
python -m mroc.evaluar --controlador pid --escenarios $E --salida datos/
for m in modelos/ppo_*_s*/; do
  [ -f "$m/FALLO" ] || [ ! -f "$m/modelo.zip" ] && continue   # fallo declarado o sin terminar
  python -m mroc.evaluar --controlador ppo --modelo ${m%/} --escenarios $E --salida datos/
done
```

Cada controlador deja `datos/eval_<nombre>_casos.csv` y `_resumen.csv`.

## 9. Analisis estadistico

Se ejecuta con las 10 semillas evaluadas. Sigue el plan registrado en
`REFERENCIAS_PROTOCOLO.md` §9:

```bash
python -m mroc.analisis_resultados --datos datos/ --salida datos/
```

Escribe `analisis_principal.csv`, `conclusiones_f1.csv` (que dice cada tipo
de agente frente al PID), `f1_por_escenario.csv` (descriptivo),
`analisis_secundario.csv`, `tabla_descriptiva.csv`, `resumen_semillas.csv`,
`variabilidad_reglas.csv`, `exito_por_rango.csv` y `fallos.csv`. La potencia
de cada contraste: `python -m mroc.potencia`. No arranca si
falta alguno de los 60 agentes sin fallo declarado (`REFERENCIAS_PROTOCOLO.md`
§9, punto 11).

Con las evaluaciones que trae el clon, el analisis se reproduce sin entrenar
(34 s en `VERIFICACION.md` §47). `git status --short datos` no debe listar
nada; para no sobrescribir los versionados, `--salida` a otra carpeta.

La tabla descriptiva con los casos de los autores (`REFERENCIAS_PROTOCOLO.md`
§9, punto 15), que no ejecutan ni `reproducir.sh` ni `tanda.sh`:

```bash
python -m mroc.analisis_casos_autores --datos datos/casos_autores/ --salida datos/casos_autores/
```

Escribe `datos/casos_autores/tabla.csv`. Exige el PID y los 60 agentes con sus
300 casos (o su fallo declarado); con `--parcial` usa los que haya.

## 10. Fuera de este recorrido

- Replica de la evaluacion de los autores con sus conjuntos de prueba
  (`datos/replica/`, `VERIFICACION.md` §16). `scripts/replica_paper.sh` usa
  agentes de la matriz archivada.
- Verificacion de la turbulencia de Dryden (`VERIFICACION.md` §48):
  `python -m mroc.verificar_dryden` reescribe `datos/verificacion_dryden.csv`.
- Analisis anadidos el 6 dic 2026, despues del plan y sin reentrenar
  (`VERIFICACION.md` §49-51). Necesitan los 60 agentes de `modelos/`:
  - viento medio a 100 m: `scripts/evaluar_viento_100m.sh` (escribe
    `datos/viento_100m/`) y `python -m mroc.analisis_viento_100m`;
  - referencias exigentes: `python -m mroc.casos_exigentes` (escribe
    `datos/test_set_exigente.npy`), `scripts/evaluar_exigentes.sh` (escribe
    `datos/exigentes/`) y `python -m mroc.analisis_exigentes`;
  - fallos sin turbulencia: `python -m mroc.analisis_sin_turbulencia`, que
    solo lee las evaluaciones de `datos/`.

  Los dos `scripts/evaluar_*.sh` saltan los controladores que ya tienen
  resultado; para repetirlos, borrar antes su carpeta de salida.
- Calidad del codigo (ruff e interrogate), en su propio entorno: los
  comandos estan en `pyproject.toml`.

## 11. Que se comprobo (24, 25 y 27 sep 2026)

Desde clones nuevos, ya sin Docker, en Arch Linux con Python 3.14.7
(detalle en `VERIFICACION.md` §23). Es la comprobacion de ese dia:
los recuentos (53 comprobaciones) y los 2M pasos son de entonces. La
reproduccion final antes de la tanda 1 se hizo el 25 sep (`VERIFICACION.md`
§35) y la ultima, tras la tanda 1, el 27 sep (§43); estan en las dos ultimas
filas.

| Prueba | Resultado |
|---|---|
| `scripts/reproducir.sh` | Pasos 2 a 6 correctos en 2 min 7 s (con la cache de pip de la maquina): 12/12 del entorno, `MROC.csv` descargado identico al del TFM, salidas regeneradas identicas a las versionadas, `tests.verificar` 53/53 |
| Los comandos de las secciones 2 a 6, copiados tal cual y ejecutados en orden | Correctos en 3 min 40 s, con el mismo resultado; las dos descargas (`metar_mroc` y `curl`) dan el `MROC.csv` del TFM |
| `scripts/reproducir.sh --entrenar` | Arranca la tanda 1 (9 agentes a la vez, 2M pasos, semillas y reglas correctas) y registra el commit; parado a los pocos segundos con el comando de arriba |
| `scripts/comprobar_entorno.py` con un paquete de mas, otra version de un paquete, el parche sin aplicar o con un cambio extra, y sin las bibliotecas de opencv | Falla en cada caso y dice que falta |
| Entrenamiento corto (semilla 0, 24.576 pasos) dos veces en el venv y una en Debian 13 | Pesos, estadisticas de VecNormalize y curriculo identicos bit a bit |
| 25 sep, 13:10: `scripts/reproducir.sh`, `lote_reentrenamiento.sh` con `PASOS=60000` y `evaluar_tanda.sh` (`VERIFICACION.md` §35) | `reproducir.sh` en 3 min 23 s, 86/86; el lote y la evaluacion de la tanda hacen lo previsto |
| 27 sep, 12:41, tras la tanda 1: `scripts/reproducir.sh` (`VERIFICACION.md` §43) | 12/12 del entorno, `MROC.csv` con el sha256 del TFM, salidas identicas a las versionadas, 107/107, 3 min 49 s |
