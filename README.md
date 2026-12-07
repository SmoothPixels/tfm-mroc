# Comparativa de control de actitud en un UAV de ala fija mediante aprendizaje por refuerzo profundo (PPO) y PID bajo condiciones meteorológicas derivadas de los registros METAR del Aeropuerto Internacional Juan Santamaría (MROC)

Comparativa de control de actitud de un UAV de ala fija (Skywalker X8) entre
PPO y un PID clasico, bajo turbulencia de Dryden parametrizada con datos
meteorologicos reales del Aeropuerto Internacional Juan Santamaria (MROC,
Costa Rica). Trabajo Fin de Master, Master Universitario en Inteligencia
Artificial (UNIR).

Este repositorio acompana a la memoria (Anexo A): codigo, datos, resultados y
documentacion del protocolo.

## Contenido

| Ruta | Que contiene |
|---|---|
| `mroc/` | Codigo: entorno, turbulencia de Dryden del MROC, PID, entrenamiento y evaluacion de PPO, analisis METAR, densidad del aire, analisis estadistico y figuras |
| `tests/verificar.py` | Comprobaciones automaticas |
| `scripts/` | Instalacion, tandas de entrenamiento y evaluacion, reproduccion completa; `scripts/archivo/`, los lotes de los ensayos previos |
| `config/`, `scenarios/`, `patches/` | Configuracion del avion y del entorno, escenarios de viento, parche de Gymnasium |
| `datos/` | Datos derivados de los METAR, evaluaciones y resultados del analisis (`datos/README.md`) |
| `modelos/` | Los 60 agentes entrenados con sus registros, y los agentes de los ensayos previos |
| `scenarios_100m/` | Escenarios del MROC con el viento medio a 100 m, del analisis de sensibilidad (`VERIFICACION.md` §49) |
| `evidencias/` | Cribado de la busqueda bibliografica del apartado 2.3 de la memoria |
| `REFERENCIAS_PROTOCOLO.md` | Cada decision del protocolo con su fuente. La seccion 9 es el plan de analisis, registrado el 24 sep 2026 antes del reentrenamiento |
| `VERIFICACION.md` | Registro de cada verificacion, defecto encontrado y correccion |
| `FORMULARIO.md` | Las ecuaciones que implementa el codigo, con su fuente y su linea |
| `REPRODUCIR.md` | Instalacion y reproduccion paso a paso |

## Reproducir

```bash
scripts/reproducir.sh              # entorno, datos y verificacion (unos 4 min)
scripts/reproducir.sh --entrenar   # ademas los 60 agentes, su evaluacion y el analisis (unas 28 h; en un clon, REPRODUCIR.md seccion 7)
```

Requisitos, pasos a mano y tiempos en `REPRODUCIR.md`.

## Procedencia

- Los documentos dan la fecha y hora (UTC-6) de cada hecho.
- Los archivos de `config/congelados.txt`, los que determinan como se entrena
  y se evalua cada agente, tienen el mismo codigo que la version con que se
  entrenaron los 60 agentes (26 sep 2026 02:55); despues solo se reescribieron
  algunos comentarios. Para volver a entrenar o evaluar en un clon,
  ver "Reentrenar desde cero" en `REPRODUCIR.md` seccion 7.
- En los registros de `modelos/`, la ruta absoluta del directorio de trabajo
  se sustituyo por `<repo>`.
- Los commits que citan los registros de entrenamiento y evaluacion
  (`modelos/COMMIT_ENTRENAMIENTO`, `protocolo.json` y los logs) son del
  historial de desarrollo, que no se publica.

## Licencia y uso

Trabajo academico. El codigo propio de este repositorio (`mroc/`, `tests/`,
`scripts/`, la documentacion y los datos derivados) esta bajo todos los
derechos reservados (ver [LICENSE](LICENSE)). `fixed-wing-gym` y
`pyfly-fixed-wing` son de Eivind Bøhn y conservan sus respectivas licencias
(MIT); este repositorio no los redistribuye completos, solo los instala y
parchea, aunque incluye una copia de un metodo de PyFly y dos archivos de
fixed-wing-gym (ver abajo). Las dependencias directas (`stable-baselines3`,
`numpy`, `scipy`, `matplotlib`, `pandas`, `gymnasium`, `torch`, `statsmodels`,
`requests`) son permisivas (MIT/BSD/Apache-2.0; matplotlib, la suya, de tipo
PSF); entre las transitivas del lock hay tambien MPL-2.0 (`certifi`, `tqdm`) y
LGPL-2.1 (`pygame-ce`). Ninguna se redistribuye: solo se declaran en
`requirements.txt` y `requirements.lock.txt`. Las excepciones son
`mroc/critico_ppo2.py` (copia modificada de `PPO.train` de Stable-Baselines3),
el metodo `simulate` de `mroc/dryden_mroc.py` (copia modificada de
`DrydenGustModel.simulate` de PyFly), `config/fixed_wing_config.json`
(derivado de la configuracion de fixed-wing-gym) y
`datos/test_set_wind_none_step20-20-3.npy` (copia de los casos de prueba de
fixed-wing-gym), todos con licencia MIT; sus avisos y licencias estan en
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
