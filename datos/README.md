# Datos

## Versionados

| Archivo | Contenido |
|---|---|
| `cobertura_por_anio.csv` | Diagnostico por año: n, % reconstruido de ISD, % con racha, % con altimetro, resolucion direccional, eventos WS, descartes de QC, intervalo mediano |
| `percentiles.csv` | Percentiles de viento y componente cruzada, mas W_20 equivalente |
| `eventos_ws.csv` | Los 299 reportes METAR con cizalladura declarada en pista 07 en 2012-2025 |
| `sensibilidad_rumbo.csv` | Percentiles de componente cruzada segun el rumbo supuesto de la pista |
| `MROC.csv.sha256` | sha256 del `MROC.csv` del TFM, en formato de `sha256sum`: lo comprueban `mroc/metar_mroc.py` y `scripts/reproducir.sh` |
| `densidad.csv` | Densidad del aire en el MROC, presion de estacion, temperatura y punto de rocio |
| `densidad_mensual.csv` | Densidad del aire a la altura nominal de vuelo (100 m sobre el campo), media por mes (`mes`, en UTC; `n`, reportes; `rho_vuelo_media`, kg/m3), 2012-2025, sin los QNH imposibles. La escribe `python -m mroc.densidad_mroc` (desde el 29 sep 2026) para la figura de densidad por mes de `mroc/figuras_cap4.py` (`FORMULARIO.md` D28) |
| `verificacion_dryden.csv` | Verificacion de la turbulencia de Dryden con el criterio de Yeager (`VERIFICACION.md` §48): para los seis W_20 con turbulencia (7,5 a 45 kt) y cada componente (u, v, w), sigma teorica (MIL-F-8785C) y simulada y su cociente, y la mediana y los percentiles 10 y 90 del cociente entre los espectros simulado y teorico, de 0,005 a 2 Hz. La escribe `python -m mroc.verificar_dryden` |
| `test_set_wind_none_step20-20-3.npy` | [C-test]: los 100 casos de prueba de los autores (estado inicial y objetivos), identicos a los suyos; lo usan `mroc/evaluar.py` y la replica. Esta en `config/congelados.txt` (`REFERENCIAS_PROTOCOLO.md` §5) |
| `eval_pid_*`, `eval_ppo_<dominio>_s<semilla>_*`, `eval_ppo_prog_<dominio>_s<semilla>_*` | Evaluacion de cada controlador en los 8 escenarios sobre los mismos 100 casos de [C-test], agregada (`_resumen.csv`) y por caso (`_casos.csv`). Semillas 0 a 9 y dos reglas de curriculo (`prog` = progresiva). Se generan con `scripts/evaluar_tanda.sh` tras cada tanda de entrenamiento; estan los del PID y los 60 agentes (26-29 sep 2026, `VERIFICACION.md` §41-42 y §44-46) |
| `analisis_principal.csv`, `conclusiones_f1.csv`, `f1_por_escenario.csv`, `analisis_secundario.csv`, `tabla_descriptiva.csv`, `resumen_semillas.csv`, `variabilidad_reglas.csv`, `exito_por_rango.csv`, `fallos.csv` | Resultado de `mroc/analisis_resultados.py` segun el plan registrado (`REFERENCIAS_PROTOCOLO.md` §9): contrastes con la semilla como unidad (F1-F4), lo que concluye cada tipo de agente frente al PID ("iguala", "supera"), el detalle descriptivo de F1 por escenario, contrastes por semilla con los casos como unidad, tabla descriptiva al estilo de la Tabla III de [P], resumen por semillas, dispersion entre semillas de cada regla del curriculo (OE5, descriptivo), exito dentro y fuera del rango de Va del entrenamiento y agentes con fallo declarado. Generados el 29 sep 2026 con las 10 semillas (`VERIFICACION.md` §47). `generico_severe` solo aparece en las tablas por escenario (`f1_por_escenario.csv`, `tabla_descriptiva.csv`, `resumen_semillas.csv`, `exito_por_rango.csv`), no en los contrastes (`REFERENCIAS_PROTOCOLO.md` §9, punto 14) |
| `casos_autores/` | Evaluacion descriptiva con los casos con viento de los autores (light, moderate y severe de [C-test-cond]; `REFERENCIAS_PROTOCOLO.md` §9, punto 15; `VERIFICACION.md` §40): `eval_<controlador>_casos.csv` (con alfa y beta al arrancar y si quedan fuera de la Tabla I) y `_resumen.csv`, de `scripts/evaluar_casos_autores.sh`; `tabla.csv`, de `python -m mroc.analisis_casos_autores`. Estan el PID y los 60 agentes; `tabla.csv`, con las 10 semillas (`VERIFICACION.md` §47) |
| `diagnostico_pid/` | Diagnostico del PID (`VERIFICACION.md` §39): exito en moderada y severa con los casos, el viento, el ruido y la velocidad del Dryden de los autores o de este trabajo, en las 16 combinaciones (`resumen.csv`) y por caso (`casos.csv`). Lo genera `python -m mroc.diagnostico_pid` |
| `replica/` | Replica exacta de la evaluacion de los autores con sus conjuntos de prueba (`VERIFICACION.md` §16) |
| `viento_100m/` | Evaluacion del PID y los 60 agentes en los escenarios del MROC con el viento medio a 100 m (`scenarios_100m/`), de `scripts/evaluar_viento_100m.sh` (6 dic 2026, `VERIFICACION.md` §49) |
| `test_set_exigente.npy`, `exigentes/` | Casos con referencias exigentes (`mroc/casos_exigentes.py`) y evaluacion del PID y los 60 agentes con ellos, de `scripts/evaluar_exigentes.sh` (6 dic 2026, `VERIFICACION.md` §50) |
| `viento_100m_run.log`, `exigentes_run.log` | Registro de esas dos ejecuciones |
| `archivo_2026-09-23/` | Resultados anteriores al reentrenamiento: evaluaciones, linea base PID y analisis de la matriz de 3 semillas (`VERIFICACION.md` §5-11). Se conservan como historial; se obtuvieron antes de las correcciones de las secciones 13 a 20 (semilla por caso, viento medio en la evaluacion, referencia del PID, perfil de viento, ventana 2012-2025, viento horizontal y velocidad de Dryden) y no son comparables con los nuevos |

## NO incluidos (regenerables, demasiado grandes)

| Archivo | Tamaño | Como obtenerlo |
|---|---|---|
| `MROC.csv` | 66 MB | `python -m mroc.metar_mroc --salida datos/` o con `curl` (`REPRODUCIR.md` §4); comprobar con `(cd datos && sha256sum -c MROC.csv.sha256)` |
| `viento_procesado.csv` | 106 MB | `python -m mroc.analisis_mroc --csv datos/MROC.csv --salida datos/` |

## Columnas de `MROC.csv`

La peticion al IEM (`data=all`) trae 30 columnas; el codigo usa 8. Su
significado es el de la pagina de descarga del IEM
(https://mesonet.agron.iastate.edu/request/download.phtml, consultada el 30
sep 2026), traducido:

| Columna | Significado (IEM) | La usa |
|---|---|---|
| `valid` | Fecha y hora de la observacion (en UTC: la peticion lleva `tz=Etc/UTC`) | `mroc/analisis_mroc.py` (año e intervalo entre reportes) y `mroc/densidad_mroc.py` (ventana y mes) |
| `drct` | Direccion del viento en grados desde el norte *verdadero* | `analisis_mroc` |
| `sknt` | Velocidad del viento en nudos | `analisis_mroc` |
| `gust` | Racha en nudos | `analisis_mroc` |
| `metar` | Observacion tal como se informo, sin procesar, en formato METAR | `analisis_mroc`: el grupo de cizalladura en la pista 07 (`WS R07`, `WS RWY07` o `WS RWY 07`), `VRB` (direccion variable) y la marca `IEM_DS3505` de reporte reconstruido por IEM |
| `tmpf` | Temperatura del aire en grados Fahrenheit, normalmente a 2 m | `densidad_mroc` |
| `dwpf` | Temperatura del punto de rocio en grados Fahrenheit, normalmente a 2 m | `densidad_mroc` |
| `alti` | Reglaje del altimetro en pulgadas (de mercurio; `FORMULARIO.md` 3.1) | `densidad_mroc` (QNH); `analisis_mroc` solo cuenta los reportes que lo traen (`pct_con_altimetro` de `cobertura_por_anio.csv`) |

Las demas (`station`, `relh`, `p01i`, `mslp`, `vsby`, `skyc1`-`skyc4`,
`skyl1`-`skyl4`, `wxcodes`, `ice_accretion_1hr`/`3hr`/`6hr`,
`peak_wind_gust`, `peak_wind_drct`, `peak_wind_time`, `feel` y `snowdepth`)
no se usan: `analisis_mroc` convierte a numero `peak_wind_gust` y
`peak_wind_drct`, pero no entran en ningun calculo.

## Columnas derivadas de `viento_procesado.csv`

`viento_procesado.csv` son las 30 columnas de `MROC.csv` (con `drct`, `sknt`,
`gust`, `tmpf`, `dwpf`, `alti`, `peak_wind_gust` y `peak_wind_drct`
convertidas a numero) seguidas de las 11 que anade `mroc/analisis_mroc.py`
(`cargar`, `etiquetar` y `componentes`):

| Columna | Significado | Ecuacion (`FORMULARIO.md`) |
|---|---|---|
| `year` | Año de `valid` (UTC); con el se aplica la ventana 2012-2025 | 2.3 |
| `ds3505` | El texto METAR lleva la marca `IEM_DS3505`: reporte reconstruido por IEM a partir del NCEI ISD (formato DS3505), no texto METAR original | -- |
| `calma` | `sknt` = 0 (grupo `00000KT`); no es viento del norte | 2.3 |
| `vrb` | El METAR lleva `VRB` (direccion variable) | 2.3 |
| `qc_viento` | `sknt` <= 40 kt, techo de plausibilidad propio; falso tambien si falta `sknt` | 2.3 |
| `valido` | Con `drct` y `sknt`, sin calma ni `VRB` y con `qc_viento`: la base de los percentiles del viento, dentro de la ventana de `year` | 2.3 |
| `ws_r07` | El METAR declara cizalladura en la pista 07 (`WS R07`, `WS RWY07` o `WS RWY 07`) | 2.3 (grupo WS) |
| `cruzado_kt` | Componente cruzada respecto al rumbo verdadero de la pista 07 (69.0°): `sknt` sin(`drct` - 69.0°), positiva con viento por la derecha | 2.5 ($c_i$) |
| `cruzado_abs_kt` | Valor absoluto de `cruzado_kt` | 2.5 |
| `frente_kt` | Componente de frente: `sknt` cos(`drct` - 69.0°), positiva con viento de cara | 2.5 ($f_i$) |
| `cruzado_racha_abs_kt` | Cruzada de la racha, en valor absoluto: `gust` sin(`drct` - 69.0°) si hay racha y no pasa de 60 kt; si no, `cruzado_abs_kt` | 2.5 ($c^G_i$) |

## Procedencia

Iowa Environmental Mesonet, Iowa State University.
Estacion `MROC`, red `CR__ASOS`.
Servicio `/cgi-bin/request/asos.py`.
Descarga: 385.009 reportes, 4 julio 1955 - 9 septiembre 2026.

La memoria cita IEM como fuente.
