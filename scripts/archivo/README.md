# Scripts de la matriz archivada

Lotes de entrenamiento y evaluacion de la matriz de 3 semillas (septiembre de
2026), cuyos modelos y resultados estan en `modelos/archivo_2026-09-23/` y
`datos/archivo_2026-09-23/` (`VERIFICACION.md` §5-11). Se conservan como
historial: usan 2M pasos y escriben sus agentes y evaluaciones directamente
en `modelos/` y `datos/`, con nombres que no son los del plan, y no en las
carpetas de archivo, asi que no se deben ejecutar: `mroc/analisis_resultados.py`
no arranca si en `datos/` hay evaluaciones de controladores que no son del plan. El reentrenamiento usa
`scripts/tanda.sh`.
