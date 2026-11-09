# Escenarios de simulacion

Aca van los escenarios de simulacion, un JSON por celda de la matriz
comparativa: `w20_knots`, `viento_medio_mps` y, en `sim_config_kw`, los
parametros de `pyfly_config.json` que cambian. Se generan a partir de `ESCENARIOS` en
`mroc/dryden_mroc.py`.

Los parametros relevantes en `pyfly_config.json` son:

```json
{
  "rho": 1.225,                     <- nivel del mar; los escenarios del MROC y control_densidad usan 1.0502 (elevacion 929 m, AIP de Centroamerica AD 2.2)
  "turbulence": false,              <- los escenarios con turbulencia lo ponen a true
  "turbulence_intensity": "light",  <- se sustituye por w20_knots via codigo
  "turbulence_sim_length": 300,     <- fixed-wing-gym lo iguala a steps_max (2000 al entrenar, 1500 al evaluar)
  "wind_magnitude_min": 0,
  "wind_magnitude_max": 0
}
```

Los 8 escenarios generados (ver `mroc/escenarios.py` y `ESCENARIOS` en
`mroc/dryden_mroc.py`):

| Escenario | W_20 | Viento medio | rho | Papel |
|---|---|---|---|---|
| `sin_turbulencia` | -- | 0 m/s | 1.2250 | Dominio de entrenamiento del paper (§IV.C) |
| `generico_light` | 15.0 kt | 7 m/s | 1.2250 | Evaluacion "light" del paper (§IV.D) |
| `generico_moderate` | 30.0 kt | 15 m/s | 1.2250 | Evaluacion "moderate" del paper |
| `generico_severe` | 45.0 kt | 23 m/s | 1.2250 | Evaluacion "severe" del paper; solo descriptivo |
| `mroc_tipico` | 7.5 kt | 4.22 m/s | 1.0502 | Media METAR 2012-2025 |
| `mroc_severo` | 13.2 kt | 7.50 m/s | 1.0502 | Durante cizalladura declarada WS R07 |
| `mroc_extremo` | 25.0 kt | 14.17 m/s | 1.0502 | Racha durante WS R07 |
| `control_densidad` | 15.0 kt | 7 m/s | 1.0502 | Aisla el efecto de la densidad |

Cada escenario combina viento medio y turbulencia Dryden, como la evaluacion
de Bøhn et al. §IV.D. En el MROC ambos salen de la misma estadistica METAR
(`datos/percentiles.csv`). `control_densidad` no forma parte de la matriz:
aisla el efecto de la densidad manteniendo el viento del preset del paper.

`generico_severe` (W_20 45 kt, 23 m/s, rho 1.225) es la condicion severa de
Bøhn et al. (2019), anadida el 25 sep 2026, antes de la tanda 1. Se evalua
como los demas, pero solo como resultado descriptivo: no entra en F1-F4 ni en
el analisis secundario (`REFERENCIAS_PROTOCOLO.md` §9, punto 14).

Cada uno se evalua con el PID y los 6 tipos de PPO (dominios
`sin_turbulencia`, `generico_light` y `mroc_severo` x reglas paper y
progresiva, 10 semillas cada uno) sobre los 100 casos de [C-test]. Los
resultados de la matriz anterior de 3 semillas (`VERIFICACION.md` §9-11)
estan archivados en `datos/archivo_2026-09-23/`; los del reentrenamiento
estan en `datos/` (`datos/README.md`).
