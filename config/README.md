# Configuracion del entorno

`congelados.txt` lista los archivos que no pueden cambiar entre tandas
(`REFERENCIAS_PROTOCOLO.md` §9, punto 12).

`fixed_wing_config.json` es la configuracion con que se entrenan y evaluan
los agentes del reentrenamiento. Parte de la del paquete de los autores,
`gym_fixed_wing/fixed_wing_config.json` de `fixed-wing-gym` en el commit
`877e4ba`, y solo cambia lo que declara `REFERENCIAS_PROTOCOLO.md` §3:

| Cambio | Motivo |
|---|---|
| Los tres objetivos de la observacion (`roll`, `pitch`, `Va`, `"type": "target"`) pasan de `"value": "absolute"` a `"relative"`: el agente recibe el error (objetivo - estado; en el alabeo, estado - objetivo; `fixed_wing.py` lineas 890-914) en lugar del valor del objetivo | [P] §V.A, p. 530: *"the state errors"*; los dos modelos entrenados de los autores (`examples/models/{mlp,cnn}_controller/fixed_wing_config.json`) |
| Se quitan `alpha` y `beta` de la observacion | [P] §V.A, p. 530, *"only the essential components"*, y su nota 6: α y β serian esenciales *"in the more extreme and nonlinear regions of the state space"*; tampoco estan en los dos modelos de los autores |
| `observation.length` pasa de 1 a 5: el agente ve los 5 ultimos pasos, 12 entradas cada uno (60 valores, `shape: vector`) | [P] §V.A, p. 530: *"Including values for several previous time steps (five was found to a good choice) further accelerated training, as this makes learning the dynamics easier for the memoryless feed-forward policy"*; el modelo CNN de los autores usa `length: 5`. Su modelo MLP usa 1 |

Las paginas de [P] son las impresas de ICUAS, la version que cita la
bibliografia de la memoria (Bøhn et al., 2019).

El diff frente al original:

```bash
diff <(git -C fixed-wing-gym show 877e4ba:gym_fixed_wing/fixed_wing_config.json) config/fixed_wing_config.json
```

Criterio (24 sep 2026): cuando el texto y las configuraciones de los autores
discrepan, se sigue la configuracion del entorno del modelo principal del paper
(el de la capa convolucional), con la observacion como vector para la red MLP,
que no tiene esa capa; la del modelo MLP de los autores queda como referencia descriptiva.

`tests/verificar.py` (bloque 4) falla si el archivo difiere del original en
algo mas que estos cambios. Cada agente guarda al entrenar una copia en su
carpeta (`modelos/<nombre>/fixed_wing_config.json`), y la evaluacion carga
esa copia, como hacen [C-train] y [C-eval]. Los agentes archivados no la
tienen: se entrenaron con la configuracion del paquete, que es la que se usa
para ellos. `VERIFICACION.md` §25 y §26.
