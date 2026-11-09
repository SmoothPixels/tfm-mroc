# Codigo de terceros incluido en este repositorio

El codigo propio de este repositorio esta bajo todos los derechos reservados
(`LICENSE`). Las dependencias de terceros no se redistribuyen: se instalan
(`requirements.lock.txt`, `scripts/instalar_lock.sh`) y conservan sus
licencias (`README.md`, "Licencia y uso"). Las excepciones son los dos
fragmentos de codigo y los dos archivos siguientes, que si estan dentro del
repositorio: `PPO.train` de Stable-Baselines3, `DrydenGustModel.simulate` de
PyFly, y la configuracion y los casos de prueba de fixed-wing-gym.

## Stable-Baselines3: `PPO.train` en `mroc/critico_ppo2.py`

`PPOCriticoPPO2.train`, en `mroc/critico_ppo2.py`, es una copia del metodo
`PPO.train` de Stable-Baselines3 2.9.0 (`stable_baselines3/ppo/ppo.py`,
lineas 184-300) modificada en una sola linea: la perdida del critico, que
pasa a ser la de Stable Baselines PPO2 (`FORMULARIO.md`, ec. 7.12 y D10).
`tests/verificar.py` (bloque 5) compara las dos fuentes linea a linea y falla
si difieren en algo mas. La copia se hizo el 24 sep 2026
(20:26) y con ella se entrenaron los 60 agentes.

Stable-Baselines3 (https://github.com/DLR-RM/stable-baselines3) se distribuye
con la licencia siguiente, copiada de su paquete 2.9.0:

```
The MIT License

Copyright (c) 2019 Antonin Raffin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## PyFly: `DrydenGustModel.simulate` en `mroc/dryden_mroc.py`

`MROCDrydenGustModel.simulate`, en `mroc/dryden_mroc.py` (lineas 105-156), es
una copia del metodo `DrydenGustModel.simulate` de pyfly-fixed-wing 0.1.2
(`pyfly/dryden.py`, lineas 158-202) con un solo cambio de codigo: H_q recibe el
ruido de H_w (`noise[2]`) y H_r el de H_v (`noise[1]`), como exige la
MIL-F-8785C (3.7.5, p. 60); el original los cruza. Ademas, el docstring y los
comentarios estan en espanol. La copia se hizo el 24 sep 2026
(19:43) y con ella se entrenaron y evaluaron los 60 agentes.

## fixed-wing-gym: configuracion y casos de prueba

- `config/fixed_wing_config.json` deriva de `gym_fixed_wing/fixed_wing_config.json`
  de fixed-wing-gym (commit `877e4ba`): de sus 334 lineas, 4 cambian y 12 se quitan (quedan 322), descritas
  en `config/README.md` (cinco pasos de observacion, errores en lugar de
  objetivos y sin alfa ni beta). Cada agente guarda una copia al entrenar
  (`modelos/*/fixed_wing_config.json`).
- `datos/test_set_wind_none_step20-20-3.npy` es una copia identica, byte a
  byte, de `gym_fixed_wing/examples/test_sets/test_set_wind_none_step20-20-3.npy`
  de fixed-wing-gym (commit `877e4ba`): los 100 casos de prueba de los autores
  con que se evaluan el PID y los 60 agentes.

PyFly (https://github.com/eivindeb/pyfly) y fixed-wing-gym
(https://github.com/eivindeb/fixed-wing-gym) se distribuyen con la misma
licencia, copiada del paquete pyfly-fixed-wing 0.1.2 y del archivo `LICENSE`
de fixed-wing-gym:

```
MIT License

Copyright (c) 2019 eivindeb

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
