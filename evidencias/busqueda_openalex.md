# Busqueda bibliografica documentada

Base: OpenAlex (api.openalex.org), campo titulo y resumen.

Cadena: `("reinforcement learning") AND ("fixed-wing" OR "fixed wing") AND (PID OR "proportional-integral-derivative")`

Periodo: desde 2015-01-01. Registros: 41.

Filtro de la API (https://api.openalex.org/works):

`title_and_abstract.search:("reinforcement learning") AND ("fixed-wing" OR "fixed wing") AND (PID OR "proportional-integral-derivative"),from_publication_date:2015-01-01`

La busqueda de OpenAlex reduce las palabras a su raiz (stemming, comportamiento por defecto de `title_and_abstract.search`; la variante sin raices es `title_and_abstract.search.no_stem`): "controller" coincide con "control", etc. OpenAlex se actualiza continuamente, asi que repetir la consulta mas tarde puede dar algun registro mas.

Alcance: esta busqueda respalda solo la afirmacion de la brecha (Tabla 1 y parrafo de la busqueda del apartado 2.3: trabajos que comparan un controlador entrenado con un PID en ala fija). El resto de fuentes del capitulo 2 (turbulencia y MIL-F-8785C, METAR y meteorologia del MROC, PPO y reproducibilidad, densidad del aire) se seleccionaron por tema, sin busqueda sistematica; la bibliografia de la memoria registra como se verifico cada una, no como se encontro.

Criterio de inclusion (titulo y resumen): un controlador entrenado con aprendizaje por refuerzo comparado con un PID en el control de vuelo de un avion de ala fija.

| # | Año | Titulo | DOI | Decision |
|---|---|---|---|---|
| 0 | 2019 | Deep Reinforcement Learning Attitude Control of Fixed-Wing UAVs Using Proximal Policy optimization | https://doi.org/10.1109/icuas.2019.8798254 | INCLUIDO |
| 1 | 2019 | Fast and Accurate Trajectory Tracking for Unmanned Aerial Vehicles based on Deep Reinforcement Learning | https://doi.org/10.1109/rtcsa.2019.8864571 | excluido: seguimiento de trayectoria de UAV sin ala fija declarada en el resumen |
| 2 | 2019 | A Reinforcement Learning Approach for Control of a Nature-Inspired Aerial Vehicle | https://doi.org/10.1109/icra.2019.8794446 | excluido: otro vehiculo (ala batiente inspirada en la naturaleza) |
| 3 | 2020 | Deep Reinforcement Learning Attitude Control of Fixed-Wing UAVs | https://doi.org/10.1109/icus50048.2020.9274875 | excluido: el resumen no declara comparacion con un PID |
| 4 | 2020 | A Design of Simulation Environment for Small Fixed-wing Aircraft | https://doi.org/10.1088/1742-6596/1584/1/012066 | excluido: entorno de simulacion, sin controlador entrenado |
| 5 | 2020 | A novel control mode of bionic morphing tail based on deep reinforcement learning | https://doi.org/10.48550/arxiv.2010.03814 | excluido: RL controla la cola; PID en los demas mandos, sin comparacion |
| 6 | 2020 | Design of a Reinforcement Learning based Controller for Gliding Control of an Experimental Design Vehicle | https://doi.org/10.2514/6.2020-1849.c1 | excluido: vehiculo experimental de planeo; el resumen no declara comparacion |
| 7 | 2021 | Online reinforcement learning for fixed-wing aircraft longitudinal control | https://doi.org/10.2514/6.2021-0392 | excluido: PID en el lazo externo y RL en el interno, sin comparacion |
| 8 | 2021 | Online Adaptive Helicopter Control Using Incremental Dual Heuristic Programming | https://doi.org/10.2514/6.2021-1118 | excluido: helicoptero |
| 9 | 2022 | Reinforcement Learning Training Environment for Fixed Wing UAV Collision Avoidance | https://doi.org/10.1016/j.ifacol.2022.12.035 | excluido: evitacion de colisiones; el PID es parte del entorno |
| 10 | 2022 | Cooperative formation control of fixed-wing UAVs based on deep reinforcement learning | https://doi.org/10.1117/12.2616103 | excluido: PPO ajusta una estructura PID de formacion |
| 11 | 2022 | Reinforcement Learning to Control Lift Coefficient Using Distributed Sensors on a Wind Tunnel Model | https://doi.org/10.2514/6.2022-0966 | excluido: coeficiente de sustentacion en tunel, no control de vuelo |
| 12 | 2023 | Data-Efficient Deep Reinforcement Learning for Attitude Control of Fixed-Wing UAVs: Field Experiments | https://doi.org/10.1109/tnnls.2023.3263430 | INCLUIDO |
| 13 | 2023 | Deep Reinforcement Learning and L1 Adaptive Control Algorithm-Based Attitude Control of Fixed-Wing UAVs | https://doi.org/10.1007/978-981-99-0479-2_212 | excluido: sin resumen; titulo: combinacion con control adaptativo L1 |
| 14 | 2023 | Basic flight maneuver generation of fixed-wing plane based on proximal policy optimization | https://doi.org/10.1007/s00521-023-08232-6 | excluido: sin resumen; generacion de maniobras |
| 15 | 2023 | Design and Implementation of an Autonomous Control System for Simulated Fixed-Wing Unmanned Aerial Vehicles | https://doi.org/10.1109/icraic61978.2023.00049 | excluido: entorno de entrenamiento, sin comparacion |
| 16 | 2023 | Pekiştirmeli öğrenme ile bir quadrotor'un yörünge takip kontrolü | None | excluido: cuadricoptero |
| 17 | 2023 | Dynamically Constrained AI-based Flight Controller and ML Aircraft Analysis | None | excluido: tesis sobre analisis de aeronaves; sin comparacion en el resumen |
| 18 | 2023 | Editorial | https://doi.org/10.1002/rnc.7002 | excluido: editorial |
| 19 | 2024 | Automatic Landing Control for Fixed-Wing UAV in Longitudinal Channel Based on Deep Reinforcement Learning | https://doi.org/10.3390/drones8100568 | excluido: RL ajusta las ganancias de un PID |
| 20 | 2024 | Autopilot Controller of Fixed-Wing Planes Based on Curriculum Reinforcement Learning Scheduled by Adaptive Learning Curve | https://doi.org/10.1109/tetci.2024.3360322 | INCLUIDO |
| 21 | 2024 | Trajectory Tracking Control for Fixed-Wing UAV Based on DDPG | https://doi.org/10.1061/jaeeez.aseng-5286 | INCLUIDO |
| 22 | 2024 | Model-Free versus Model-Based Reinforcement Learning for Fixed-Wing UAV Attitude Control Under Varying Wind Conditions | https://doi.org/10.5220/0012946600003822 | INCLUIDO |
| 23 | 2024 | Attitude Correction of UAV Agents under Anomalous States based on Deep Reinforcement Learning | https://doi.org/10.1109/icrms63553.2024.00174 | excluido: esquema jerarquico SAC + PID, sin comparacion con un PID solo |
| 24 | 2025 | An Automatic PID Tuning Method for DEP Fixed-Wing Aircraft Based on Reinforcement Learning | https://doi.org/10.1007/978-981-96-3564-1_2 | excluido: sin resumen; titulo: RL ajusta un PID |
| 25 | 2025 | Longitudinal Control and Optimization of Fixed-Wing UAV Based on Deep Reinforcement Learning | https://doi.org/10.1007/978-981-96-2236-8_1 | excluido: sin resumen |
| 26 | 2025 | Reinforcement learning for UAV flight controls: Evaluating continuous space reinforcement learning algorithms for fixed-wing UAVs | https://doi.org/10.1371/journal.pone.0334219 | INCLUIDO |
| 27 | 2025 | Reinforcement learning based control of a fixed-wing UAV under wind disturbances | https://doi.org/10.70675/42454666zae84z4730z92a3z3b0eae89dbf9 | INCLUIDO |
| 28 | 2025 | Artificial Intelligence in UAV Flight Controls: Deep Reinforcement Learning Based Altitude-Hold Strategies for Fixed-Wing UAVs | https://doi.org/10.1109/access.2025.3581966 | INCLUIDO |
| 29 | 2025 | Interpretable Attitude Control of Fixed-Wing UAVs via PPOvNCP | https://doi.org/10.1109/acirs66343.2025.11360943 | INCLUIDO |
| 30 | 2025 | Robust fractional-order PID controller design for fixed-wing UAVs through proximal-policy-optimization for disturbance rejection | https://doi.org/10.1007/s13042-025-02801-y | excluido: sin resumen; titulo: RL ajusta un PID fraccionario |
| 31 | 2025 | V-Pilot: A Velocity Vector Control Agent for Fixed-Wing UAVs from Imperfect Demonstrations | https://doi.org/10.1109/icra55743.2025.11128340 | INCLUIDO |
| 32 | 2025 | Improving Control Performance of Tilt-Rotor VTOL UAV with Model-Based Reward and Multi-Agent Reinforcement Learning | https://doi.org/10.3390/aerospace12090814 | excluido: VTOL de rotores basculantes |
| 33 | 2026 | Training Strategies for Reinforcement Learning-based Fixed-Wing UAV Flight Control System | https://doi.org/10.1007/s40313-026-01301-w | excluido: sin resumen |
| 34 | 2026 | Research Review on the Application of Deep Reinforcement Learning in Fixed-Wing UAV Swarm Control | https://doi.org/10.1145/3828836.3828907 | excluido: revision sobre enjambres |
| 35 | 2026 | A Reinforcement Learning Autopilot for Fixed-Wing UAVs with Windowed Violation Summaries and Bounded Reward Reweighting | https://doi.org/10.3390/drones10070489 | INCLUIDO |
| 36 | 2026 | Priority-driven multi-objective reinforcement learning for aggressive flight control of fixed-wing aircraft | https://doi.org/10.1016/j.cja.2026.104377 | INCLUIDO |
| 37 | 2026 | An Empirical Study on Temporal Difference Model Predictive Control for Fixed-Wing UAVs under Varying Wind Conditions | https://doi.org/10.1007/s42979-026-04751-w | INCLUIDO |
| 38 | 2026 | Unmanned Aerial Vehicle (UAV) path planning and control using a reinforcement learning based approach | https://doi.org/10.26233/heallink.tuc.105651 | INCLUIDO |
| 39 | 2026 | Physics-informed sparse reinforcement learning for hybrid VTOL UAV control: HILS verification and tethered hover benchmarking | https://doi.org/10.1016/j.ast.2026.111646 | excluido: sin resumen; titulo: VTOL hibrido |
| 40 | 2026 | Multi-Agent Deep Reinforcement Learning Control of the TAT Nasnas Mk.1 UAV: 6-DOF Modeling and Autonomous Trajectory Tracking | https://doi.org/10.3390/drones10110805 | INCLUIDO |

Incluidos: 15. Sin resumen en OpenAlex: 7.

Leidos completos entre los incluidos: Bøhn et al. (2019) (un agente), Bøhn et al. (2024) (tres semillas en simulacion), Olivares et al. (2024) (cinco ejecuciones con error tipico), Khanzada et al. (2025) (no indica semillas) y la tesis de Olivares (2025) (HAL tel-05467318; cinco ejecuciones con media y error tipico, sin contrastes; recoge el trabajo de la version en revista de 2026, que no se pudo descargar). Ninguno de los resumenes incluidos menciona viento medido en un aerodromo ni contrastes estadisticos entre controladores.
