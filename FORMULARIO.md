# Formulario de ecuaciones

Cada ecuacion que implementa el codigo del TFM, con sus simbolos, su fuente
con pagina y las lineas que la implementan. Fue la ultima comprobacion antes de
congelar el entrenamiento (`config/congelados.txt`).

Fecha: 24 de septiembre de 2026, sobre el codigo de las 16:59. El mismo dia
se revisaron las formulas pendientes y las cifras de la comprobacion
(`VERIFICACION.md` §33) y se corrigio la D10 (`VERIFICACION.md` §32.3).

## Convenciones

Rutas relativas a la raiz del repositorio, con estas abreviaturas:

| Abreviatura | Ruta | Version |
|---|---|---|
| `fixed_wing.py` | `fixed-wing-gym/gym_fixed_wing/fixed_wing.py` | commit `877e4ba`; el parche de Gymnasium solo toca las lineas 1-2 y 1165, asi que la numeracion es la del original |
| `CFG` | `config/fixed_wing_config.json` | la del reentrenamiento |
| `PYFLY/` | `.venv/lib/python3.14/site-packages/pyfly/` | pyfly-fixed-wing 0.1.2 |
| `SB3/` | `.venv/lib/python3.14/site-packages/stable_baselines3/` | 2.9.0 |
| `TORCH/` | `.venv/lib/python3.14/site-packages/torch/` | 2.14.0+cpu |
| [C-train], [C-eval], [C-env], [C-test] | los del paper, como en `REFERENCIAS_PROTOCOLO.md` | |

Las fuentes se citan con su clave de la bibliografia de la memoria (p. ej.
bohn2019). Las paginas
son las impresas de la version que registra la bibliografia: en bohn2019,
la de ICUAS (pp. 523-533; pagina del PDF = impresa - 522). Las citas textuales van en el idioma de
la fuente.

$k$ es el paso de 0.01 s; $k$ = 0, el reinicio. El superindice $d$ indica el
objetivo.

## Indice

| Seccion | Ecuaciones |
|---|---|
| [1. Simulador y actuadores](#1-simulador-y-actuadores) | 1.1-1.8: paso de integracion, elevones, acelerador, triangulo de velocidades, fuerzas, momentos, empuje |
| [2. Viento y turbulencia](#2-viento-y-turbulencia) | 2.1-2.19: unidades, viento del METAR, perfil, Dryden, viento medio, escenarios |
| [3. Densidad del aire](#3-densidad-del-aire) | 3.1-3.7 |
| [4. Accion y observacion del agente](#4-accion-y-observacion-del-agente) | 4.1-4.5 |
| [5. Recompensa](#5-recompensa) | 5.1-5.6 |
| [6. Curriculo, exito y terminacion en entrenamiento](#6-curriculo-exito-y-terminacion-en-entrenamiento) | 6.1-6.7 |
| [7. PPO y normalizacion](#7-ppo-y-normalizacion) | 7.1-7.19 y tabla de hiperparametros |
| [8. PID de referencia](#8-pid-de-referencia) | 8.1-8.3 |
| [9. Metricas de evaluacion](#9-metricas-de-evaluacion) | 9.1-9.8 |
| [10. Estadistica y potencia](#10-estadistica-y-potencia) | 10.1-10.16 |
| [11. Diferencias encontradas en esta comprobacion](#11-diferencias-encontradas-en-esta-comprobacion) | D1-D32 |
| [12. Lo que queda sin fuente](#12-lo-que-queda-sin-fuente) | |

## 1. Simulador y actuadores

PyFly integra el modelo del X8 con el comando retenido durante cada paso. El
agente y el PID mandan un elevador y un aleron virtuales y un acelerador; el
simulador los convierte en los dos elevones, que tienen su propia dinamica y
saturacion. Por eso el comando que registran las metricas puede no ser el
pedido (ec. 1.2).

### (1.1) Paso de integracion

$$x_{k+1}=x_k+\int_{t_k}^{t_k+\Delta t}f\big(x(\tau),u_k\big)\,d\tau,\qquad u_k\ \text{constante durante el paso}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $x_k$ | estado del simulador en el paso $k$ | |
| $u_k$ | comandos de actuador del paso $k$ | |
| $\Delta t$ | paso | 0.01 s |
| metodo | integrador | RK45 (el de `solve_ivp` por defecto) |

Fuente: $\Delta t$: bohn2019, §IV.C, p. 528: *"the simulator therefore advances 0.01 seconds at each time step"*. El metodo y la retencion del comando no tienen fuente en el paper: son de la implementacion de PyFly.
Codigo: `PYFLY/pyfly.py`:1069-1111 (1080, comandos; 1089-1091, integracion); `PYFLY/pyfly_config.json`:2.

### (1.2) Mezcla de elevones y su inversa

$$\begin{bmatrix}\delta_a\\ \delta_e\end{bmatrix}=\begin{bmatrix}-0.5&0.5\\0.5&0.5\end{bmatrix}\begin{bmatrix}\delta_{e,r}\\ \delta_{e,l}\end{bmatrix},\qquad \begin{bmatrix}\delta^c_{e,r}\\ \delta^c_{e,l}\end{bmatrix}=\operatorname{sat}_{[\delta_{\min},\delta_{\max}]}\!\left(\begin{bmatrix}-1&1\\1&1\end{bmatrix}\begin{bmatrix}\delta^c_a\\ \delta^c_e\end{bmatrix}\right)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\delta_a,\ \delta_e$ | aleron y elevador virtuales | rad |
| $\delta_{e,r},\ \delta_{e,l}$ | elevones derecho e izquierdo | rad |
| $[\delta_{\min},\delta_{\max}]$ | limites de cada elevon | [P]: ±30°; codigo: [-30°, +35°] |
| $\operatorname{sat}_{[a,b]}(u)$ | $\min(\max(u,a),b)$ | |

Fuente: bohn2019, §III.A, p. 526, ec. (12); la inversa, §IV, p. 527: *"mapped to commanded elevon deflections using the inverse of the transformation given by (12)"*. beard2012, §4.2.1, p. 43, da la misma estructura sin el factor 0.5.
Codigo: `PYFLY/pyfly.py`:545-548 (ec. 12) y 540-543 (inversa); 468-500 (los elevones se saturan y los comandos virtuales se recalculan desde ellos, 491-495); 406-423; `PYFLY/pyfly_config.json`:248-251.
Nota: por la saturacion, el comando registrado puede diferir del pedido. Ejemplo comprobado: el PID pide $\delta_e$ = 35° y $\delta_a$ = 10°; los elevones quedan en 25° y 35° y se registran $\delta_e$ = 30° y $\delta_a$ = 5°. Los limites -30/+35 contradicen los ±30° del paper (discrepancia D2, seccion 11).

### (1.3) Dinamica de los elevones

$$\frac{\delta_{e,i}(s)}{\delta^c_{e,i}(s)}=\frac{\omega_0^2}{s^2+2\zeta\omega_0s+\omega_0^2},\qquad i\in\{r,l\}$$

Implementacion, con limites de tasa y de posicion aplicados recortando el estado:

$$\dot\delta_{e,i}=\operatorname{sat}_{\pm\dot\delta_{\max}}(\nu_i),\qquad \dot\nu_i=-\omega_0^2\,\bar\delta_{e,i}-2\zeta\omega_0\,\operatorname{sat}_{\pm\dot\delta_{\max}}(\nu_i)+\omega_0^2\,\delta^c_{e,i},\qquad \bar\delta_{e,i}=\operatorname{sat}_{[\delta_{\min},\delta_{\max}]}(\delta_{e,i})$$

| Simbolo | Significado | Valor en [P] | Valor en el codigo |
|---|---|---|---|
| $\omega_0$ | frecuencia natural | 100 rad/s | 100 rad/s |
| $\zeta$ | amortiguamiento | $1/\sqrt2\approx0.707$ | 1.71 |
| $\dot\delta_{\max}$ | limite de tasa | ±200°/s | ±3.4907 rad/s (= 200°/s) |
| $[\delta_{\min},\delta_{\max}]$ | limite de deflexion | ±30° | [-30°, +35°] |

Fuente: bohn2019, §III.C, p. 526, ec. (21): *"rate limited and saturated second-order integrators"*, *"ω0 = 100 and ζ = 1/√2"*, *"constrained to ±30 degrees and ±200 degrees per second"*.
Codigo: `PYFLY/pyfly.py`:247-249 (coeficientes), 447-466 (lado derecho), 257-273 (recorte de posicion y tasa), 312-327, 1151-1152 y 1426; `PYFLY/pyfly_config.json`:148-173 (`zeta` en 157 y 171; limites en 149, 152, 163 y 166).
Nota: con $\zeta$ = 1.71 los polos son -32.3 y -309.7 rad/s (sobreamortiguado); con $1/\sqrt2$ serian $-70.7\pm j70.7$ rad/s (calculo propio). El codigo de los autores, que es el que se replica, usa 1.71; la diferencia con el paper no estaba documentada (discrepancia D1, seccion 11).

### (1.4) Dinamica del acelerador

$$\frac{\delta_t(s)}{\delta_t^c(s)}=\frac{1}{Ts+1}\ \Longleftrightarrow\ \dot\delta_t=\frac{\delta_t^c-\delta_t}{T},\qquad \delta_t\in[0,1]$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\delta_t,\ \delta_t^c$ | acelerador y su consigna | adimensional, [0, 1] |
| $T$ | constante de tiempo | 0.2 s |

Fuente: bohn2019, §III.C, p. 527, ec. (22): *"where T = 0.2"*; el rango [0, 1], §III.B, p. 526.
Codigo: `PYFLY/pyfly.py`:244-246 y 447-466; `PYFLY/pyfly_config.json`:216-226.
Nota: coincide con el paper. Sin limite de tasa, tampoco en el paper.

### (1.5) Velocidad relativa al aire, angulo de ataque y derrape

$$\mathbf v_r=\mathbf v-R_b^n(q)^{\top}\mathbf v_w^s-\mathbf v_w^g,\qquad V_a=\|\mathbf v_r\|,\qquad \alpha=\tan^{-1}\frac{w_r}{u_r},\qquad \beta=\sin^{-1}\frac{v_r}{V_a}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\mathbf v=(u,v,w)$ | velocidad respecto a tierra, ejes cuerpo | m/s |
| $\mathbf v_w^s$ | viento medio, ejes NED | m/s |
| $\mathbf v_w^g$ | rafaga de Dryden, ejes cuerpo | m/s |
| $\mathbf v_r=(u_r,v_r,w_r)$ | velocidad relativa al aire, ejes cuerpo | m/s |

Fuente: bohn2019, §III.A, p. 526, ecs. (7) y (9)-(11); beard2012, §4.4, p. 57: *"It is through these parameters that wind and atmospheric effects enter the calculation of the aerodynamic forces and moments"*.
Codigo: `PYFLY/pyfly.py`:1376-1394 (1389-1394), llamada en 1188 con limites en 1190-1192; las rafagas angulares se restan en 1184-1186.

### (1.6) Fuerzas aerodinamicas del X8 (estructura)

$$\mathbf F_a=R_w^b(\alpha,\beta)\begin{bmatrix}-D\\Y\\-L\end{bmatrix},\qquad \begin{bmatrix}D\\Y\\L\end{bmatrix}=\tfrac12\rho V_a^2S\begin{bmatrix}C_D\\C_Y\\C_L\end{bmatrix}$$

$$C_L=(1-\sigma)(C_{L_0}+C_{L_\alpha}\alpha)+\sigma\,2\,\operatorname{sgn}\alpha\sin^2\!\alpha\cos\alpha+C_{L_q}\tfrac{c}{2V_a}q+C_{L_{\delta_e}}\delta_e$$

$$C_D=C_{D_p}+(1-\sigma)\tfrac{(C_{L_0}+C_{L_\alpha}\alpha)^2}{\pi e\,AR}+\sigma\,2\,\operatorname{sgn}\alpha\sin^3\!\alpha+C_{D_{\beta1}}\beta+C_{D_{\beta2}}\beta^2+C_{D_q}\tfrac{c}{2V_a}q+C_{D_{\delta_e}}\delta_e^2$$

$$C_Y=C_{Y_0}+C_{Y_\beta}\beta+C_{Y_p}\tfrac{b}{2V_a}p+C_{Y_r}\tfrac{b}{2V_a}r+C_{Y_{\delta_a}}\delta_a,\qquad \sigma=\tfrac{1+e^{-M(\alpha-\alpha_0)}+e^{M(\alpha+\alpha_0)}}{(1+e^{-M(\alpha-\alpha_0)})(1+e^{M(\alpha+\alpha_0)})},\qquad AR=\tfrac{b^2}{S}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\rho$ | densidad del aire (seccion 3) | kg/m³ |
| $S$ | superficie alar (`S_wing`) | 0.75 m² |
| $b$, $c$ | envergadura, cuerda | 2.1 m; 0.3571 m |
| $\alpha_0$, $M$ | corte y pendiente de la mezcla $\sigma$ con la placa plana | 0.267 rad; 50 |
| $e$ | factor de Oswald | 0.9935 |
| $R_w^b$ | rotacion de ejes viento a cuerpo | |

Fuente: gryte2018, §II: ecs. (3)-(4), p. 827; ec. (5), p. 828 (*"S is the area of the wing, ρ is the air density and Va is the airspeed"*); ec. (6), p. 829. bohn2019, §III.A, p. 526, ecs. (13), (14) y (16): los coeficientes de [27] se *"extended using nonlinear Newtonian flat plate theory"*; *"the nonlinear models have not been validated experimentally"*. beard2012, ecs. (4.6), (4.9)-(4.11), (4.14), pp. 47-50.
Codigo: `PYFLY/pyfly.py`:909, 1194 (`pre_fac` = $\tfrac12\rho V_a^2S$), 1201, 1213-1225, 1231-1234 y 1244.
Nota: $\rho$ entra lineal en todas las fuerzas y momentos y en el empuje, no en la gravedad ni en el par de la helice; se lee una vez en el constructor (`pyfly.py`:928), constante en el episodio. Con 1.0502 frente a 1.225 todo escala por 0.8573. El polinomio de resistencia de Gryte esta comentado (`pyfly.py`:1219) y varios coeficientes de `x8_param.mat` no son los de la tabla V de gryte2018 (D20). $S$ = 0.75 m² no aparece en gryte2018 ni en bohn2019; esta en el `x8_param.mat` de github.com/krisgry/x8 (el repositorio que enlaza gryte2018, p. 834, nota 7), igual byte a byte al del primer commit de PyFly (`0c678c3`). $\alpha_0$, $M$ y $e$ no tienen fuente: los fija PyFly (D20).

### (1.7) Momentos aerodinamicos (estructura)

$$\begin{bmatrix}l\\m\\n\end{bmatrix}=\tfrac12\rho V_a^2S\begin{bmatrix}b\,C_l\\c\,C_m\\b\,C_n\end{bmatrix},\qquad C_m=(1-\sigma)(C_{m_0}+C_{m_\alpha}\alpha)+\sigma C_{m_{fp}}\operatorname{sgn}\alpha\sin^2\!\alpha+C_{m_q}\tfrac{b}{2V_a}q+C_{m_{\delta_e}}\delta_e$$

$$C_l=C_{l_0}+C_{l_\beta}\beta+C_{l_p}\tfrac{b}{2V_a}p+C_{l_r}\tfrac{b}{2V_a}r+C_{l_{\delta_a}}\delta_a\qquad(C_n\ \text{igual})$$

Fuente: gryte2018, ec. (5), p. 828, y ec. (6), p. 829 (imprime $C_{m_q}\,b/(2V_a)$), y tabla IV, p. 831 (regresor $\tfrac{c}{2V_a}q$ de $C_m$); bohn2019, ec. (15), p. 526; beard2012, ec. (4.5), p. 45 (con $c/(2V_a)$), y (4.15)-(4.16), pp. 50-51.
Codigo: `PYFLY/pyfly.py`:1227-1229, 1235-1242 y 1245.
Nota: $C_{m_q}$ va con $b/(2V_a)$ (`pyfly.py`:1228), como en la ec. (6) de gryte2018; su tabla IV (p. 831), el codigo de los autores (github.com/krisgry/x8, `forces.m`:56, `P.C_m_q*P.c/(2*Va)*q`) y beard2012 (ec. 4.5, p. 45) usan $c/(2V_a)$. Con $b/c$ = 5.88, el amortiguamiento en cabeceo es 5.88 veces el de la forma con $c$ (D20). Con que longitud adimensionaliza XFLR5 su $C_{m_q}$ = -1.3 no esta comprobado. $C_{m_{fp}}$ no tiene fuente en la bibliografia. Los coeficientes de timon valen 0: el X8 no tiene timon (bohn2019, p. 526).

### (1.8) Empuje de la helice

$$V_d=V_a+\delta_t(k_m-V_a),\qquad T_p=\tfrac12\rho S_pC_pV_d(V_d-V_a),\qquad \mathbf F_{prop}=[T_p,0,0]^{\top}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $k_m$ | `k_motor` | 37.42 m/s |
| $S_p$ | `S_prop` | 0.10179 m² |
| $C_p$ | `C_prop` | 0.248 |

Fuente: bohn2019, §III.B, p. 526, ecs. (17)-(19) (*"The propeller thrust Tp is given by [48] as presented in [49]"*); sus fuentes primarias no estan en la bibliografia.
Codigo: `PYFLY/pyfly.py`:1247-1248; suma de fuerzas, 1251.
Nota: beard2012, §4.3.1, p. 53, da otro modelo; PyFly sigue a bohn2019. El par de la helice no lleva $\rho$ (bohn2019, ec. 20; `pyfly.py`:1249).

## 2. Viento y turbulencia

Del METAR del MROC salen dos numeros por escenario: el viento medio (m/s) y
el $W_{20}$ (kt) que fija la intensidad de Dryden. El simulador suma un
viento medio horizontal de direccion aleatoria y la rafaga de Dryden, y de
ahi salen $V_a$, $\alpha$ y $\beta$ (ec. 1.5).

`PYDRY/` = `PYFLY/dryden.py`.

### (2.1) Nudos a metros por segundo

$$v_{\mathrm{m/s}}=v_{\mathrm{kt}}\,\frac{1852}{3600}=0.514\,444\ldots\,v_{\mathrm{kt}}\ \text{(exacto)},\qquad v_{\mathrm{m/s}}\approx0.5144\,v_{\mathrm{kt}}\ \text{(factor del codigo)}$$

Fuente: nist811, §5.2, tabla 9, p. 10 (*"knot ... 1 nautical mile per hour = (1852/3600) m/s"*); apendice B.8, pp. 51-52.
Codigo: `mroc/dryden_mroc.py`:70 (`KNOTS_TO_MPS = 0.5144`), usado en 236, 241 y 248; `PYDRY/`:63.
Nota: el truncado, igual que PyFly, esta declarado (`dryden_mroc.py`:65-69; `VERIFICACION.md` §31); error relativo 8.6e-5. Con el exacto, `mroc_severo` daria 7.4974 m/s en vez de 7.4968; ambos redondean a 7.50.

### (2.2) Pies a metros

$$1\ \mathrm{ft}=0.3048\ \mathrm{m}\ \text{(exacto)},\qquad h_{20}=20\ \mathrm{ft}=6.096\ \mathrm{m},\qquad z_0=0.15\ \mathrm{ft}=0.04572\ \mathrm{m};\qquad \text{PyFly: } x_{\mathrm{ft}}=3.281\,x_{\mathrm{m}}$$

Fuente: nist811, B.8, p. 49 (factor exacto, en negrita; B.2, p. 40: *"A factor in boldface is exact"*). PyFly redondea 1/0.3048 = 3.280840 a 3.281 (error 4.9e-5, despreciable).
Codigo: `mroc/dryden_mroc.py`:73 y 187; `mroc/analisis_mroc.py`:89 y 216; `PYDRY/`:60-61, 77-80 y 110-112.

### (2.3) Viento del METAR y observacion valida

$$\text{ff}=\text{velocidad media de los 10 min previos},\qquad \text{G}f_mf_m\ \text{se informa}\iff f_m-\text{ff}\ge10\ \mathrm{kt}$$

$$\mathrm{valido}_i=[\mathrm{drct}_i\neq\varnothing]\wedge[\mathrm{sknt}_i\neq\varnothing]\wedge[\mathrm{sknt}_i\neq0]\wedge[\neg\mathrm{VRB}_i]\wedge[\mathrm{sknt}_i\le40\ \mathrm{kt}],\qquad 2012\le\text{ano}_i\le2025$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| `sknt` | ff, viento sostenido (columna del IEM) | kt |
| `gust` | $f_m$, racha (la OMM recomienda un promedio de 3 s) | kt |
| `drct` | direccion verdadera de donde sopla, a 10° | grados |
| validas | $n$ | 119.326 |
| eventos WS R07 | reportes con cizalladura declarada en la pista 07 | 299 (298 con sostenido, 192 con racha) |

Fuente: wmo2019, FM 15 METAR: regla 15.5.1, p. A-28 (*"the mean speed of the wind over the 10-minute period immediately preceding the observation"*); 15.5.2 (VRB) y 15.5.4 (calma), p. A-29; 15.5.5 y su nota, p. A-29 (racha si *"exceeds the mean speed by 5 m s-1 (10 knots) or more"*; *"peak gusts should represent a three-second average"*); grupo WS, 15.13.3, p. A-35. El techo de 40 kt y la ventana 2012-2025 son propios (`REFERENCIAS_PROTOCOLO.md` §10; `VERIFICACION.md` §17.1).
Codigo: `mroc/metar_mroc.py`:49-60; `mroc/analisis_mroc.py`:99, 102, 128-129, 139-144 y 226-231.

### (2.4) Media y percentiles

$$\bar x=\frac1n\sum_{i=1}^n x_i,\qquad Q(p)=x_{(j)}+\gamma\,(x_{(j+1)}-x_{(j)}),\quad j=\lfloor (n-1)p/100\rfloor+1,\quad \gamma=(n-1)p/100-\lfloor (n-1)p/100\rfloor$$

| Metrica | $n$ | media (kt) | p95 (kt) |
|---|---|---|---|
| sostenido | 119.326 | 8.2047 | 16 |
| cruzada | 119.326 | 3.348 | 8.756 |
| sostenido en WS R07 | 298 | 14.5738 | 22 |
| racha en WS R07 | 192 | 27.5469 | 35 |

Fuente: metodo `linear` de `numpy.percentile` (harris2020), el tipo 7 de Hyndman y Fan (1996), que no esta en la bibliografia.
Codigo: `mroc/analisis_mroc.py`:238-240, 250-252 y 277; `datos/percentiles.csv`.

### (2.5) Componentes cruzada y de frente respecto a la pista 07

$$\theta_i=\mathrm{drct}_i-\psi_{07},\qquad c_i=\mathrm{sknt}_i\sin\theta_i,\qquad f_i=\mathrm{sknt}_i\cos\theta_i;\qquad c^G_i=\begin{cases}|G_i\sin\theta_i| & G_i\ \text{existe y}\ G_i\le60\ \mathrm{kt}\\ |c_i| & \text{en otro caso}\end{cases}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\psi_{07}$ | rumbo verdadero de la pista 07 | 69.0° |
| $c_i$ | cruzada, positiva con viento por la derecha | kt |
| $f_i$ | de frente, positiva con viento de cara | kt |
| $G_i$ | racha | kt |

Fuente: $\psi_{07}$: cocesna2026, AD 2.12 (*"07 069º GEO"*; `VERIFICACION.md` §2.3). Direccion verdadera de donde sopla: wmo2019, 15.5.1, p. A-28. La descomposicion es trigonometria; milf8785c, 3.7.3.3, p. 53, escribe la cruzada como $u_{20}\sin\psi_w$. El tope de 60 kt es propio.
Codigo: `mroc/analisis_mroc.py`:67 y 188-201; sensibilidad al rumbo, 260-284 (`datos/sensibilidad_rumbo.csv`).
Nota: la cruzada no entra en los escenarios de entrenamiento (`analisis_mroc.py`:64-66). La tabla de sensibilidad de `VERIFICACION.md` §2.3 usa 70.0° como base; el codigo y el CSV, 69.0°.

### (2.6) Perfil de viento medio de la MIL-F-8785C

$$u_w(h)=u_{20}\,\frac{\ln(h/z_0)}{\ln(20/z_0)}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $h$ | altura sobre el terreno | ft |
| $u_{20}$ | viento medio a 20 ft | kt |
| $z_0$ | rugosidad | 0.15 ft en la categoria C; 2.0 ft en las demas |

Fuente: milf8785c, §3.7.3.2, p. 51, dentro de §3.7.3 (*"to be used for all Category C operations"*); categoria C (despegue, aproximacion, aterrizaje), §1.4, pp. 2-3.
Codigo: `mroc/analisis_mroc.py`:89 y 216; `mroc/dryden_mroc.py`:73 y 189.

### (2.7) Del anemometro a 10 m a $W_{20}$

$$W_{20}=u_{10}\,\frac{\ln(h_{20}/z_0)}{\ln(h_s/z_0)}=k\,u_{10},\qquad k=\frac{\ln(6.096/0.04572)}{\ln(10/0.04572)}=0.90813$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $h_s$ | altura del anemometro | 10 m |
| $k$ | factor (con la ley 1/7 descartada, 0.93173) | 0.90813 |

Fuente: milf8785c, §3.7.3.2, p. 51 (perfil); omm2024, §5.9.2, p. 234 (*"La exposicion normalizada de los instrumentos de viento sobre terreno abierto llano se efectua a 10 m por encima del suelo"*). Invertir el perfil y usarlo para esto es propio (`REFERENCIAS_PROTOCOLO.md` §10; `VERIFICACION.md` §17); la alternativa descartada es peterson1978.
Codigo: `mroc/dryden_mroc.py`:163-189 (187-189); `mroc/analisis_mroc.py`:84, 205-216 y 256; prueba en `tests/verificar.py`:108 (20 kt → 18.163 kt).
Nota: el codigo no extrapola el viento medio a la altura de vuelo (a 100 m seria 1.427 veces el de 10 m); declarado en el capitulo 4 de la memoria.

### (2.8) Intensidad de la turbulencia a baja altitud

$$W_{20}\in\{15,30,45\}\ \mathrm{kt}\ \text{(ligera, moderada, severa)},\qquad \sigma_w=0.1\,W_{20},\qquad \frac{\sigma_u}{\sigma_w}=\frac{\sigma_v}{\sigma_w}=\frac{1}{(0.177+0.000823\,h)^{0.4}}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $h$ | altitud, por debajo de 1000 ft | 328.1 ft en el codigo: $\sigma_u/\sigma_w$ = 1.3799 |

Fuente: milf8785c, §3.7.3.1, p. 51, y figura 9, p. 52 (15, 30 y 45 kt, leidos en la grafica); §3.7.3.4, p. 53 (*"sigma_w = 0.1 u20"*); figura 11, p. 56. mathworksdryden, seccion *"Low-Altitude Model (Altitude Under 1000 Feet)"*.
Codigo: `PYDRY/`:65-74, 83-85; `mroc/dryden_mroc.py`:64, 220 y 225.

### (2.9) Escalas de longitud

$$L_w=h,\qquad L_u=L_v=\frac{h}{(0.177+0.000823\,h)^{1.2}}\quad(10<h<1000\ \mathrm{ft})$$

Con $h$ = 328.1 ft: $L_u=L_v$ = 862.2 ft = 262.8 m; $L_w$ = 100 m.

Fuente: milf8785c, figura 10, p. 55; mathworksdryden, *"Low-Altitude Model"*.
Codigo: `PYDRY/`:88-90.

### (2.10) Espectros de Dryden

$$\Phi_{u_g}(\Omega)=\sigma_u^2\frac{2L_u}{\pi}\frac{1}{1+(L_u\Omega)^2},\qquad \Phi_{v_g}(\Omega)=\sigma_v^2\frac{L_v}{\pi}\frac{1+3(L_v\Omega)^2}{[1+(L_v\Omega)^2]^2},\qquad \Phi_{w_g}(\Omega)=\sigma_w^2\frac{L_w}{\pi}\frac{1+3(L_w\Omega)^2}{[1+(L_w\Omega)^2]^2}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\Omega$ | frecuencia espacial, $\omega/V$ | rad/ft |

Espectros unilaterales: la integral de 0 a infinito vale $\sigma^2$.

Fuente: milf8785c, §3.7.1.2, p. 47; §3.7.1, p. 45 (von Karman *"where feasible"*, Dryden *"permissible"*); §3.7.3.4, p. 53. Convenio unilateral: hoblit1988, §4.4.2, ec. (4.7), pp. 31-32.
Codigo: no se evaluan; se implementan con los filtros de la ec. 2.11.

### (2.11) Filtros de forma lineales

$$H_u=\sigma_u\sqrt{\tfrac{2L_u}{\pi V}}\frac{1}{1+\frac{L_u}{V}s},\qquad H_v=\sigma_v\sqrt{\tfrac{L_v}{\pi V}}\frac{1+\frac{\sqrt3L_v}{V}s}{(1+\frac{L_v}{V}s)^2},\qquad H_w=\sigma_w\sqrt{\tfrac{L_w}{\pi V}}\frac{1+\frac{\sqrt3L_w}{V}s}{(1+\frac{L_w}{V}s)^2}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $V$ | velocidad nominal | 18 m/s (ec. 2.16); 25 m/s en la replica |
| $L_u/V$, $L_w/V$ | constantes de tiempo | 14.60 s; 5.56 s |

Fuente: mathworksdryden, seccion *"Algorithms"* (*"The forming filters are derived from the spectral square roots of the spectrum equations"*): $|H(j\omega)|^2=\Phi(\Omega)/V$. beard2012, §4.4, p. 55, da las mismas formas multiplicadas por $\sqrt\pi$ (otro convenio para la intensidad del ruido); hoblit1988, §10.4, pp. 170-171 (la p. 171 imprime $\sqrt{\tau/\eta}$; se lee $\sqrt{\tau/\pi}$, como en el filtro de von Karman de la misma pagina).
Codigo: `PYDRY/`:92-100 y 110-112.

### (2.12) Rafagas angulares

$$H_p=\sigma_w\sqrt{\tfrac{0.8}{V}}\frac{(\pi/4b)^{1/6}}{L_w^{1/3}(1+\frac{4b}{\pi V}s)},\qquad H_q=-\frac{s/V}{1+\frac{4b}{\pi V}s}H_w,\qquad H_r=+\frac{s/V}{1+\frac{3b}{\pi V}s}H_v$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $b$ | envergadura del X8 | 2.1 m |
| $4b/(\pi V)$, $3b/(\pi V)$ | constantes de tiempo | 0.1485 s; 0.1114 s |

Fuente: milf8785c, §3.7.5, p. 58: *"The angular velocities due to turbulence are equivalent in effect to airplane angular velocities"*, con $-\dot\alpha_g=q_g=\partial w_g/\partial x$, $p_g=-\partial w_g/\partial y$, $r_g=-\partial v_g/\partial x$, y los espectros de $p_g$, $q_g$ y $r_g$; p. 60 (*"q_g is correlated with w_g, and r_g is correlated with v_g"*). mathworksdryden, *"Algorithms"*: $H_q=\pm\ldots H_w$, $H_r=\mp\ldots H_v$, con tres variantes (*"defined in the specifications as three variations"*); el signo superior es la opcion *"Continuous Dryden (+q -r)"* ($q_g=\partial w_g/\partial x$, $r_g=-\partial v_g/\partial x$, la definicion de la MIL-F-8785C) y el inferior la *"(-q +r)"* ($q_g=-\partial w_g/\partial x$, $r_g=\partial v_g/\partial x$), que la pagina no atribuye a ninguna norma. PyFly toma la rama inferior.
Codigo: `PYDRY/`:102-108, 113-115 (signos, 114-115) y 191-193; `mroc/dryden_mroc.py`:145-147; resta de la rafaga angular, `PYFLY/pyfly.py`:1184-1186.
Nota: PyFly alimenta $H_q$ con el ruido de $H_v$ y $H_r$ con el de $H_w$ (`PYDRY/`:192-193), con lo que la correlacion que pide la norma queda cruzada. Desde el 24 sep 2026, `MROCDrydenGustModel.simulate` (`mroc/dryden_mroc.py`) da a $H_q$ el ruido de $H_w$ y a $H_r$ el de $H_v$ (D12, seccion 11; `VERIFICACION.md` §32.2). La rama de PyFly es la contraria a la definicion de la norma, pero PyFly resta la rafaga angular ($\boldsymbol\omega_r=\boldsymbol\omega-\boldsymbol\omega_w$, ec. 2.18; bohn2019, ec. 8). Con $w_g$ positiva hacia abajo, un gradiente $\partial w_g/\partial x$ da el mismo flujo relativo que un cabeceo $q=\partial w_g/\partial x$: la norma lo suma ($q+q_g$) y PyFly, al restar la rama inferior, obtiene lo mismo; con $r$, igual. Equivalencia propia: ninguna fuente de la bibliografia dice si $\boldsymbol\omega_g$ se suma o se resta (beard2012, §4.4, pp. 54-57, no modela rafagas angulares; hoblit1988 no define $q_g$ ni $r_g$). Con el ruido cruzado el signo no tenia efecto estadistico; con la correccion D12 fija el de la correlacion entre $q_g$ y $w_g$, que con esta equivalencia es la de la norma.

### (2.13) Escalado lineal para un $W_{20}$ cualquiera (MROC)

$$H_j(s;W_{20})=\frac{W_{20}}{15\ \mathrm{kt}}\,H_j(s;15\ \mathrm{kt}),\qquad j\in\{u,v,w,p,q,r\}$$

Fuente: se deduce de milf8785c, §3.7.3.4, p. 53, y figura 11, p. 56: $\sigma_w\propto W_{20}$, $\sigma_{u,v}\propto\sigma_w$, y los denominadores solo dependen de $L(h)$, $V$ y $b$. Derivacion propia, comprobada en `VERIFICACION.md` §1.2-1.3.
Codigo: `mroc/dryden_mroc.py`:92-103.

### (2.14) Ruido blanco de entrada

$$\eta_k=\sqrt{\pi/\Delta t}\;n_k,\qquad n_k\sim\mathcal N(0,1)\ \text{i.i.d.};\qquad \sigma_\eta^2=\Phi_\eta\,\omega_N,\quad \omega_N=\pi/\Delta t,\quad \Phi_\eta=1$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\Delta t$ | paso del ruido | 0.01 s |
| $\Phi_\eta$ | densidad espectral unilateral del ruido | 1 |

Fuente: el factor se deduce de la pagina del bloque *Band-Limited White Noise* de MathWorks (https://www.mathworks.com/help/simulink/slref/bandlimitedwhitenoise.html, copia de Wayback del 28 abr 2026; no esta en la bibliografia): *"This block approximates the covariance of white noise as the Noise power divided by tc"* y *"the average PSD value is π times smaller than the Noise power"*, por el paso de bilateral en Hz a unilateral en rad/s. $\Phi_\eta$ = 1 unilateral pide *Noise power* = π y varianza π/Δt, lo mismo que el area de la densidad unilateral hasta Nyquist (hoblit1988, §4.4.2, ec. 4.7, pp. 31-32). mathworksdryden solo dice *"unit variance white noise signal"* (en *Parameters*); su bloque discreto usa ruido de varianza unidad con ganancia $\sigma_u\sqrt{2VT/L_u}$, que es el Euler del $H_u$ de la ec. 2.11 con $\eta_k=\sqrt{\pi/T}\,n_k$ (comprobacion propia). Con $\Phi_\eta$ = 1, el filtro de hoblit1988, §10.4, p. 171, es el $H_w$ de la ec. 2.11 (leyendo $\sqrt{\tau/\pi}$ por la errata $\sqrt{\tau/\eta}$). `lsim` interpola el ruido y su densidad cae como $\mathrm{sinc}^4(\omega\Delta t/2)$: la sigma prevista es 0.9998 de la teorica en u y v, 0.9994 en w y 0.9845 en p. Comprobacion con `MROCDrydenGustModel` (20 semillas de 2000 s, $h$ = 100 m, $V$ = 18 m/s, $W_{20}$ = 13.2 kt), sigma simulada / teorica: 0.982 (u), 0.985 (v), 0.992 (w), 0.983 (p) con las semillas 100-119, y 0.978, 0.986, 0.998 y 0.985 con las 0-19; las diferencias en u, v y w son de muestreo (error tipico de la media, 0.6-1.7 %) y la de p, la de la interpolacion. $\sigma_p$ teorica, integrando el espectro de milf8785c, p. 58, con la ec. 4.7 de hoblit1988: $0.9543\,\sigma_w/(L_wb^2)^{1/3}$, derivacion propia (la norma no la da cerrada).
Codigo: `PYDRY/`:136-137, 149-153 y 187-193; `mroc/dryden_mroc.py`:120-121 y 139-147.

### (2.15) Integracion de los filtros

$$\mathbf x_{k+1}=e^{A\Delta t'}\mathbf x_k+B_{d0}\eta_k+B_{d1}\eta_{k+1},\qquad y_k=C\mathbf x_k+D\eta_k,\qquad \Delta t'=\frac{L\,\Delta t}{L-1}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $L$ | `turbulence_sim_length` = `steps_max` | 2000 al entrenar, 1500 al evaluar |
| $\Delta t'$ | paso real de la rejilla | 0.0100050 s ($L$ = 2000) |

Discretizacion exacta con la entrada interpolada linealmente entre muestras; el episodio entero se simula en el primer paso y la muestra $y_k$ se mantiene durante el paso $k$ del integrador.

Fuente: codigo de scipy (virtanen2020): `scipy/signal/_ltisys.py`:2066 (`lsim`, `interp=True`) y 2255-2275. La retencion por paso es de PyFly, sin fuente.
Codigo: `PYDRY/`:13, 30 y 164-166; `PYFLY/pyfly.py`:734-740, 1089-1090, 1185 y 1385; `fixed_wing.py`:40.

### (2.16) Altitud y velocidad nominales de Dryden

$$h=100\ \mathrm{m}\ (328.1\ \mathrm{ft}),\qquad V=18\ \mathrm{m/s}\ (59.06\ \mathrm{ft/s})$$

Fuente: $h$ = 100 m es el defecto de PyFly (`PYDRY/`:45), sin fuente externa (`REFERENCIAS_PROTOCOLO.md` §10), dentro del modelo de baja altitud (milf8785c, figura 10, p. 55; §3.8.1, p. 60). $V$: bohn2019, §IV.D, p. 529 (*"the Skywalker X8's nominal airspeed of 18 m/s"*); que sea constante, beard2012, §4.4, p. 55 (*"The Dryden models are typically implemented assuming a constant nominal airspeed Va0"*). Eleccion propia (`VERIFICACION.md` §20).
Codigo: `mroc/env.py`:54-55, 79 y 177-183; `mroc/dryden_mroc.py`:79 y 92; `mroc/replica_paper.py`:123-124 (25 m/s); `mroc/densidad_mroc.py`:53 (misma altura para la densidad).
Nota: $h$ no sigue a la altitud del avion. En PyFly 0.1.2, por el defecto de orden de argumentos (desde el commit `4150d82` de pyfly, 23 abr 2020), $h$ vale 2.1 m; en el PyFly del paper (`c6353e0`, 13 nov 2019) la llamada coincidia con la firma y $h$ y $V$ tomaban sus defectos, 100 m y 25 m/s (`VERIFICACION.md` §1.1). bohn2019 no menciona la altitud.

### (2.17) Sorteo del viento medio

$$\mathbf w_s^n=M[\cos r,\ \sin r,\ 0]^{\top},\qquad r\sim\mathcal U[0,2\pi)$$

PyFly original: $w_n\sim\mathcal U(-M,M)$, $w_e\sim\mathcal U(\pm\sqrt{M^2-w_n^2})$, $w_d=\sqrt{M^2-w_n^2-w_e^2}$, con $E[w_d]=(\pi/4)^2M\approx0.617\,M$.

Fuente: bohn2019, §IV.D, p. 529: *"a steady wind component, with randomized orientation and a magnitude of 7 m/s, 15 m/s, 23 m/s and 0 m/s"*. Viento horizontal: propio (`VERIFICACION.md` §18; `REFERENCIAS_PROTOCOLO.md` §7). La forma cerrada $(\pi/4)^2$ es derivacion propia y confirma el 62 % simulado en `VERIFICACION.md` §18.
Codigo: `mroc/env.py`:156-163 (y 249-277, la velocidad inicial respecto al aire, ec. 2.18); `mroc/escenarios.py`:84-85; PyFly original, `PYFLY/pyfly.py`:677-685.

### (2.18) Viento total en ejes cuerpo y velocidad angular relativa

$$\mathbf V_w^b=R_v^b(\phi,\theta,\psi)\,\mathbf w_s^n+[u_{wg},v_{wg},w_{wg}]^{\top},\qquad \boldsymbol\omega_r=\boldsymbol\omega-[p_{wg},q_{wg},r_{wg}]^{\top}$$

Fuente: beard2012, §4.4, pp. 55-56 (*"The stochastic (gust) component of the wind is typically expressed in the aircraft body frame"*) y ec. (2.5), p. 15; bohn2019, §III.A, p. 526, ecs. (7)-(8); milf8785c, §3.7.5, p. 58 (*"The angular velocities due to turbulence are equivalent in effect to airplane angular velocities"*).
Codigo: `PYFLY/pyfly.py`:1184-1186 y 1384-1390. La velocidad relativa, $V_a$, $\alpha$ y $\beta$ siguen en la ec. 1.5.
Estado inicial con viento sorteado: $\mathbf v^b(0)=\mathbf v^b_{aire}+R_v^b\,\mathbf w_s^n$, con $\mathbf v^b_{aire}$ la velocidad sorteada o la del caso, de modo que $V_a(0)=\lVert\mathbf v^b_{aire}\rVert$ (las rafagas valen 0 en $t=0$). Asi estan hechos los conjuntos con viento de los autores ($V_a=\lVert\mathbf v-R_v^b\mathbf w\rVert$ exacto en sus 300 casos). `mroc/env.py`:249-277; corregido el 25 sep 2026 (D29; `VERIFICACION.md` §36).
Nota: la MIL-F-8785C (p. 60) orienta $u_g$ con el viento medio relativo y $w_g$ en vertical; PyFly suma las rafagas en ejes cuerpo, como beard2012 (D13). La ec. (10) de bohn2019 (p. 526) imprime $\alpha=\tan^{-1}(u_r/w_r)$; PyFly usa la forma correcta de beard2012, ec. (2.8), p. 20.

### (2.19) Escenarios

$$W_{20}^{esc}=\mathrm{round}_{0.1}\big(k\,\bar x^{esc}\big),\qquad M^{esc}=\mathrm{round}_{0.01}\big(0.5144\,\bar x^{esc}\big),\qquad \sigma_w=0.1\,W_{20},\ \ \sigma_u=\sigma_v=1.3799\,\sigma_w$$

| Escenario | $\bar x$ (kt) | $W_{20}$ (kt) | $\sigma_w$ (m/s) | $\sigma_u=\sigma_v$ (m/s) | $M$ (m/s) | $\rho$ (kg/m³) |
|---|---|---|---|---|---|---|
| `sin_turbulencia` | | sin turbulencia | 0 | 0 | 0 | 1.225 |
| `generico_light` | | 15.0 | 0.7716 | 1.0648 | 7.0 | 1.225 |
| `generico_moderate` | | 30.0 | 1.5432 | 2.1296 | 15.0 | 1.225 |
| `generico_severe` (solo descriptivo, desde el 25 sep 2026) | | 45.0 | 2.3148 | 3.1942 | 23.0 | 1.225 |
| `mroc_tipico` | media del sostenido valido: 8.2047 | 7.5 | 0.3858 | 0.5324 | 4.22 | 1.0502 |
| `mroc_severo` | media del sostenido en WS R07: 14.5738 | 13.2 | 0.6790 | 0.9370 | 7.50 | 1.0502 |
| `mroc_extremo` | media de la racha en WS R07: 27.5469 | 25.0 | 1.2860 | 1.7746 | 14.17 | 1.0502 |
| `control_densidad` | | 15.0 | 0.7716 | 1.0648 | 7.0 | 1.0502 |

Fuente: genericos: bohn2019, §IV.D, p. 529 (7 y 15 m/s) y ec. 2.8. MROC: `datos/percentiles.csv` (columnas `media` y `W_20_equivalente_media`); la eleccion de estadisticos es propia (`REFERENCIAS_PROTOCOLO.md` §7; `VERIFICACION.md` §17-17.1).
Codigo: `mroc/dryden_mroc.py`:220-248 ($W_{20}$ como literales); `mroc/escenarios.py`:60-85; `scenarios/*.json`; `mroc/env.py`:158.
Nota: el redondeo de $W_{20}$ a 0.1 kt (7.451 → 7.5, +0.66 %) y que la media de `mroc_tipico` excluya calmas y VRB se declaran desde el 24 sep 2026 (D15; `REFERENCIAS_PROTOCOLO.md` §7); la descripcion del escenario dice "sin calmas ni VRB". `mroc_extremo` usa la racha, un pico de 3 s, como viento medio y como base de $W_{20}$, que la norma define como viento medio (D14). La severa (45 kt), `generico_severe`, solo es descriptiva (`REFERENCIAS_PROTOCOLO.md` §9, punto 14).

## 3. Densidad del aire

La densidad entra en el simulador como una constante por escenario (ec. 3.7),
que multiplica todas las fuerzas y momentos aerodinamicos y el empuje (ecs.
1.6-1.8). En los escenarios del MROC es la media, sobre los METAR de
2012-2025, de la densidad del aire humedo a 100 m sobre el campo.

### (3.1) Conversion de unidades de los campos del METAR (IEM)

$$t=\frac{t_F-32}{1.8},\qquad T=t+T_0,\qquad \mathrm{QNH}=33.86389\,\mathrm{alti}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $t_F$ | `tmpf`, `dwpf` del IEM | °F |
| $t$, $T$ | temperatura Celsius y termodinamica | °C, K |
| $T_0$ | cero Celsius | 273.15 K (exacto) |
| alti | reglaje altimetrico del IEM | inHg |
| 33.86389 | 1 inHg convencional | hPa/inHg |

Fuente: nist811, §4.2.1.1, p. 5 (*"T0 = 273.15 K by definition"*); apendice B.8, p. 48 ($t$/°C = ($t$/°F - 32)/1.8) y p. 50 (*"inch of mercury, conventional (inHg) ... 3.386 389 E+03"* Pa). Unidades de los campos: pagina de descarga del IEM (clave iem), consultada el 24 sep 2026.
Codigo: `mroc/densidad_mroc.py`:78 (`INHG_A_HPA`), 146-148 (`f_a_c`), 140, 159-162.
Nota: el METAR da $t$ y $t_d$ redondeadas al grado (wmo2019, regla 15.11.1, p. A-34) y los del MROC el QNH en centesimas de pulgada de mercurio (grupo A; faa2026, sec. 24.4.3.11, p. 24-18), unos 0.34 hPa. La regla 15.12.1 de wmo2019 (p. A-35: QNH *"rounded down to the nearest whole hectopascal"*, grupo Q) no se aplica a esos reportes.

### (3.2) Presion de vapor de saturacion (Magnus, coeficientes de Alduchov y Eskridge)

$$e_w(t)=6.1094\,\exp\!\left(\frac{17.625\,t}{243.04+t}\right)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $e_w$ | presion de vapor de saturacion sobre agua plana | hPa |
| $t$ | temperatura | °C |

Fuente: alduchov1996, §6, p. 608, ec. (21): *"the approximation AERK is recommended"*; valida de -40 a 50 °C, error relativo maximo < 0.384 %.
Codigo: `mroc/densidad_mroc.py`:107-118 (formula en 118).
Nota: para aire humedo la misma fuente recomienda la ec. (22), p. 608, con el factor de mejora $f=1.00071\,e^{0.0000045p}$; el codigo no lo aplica (discrepancia D18). La variante de la OMM (omm2024, anexo 4.B, p. 215, ec. 4.B.1: 6.112, 17.62, 243.12) difiere un -0.028 % a 17.6 °C.

### (3.3) Presion de vapor a partir del punto de rocio

$$e=e_w(t_d),\qquad t_d\leftarrow\min(t_d,\,t)$$

Fuente: omm2024, §4.1.1, p. 172 (definicion del punto de rocio), y anexo 4.B, p. 215, ecs. 4.B.2, 4.B.5 y 4.B.6 ($e'=f(p)\,e_w(t_d)$); picard2008, apendice A.1, ec. (A1.3), p. 153.
Codigo: `mroc/densidad_mroc.py`:141 y 160 (recorte).
Nota: el recorte $t_d\le t$ es propio y declarado en el codigo (156-158); en 2012-2025 no actua sobre ningun reporte. Se omite $f$: sube $e$ entre +0.36 % y +0.48 % y baja $\rho$ un -0.003 %.

### (3.4) Presion de estacion a partir del QNH

$$p=\mathrm{QNH}\left(1-\frac{L\,H}{T_0}\right)^{\frac{g_0M_0}{R^*L}},\qquad \frac{g_0M_0}{R^*L}=5.255876$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $H$ | altura: 929 m (aerodromo) o 1029 m (vuelo) | m |
| $L$ | gradiente termico | 0.0065 K/m |
| $T_0$ | temperatura al nivel del mar | 288.15 K |
| $g_0$ | gravedad estandar | 9.80665 m/s² |
| $M_0$ | masa molar media al nivel del mar | 0.0289644 kg/mol |
| $R^*$ | constante de los gases (USSA) | 8.31432 J/(mol K) |

Fuente: noaa1976, §1.3.1, p. 12, ec. (33a), con $b=0$ y $P_b$ = QNH (la fuente usa $P_0$ = 1013.25 hPa); constantes en la tabla 2, p. 2, la tabla 4, p. 3 y §1.2.4, p. 9. Elevacion: cocesna2026, AD 2.2.
Codigo: `mroc/densidad_mroc.py`:49, 72-75, 92-104 (formula en 104), 165 y 169-170.
Nota: que es el QNH lo define la OACI: *"Altimeter sub-scale setting to obtain elevation when on the ground"* (airservices2026, que reproduce el significado del PANS-ABC, Doc 8400, 9.a ed., enmienda 34; PDF leido el 3 oct 2026; el Doc 8400 es de pago). wmo2019 §15.12, p. A-35, define el grupo Q del METAR y su redondeo; los METAR del MROC usan el grupo A, en pulgadas de mercurio (faa2026, sec. 24.4.3.11, p. 24-18), y el IEM lo entrega en pulgadas (campo `alti`). Fuente de la inversion (4 oct 2026): faa2026, sec. 8.4, p. 8-10: *"The standard for graduating the altimeter is the standard atmosphere"*. Con la definicion de la OACI, la presion de estacion es la que la atmosfera estandar da a la elevacion del aerodromo con el QNH como presion de referencia. La ec. (33a) usa altitud geopotencial y el codigo la geometrica: 1.6e-5 relativo en $p$, despreciable. Con QNH 1013.25 a 929 m da 906.51 hPa (`tests/verificar.py`:556-559). `REFERENCIAS_PROTOCOLO.md` §10.

### (3.5) Densidad del aire humedo

$$\rho=\frac{p-e}{R_d\,T}+\frac{e}{R_v\,T},\qquad R_d=\frac{R}{M_a},\quad R_v=\frac{R}{M_v}$$

equivalente a la ec. (1) de CIPM-2007 con $Z=1$ y $x_v=e/p$:

$$\rho=\frac{pM_a}{Z\,R\,T}\left[1-x_v\left(1-\frac{M_v}{M_a}\right)\right]$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $p$, $e$ | presion total y de vapor | Pa |
| $R$ | constante molar de los gases (CODATA 2006) | 8.314472 J/(mol K) |
| $M_a$ | masa molar del aire seco ($x_{CO_2}$ = 0.0004) | 0.02896546 kg/mol |
| $M_v$ | masa molar del agua | 0.01801528 kg/mol |
| $R_d$, $R_v$ | constantes especificas | 287.048; 461.523 J/(kg K) |
| $Z$ | factor de compresibilidad | 1 (supuesto) |

Fuente: picard2008, §2.1: ec. (1), $R$ y $M_a$ en p. 150; $M_v$ y $1-M_v/M_a$ = 0.3780 en p. 151.
Codigo: `mroc/densidad_mroc.py`:61-63, 121-143 (142-143), 166 y 173.
Nota: frente a CIPM-2007 completa: $Z$ = 1 (declarado en el docstring, 128-137; la ec. A1.4, p. 153, da $Z$ = 0.99965), $f$ = 1 y $p_{sv}$ por Magnus en vez de A1.1-A1.3 (sin declarar hasta el 24 sep 2026, D18). Efecto conjunto medido: 1.05022 frente a 1.05054 con CIPM completa, -0.031 %. El rango de CIPM es 600-1100 hPa y 15-27 °C (apendice A.3, p. 154); el 8.7 % de los reportes de 2012-2025 pasa de 27 °C. La prueba ISA de `tests/verificar.py`:552-554 da 1.225022, no 1.225 exacto. `VERIFICACION.md` §4 y §31.

### (3.6) Densidad a la altura nominal de vuelo

$$p_v=\mathrm{QNH}\Big(1-\tfrac{L(H_{AD}+h_v)}{T_0}\Big)^{5.255876},\qquad t_v=t-L\,h_v,\qquad t_{d,v}=\min(t_d,t_v),\qquad \rho_v=\rho(t_v,t_{d,v},p_v)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $h_v$ | altura nominal de vuelo sobre el campo | 100 m |
| $H_{AD}$ | elevacion del MROC | 929 m |

Fuente: $h_v$ es el defecto `h=100` de `PYFLY/dryden.py`:45 (`REFERENCIAS_PROTOCOLO.md` §10); $p_v$, ec. 3.4. Propios: aplicar el gradiente ISA a la temperatura real y mantener $t_d$ con la altura.
Codigo: `mroc/densidad_mroc.py`:53 y 169-173; `mroc/env.py`:54.
Nota: ±0.65 K en $t_v$ mueve $\rho$ ∓0.22 %; el termino de vapor entero pesa -0.85 %, lo que acota el efecto de $t_d$ constante.

### (3.7) Valor del escenario

$$\rho_{MROC}=\frac1N\sum_{i=1}^{N}\rho_{v,i},\qquad N=129\,291\ \Rightarrow\ 1.0502\ \mathrm{kg/m^3};\qquad \rho_{std}=1.225\ \mathrm{kg/m^3}$$

| Donde | $\rho$ (kg/m³) | Linea |
|---|---|---|
| Defecto de PyFly | 1.2250 | `PYFLY/pyfly_config.json`:3; leido en `PYFLY/pyfly.py`:928 |
| `RHO_ESTANDAR` | 1.225 | `mroc/escenarios.py`:37 (noaa1976, tabla I, p. 52, fila 0 m) |
| `RHO_MROC` | 1.0502 | `mroc/escenarios.py`:50 |
| `sin_turbulencia`, `generico_light`, `generico_moderate`, `generico_severe` | 1.225 | `scenarios/*.json`:8 |
| `mroc_tipico`, `mroc_severo`, `mroc_extremo`, `control_densidad` | 1.0502 | `scenarios/*.json`:8 |
| Replica del paper y [C-train]/[C-eval] | 1.225 | `mroc/replica_paper.py`:64 y 109; fixed-wing-gym no fija `rho` |

Fuente: propia (media aritmetica), justificada por la variacion estacional del 0.5 % (`VERIFICACION.md` §4).
Codigo: `mroc/densidad_mroc.py`:151-154 y 233-240; `datos/densidad.csv` (fila `rho_altura_vuelo`, 1.0502165). Cadena: `escenarios.crear_env` (137-150) → `MROCFixedWingEnv` (`env.py`:71) → `PYFLY/pyfly.py`:878-882, 914-915, 928.
Nota: hasta el 24 sep 2026 la media incluia 53 reportes con QNH imposible (de 2.0 a 1693 hPa) y daba 1.0501; desde entonces se descartan los QNH fuera de los extremos mundiales de la OMM, 870-1083.8 hPa (omm2025extremos, p. 1; `mroc/densidad_mroc.py`, `QNH_MIN_HPA`), y da 1.0502 (+0.014 %). D19, seccion 11.

## 4. Accion y observacion del agente

### (4.1) Escalado de la accion

$$\tilde a_j=\operatorname{clip}(a_j,-1,1),\qquad \delta^c_j=\delta_{j,\min}+\frac{\tilde a_j+1}{2}\left(\delta_{j,\max}-\delta_{j,\min}\right),\qquad j\in\{e,a,t\}$$

Con los limites del codigo: $\delta_e^c=2.5^\circ+32.5^\circ\,\tilde a_e$, $\delta_a^c=32.5^\circ\,\tilde a_a$, $\delta_t^c=(\tilde a_t+1)/2$.

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $a_j$ | accion de la politica, sin recortar | adimensional |
| $[\delta_{e,\min},\delta_{e,\max}]$ | elevador virtual, $(\delta_{e,r}+\delta_{e,l})/2$ en los extremos de los elevones | [-30°, 35°] |
| $[\delta_{a,\min},\delta_{a,\max}]$ | aleron virtual, $(-\delta_{e,r}+\delta_{e,l})/2$ | [-32.5°, 32.5°] |
| $[\delta_{t,\min},\delta_{t,\max}]$ | acelerador | [0, 1] |

Fuente: bohn2019, §IV.B, p. 528: *"The actions produced by the controller are therefore clipped to this range, and subsequently scaled to fit the actuator ranges as described in Section III"*. La formula lineal solo esta en [C-env].
Codigo: `fixed_wing.py`:349-354 (recorte y llamada), 439-459 (formula en 459), 140-178 (limites tomados del simulador); `PYFLY/pyfly.py`:502-526 (limites virtuales desde los elevones); `CFG`:109-112. El PID manda en unidades fisicas, sin escalado (`mroc/evaluar.py`:111-113).
Nota: la accion nula da $\delta_e$ = +2.5° por la asimetria de los elevones (D2). SB3 no recorta en la practica, porque el espacio de accion declarado va hasta ±float32 max (`CFG`:113-128; `SB3/common/on_policy_algorithm.py`:216); el historial guarda la accion sin recortar (`fixed_wing.py`:345; `VERIFICACION.md` §26).

### (4.2) Error de seguimiento (`"value": "relative"`)

$$e_{\phi,k}=\big((\phi_k-\phi^d_k+\pi)\bmod 2\pi\big)-\pi\in[-\pi,\pi),\qquad e_{\theta,k}=\theta^d_k-\theta_k,\qquad e_{V_a,k}=V^d_{a,k}-V_{a,k}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $e_{\phi}$ | error de alabeo, estado menos objetivo, envuelto (el alabeo tiene `wrap`) | rad |
| $e_{\theta},\ e_{V_a}$ | objetivo menos estado | rad, m/s |
| superindice $d$ | objetivo vigente | |

Fuente: bohn2019, §V.A, p. 530: *"the state errors"*. El paper no da el signo; el resto es de [C-env].
Codigo: `fixed_wing.py`:890-900 (`_get_error`), 902-914 (`_get_angle_dist`); `PYFLY/pyfly_config.json`:17; `CFG`:67-87.
Nota: el signo del alabeo esta declarado en `REFERENCIAS_PROTOCOLO.md` §3 y `VERIFICACION.md` §25. La recompensa y las metricas usan el valor absoluto o el signo relativo al error inicial, asi que no dependen de el.

### (4.3) Objetivo de Va de clase `compensate`

El objetivo de Va se mueve durante el episodio para compensar la gravedad segun el cabeceo objetivo. Si $\theta^d\le-2.5^\circ$:

$$V_{end}=28.434-40.0841\,\theta^d,\qquad s=\begin{cases}7 & V_a^d<0.95V_{end}\\ 7\max\!\left(0,1-\dfrac{V_a^d}{1.5V_{end}}\right) & 0.95V_{end}\le V_a^d\le V_{end}\\ 0 & V_a^d>V_{end}\end{cases},\qquad V^d_{a,k+1}=V^d_{a,k}+\left(s\,(-\theta^d)-0.25\right)\Delta t$$

Si $\theta^d\ge5^\circ$:

$$V_{end}=26.27-41.2529\,\theta^d,\qquad V^d_{a,k+1}=\begin{cases}V^d_{a,k}+\dfrac{V_{end}-V^d_{a,k}}{150} & V^d_{a,k}>V_{end},\ n<750\\ V_{end} & V^d_{a,k}>V_{end},\ n\ge750\\ V^d_{a,k} & \text{en otro caso}\end{cases}$$

En cualquier otro caso, $V^d_{a,k+1}=V^d_{a,k}$.

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\theta^d$ | objetivo de cabeceo (clase `constant`) | rad |
| $n$ | pasos desde que se sorteo el objetivo | pasos |
| $\Delta t$ | paso | 0.01 s |

Fuente: sin fuente. Solo [C-env], con los comentarios *"Compensate the effects of gravity on airspeed"* (linea 952) y *"Converged velocity at 85 % throttle"* (961).
Codigo: `fixed_wing.py`:944-976 (rama de Va, 945-972), aplicado en 401-404, despues de calcular la recompensa; `CFG`:152 y 160.
Nota: `VERIFICACION.md` §15 y §19 lo describen sin formula; por el, el PID actualiza su referencia en cada paso (`VERIFICACION.md` §19).

### (4.4) Vector de observacion (60 valores)

$$\mathbf{o}_k=\left[\mathbf{b}_k,\mathbf{b}_{k-1},\dots,\mathbf{b}_{k-4}\right]\in\mathbb{R}^{60},\qquad \mathbf{b}_n=\left[\phi_n,\theta_n,V_{a,n},p_n,q_n,r_n,e_{\phi,n},e_{\theta,n},e_{V_a,n},\Delta_{e,n},\Delta_{a,n},\Delta_{t,n}\right]$$

$$\Delta_{j,n}=\sum_{m=n-3}^{n}\left|a_{j,m}-a_{j,m-1}\right|\quad\text{(solo los terminos que existen)}$$

Para los bloques anteriores al inicio del episodio, los estados y errores toman el valor inicial; $\Delta_j$ es la posicion del actuador reescalada a [-1, 1], $2(\delta-\delta_{\min})/(\delta_{\max}-\delta_{\min})-1$; y a cada entrada del bloque se le suma $u\sim\mathcal{U}(-\Delta t,\Delta t)$, un sorteo por bloque.

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $p,q,r$ | velocidades angulares, ejes cuerpo | rad/s |
| `length` | pasos apilados | 5 |
| `normalize`, `noise` | normalizacion interna y ruido de sensor | apagada; varianza 0 |

Fuente: bohn2019, §V.A, p. 530: *"the current airspeed and roll and pitch angles, the current angular velocities of the UAV, and the state errors"*, *"(five was found to a good choice)"*; §IV, p. 527: *"it also includes a moving average of previous actuator setpoints"*, *"No sensor noise is added"*.
Codigo: `fixed_wing.py`:776-846 (790-795, ruido de reinicio; 813-828, entradas de accion; se ejecuta la rama de 826 porque `scale_space` es true); `CFG`:4-106; `mroc/env.py`:189-202 (float32).
Nota: declarados la suma de cambios en lugar de media movil, el ruido de ±dt y los 5 pasos (`REFERENCIAS_PROTOCOLO.md` §3; `VERIFICACION.md` §25 y §26; `config/README.md`). La suma usa la accion cruda $a$, no la consigna $\delta^c$ (`VERIFICACION.md` §26).

### (4.5) Limites corregidos del espacio de observacion

$$\text{low}_j=\text{scale\_low}-\Delta t\quad(\text{con length}>1),\qquad \text{high}_j=+\infty\qquad\text{(entradas de accion)}$$

Fuente: propia; no cambia el entrenamiento (`VERIFICACION.md` §26 y §31).
Codigo: `mroc/env.py`:108-133 (126 y 129).

## 5. Recompensa

La recompensa del paper (ec. 5.1) no se implementa tal cual: el codigo de los
autores cambia dos escalados, quita el tope del termino de accion, anade un
termino de limites y una penalizacion por fallo. Se replica el codigo
(`REFERENCIAS_PROTOCOLO.md` §3, fila Recompensa). La suma completa es la ec.
5.5.

### (5.1) Recompensa del paper

$$R_\phi=\operatorname{clip}\!\left(\frac{|\phi-\phi^d|}{\zeta_1},0,\gamma_1\right),\quad R_\theta=\operatorname{clip}\!\left(\frac{|\theta-\theta^d|}{\zeta_2},0,\gamma_2\right),\quad R_{V_a}=\operatorname{clip}\!\left(\frac{|V_a-V_a^d|}{\zeta_3},0,\gamma_3\right)$$

$$R_{\delta^c}=\operatorname{clip}\!\left(\frac{\sum_{j\in\{a,e,t\}}\sum_{i=0}^{4}\left|\delta^c_{j,t-i}-\delta^c_{j,t-1-i}\right|}{\zeta_4},0,\gamma_4\right),\qquad R_t=-\left(R_\phi+R_\theta+R_{V_a}+R_{\delta^c}\right)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| superindice $d$ | valor deseado | |
| $\delta^c_{j,t}$ | consigna del actuador $j$ en el paso $t$ | $j\in\{a,e,t\}$ |
| $\zeta_1,\dots,\zeta_4$ | *"approximate dynamic range"* de cada termino | 3.3, 2.25, 25, 60 (sin unidades en el paper) |
| $\gamma_1,\dots,\gamma_4$ | peso y saturacion | 0.3, 0.3, 0.3, 0.1 |
| $R_t$ | recompensa inmediata | [-1, 0], porque las $\gamma$ suman 1 |

Fuente: bohn2019, §IV.C, pp. 528-529, ec. (30), p. 529: *"all negative rewards in the normalized range of -1 to 0"* (la frase empieza en la p. 528; el fragmento citado esta en la p. 529); constantes, p. 529; *"a cost is attached to changing the actuator setpoints to address oscillatory control behaviour"* (p. 529); la nota 5 (p. 529) justifica la norma L1.
Codigo: no se implementa tal cual (ecs. 5.2-5.6).
Nota: en el PDF de ICUAS (p. 529) faltan los signos menos de los subindices de tercer nivel: se lee $\delta^c_{j_{t\ \ i}}-\delta^c_{j_{t\ 1\ i}}$, con huecos, tambien en la capa de texto (esa pagina no incrusta la fuente CMSY5; el preprint si). El preprint (arXiv:1911.05478v1, unica version, p. 7 del PDF, ec. 30) si los imprime: $\sum_{i=0}^{4}|\delta^c_{j_{t-i}}-\delta^c_{j_{t-1-i}}|$, cinco diferencias entre seis consignas consecutivas. De ahi sale la lectura $t-i$, $t-1-i$ (revisado en las dos versiones el 24 sep 2026).

### (5.2) Termino de error por estado (codigo)

$$R_{x,k}=\min\!\left(\frac{|e_{x,k}|}{\zeta_x},\gamma_x\right),\qquad x\in\{\phi,\theta,V_a\}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $e_{x,k}$ | error de la ec. 4.2 tras el paso $k$, con el objetivo vigente antes de actualizarlo | rad, rad, m/s |
| $\zeta_\phi,\zeta_\theta,\zeta_{V_a}$ | `scaling` | 3.2 rad, 3.2 rad, 25 m/s |
| $\gamma_x$ | `max` | 0.3 |
| saturacion $\gamma\zeta$ | error a partir del cual el termino no cambia | 0.96 rad = 55.0° (alabeo y cabeceo); 7.5 m/s |

Fuente: bohn2019, §IV.C, p. 529, ec. (30), para la forma. Los valores 3.2 salen de [C-env] (`fixed_wing_config.json` del paquete y de los dos modelos de los autores, identicos).
Codigo: `fixed_wing.py`:703-707 (error), 738-739 (`np.clip(np.abs(val)/scaling, 0, max)`), 748-751 (signo), llamado en 393-395 antes de actualizar el objetivo (401-404); `CFG`:176-205.
Nota: $\zeta_1$ = 3.2 en vez de 3.3 y $\zeta_2$ = 3.2 en vez de 2.25, declarado en `REFERENCIAS_PROTOCOLO.md` §3 y `VERIFICACION.md` §8.

### (5.3) Termino de variacion de la accion (codigo)

$$R_{\Delta a,k}=\frac{1}{\zeta_4}\sum_{j\in\{e,a,t\}}\ \sum_{m=\max(2,\,k-3)}^{k}\left|a_{j,m}-a_{j,m-1}\right|,\qquad R_{\Delta a,1}=0$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $a_{j,m}$ | accion cruda de la politica (`history["action"]`, sin recortar) | adimensional |
| ventana | `window_size` | 5 acciones, 4 diferencias |
| $\zeta_4$ | `scaling` | 60 |
| tope | ninguno (sin `max`) | |

Fuente: bohn2019, §IV.C, p. 529, ec. (30), para la forma.
Codigo: `fixed_wing.py`:687-693 y 738-739; 345 (el historial guarda la accion antes del recorte de 349-354); `CFG`:206-215.
Nota: declarados: $\gamma_4$ = 0.1 no se aplica y hay 4 diferencias en vez de 5 (`REFERENCIAS_PROTOCOLO.md` §3; `VERIFICACION.md` §8 y §31); accion sin recortar, `VERIFICACION.md` §26. El paper habla de consignas $\delta^c$; el codigo usa $a$.

### (5.4) Termino de limites de la accion (`action_bound`, codigo)

$$R_{b,k}=\sum_{j\in\{e,a,t\}}\max\!\left(0,\ |a_{j,k}|-\beta\right)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\beta$ | `bounds_multiplier` x `scale_high` | 1.5 |
| escalado | `scaling` | 1, sin tope |

Fuente: sin fuente en bohn2019; solo la config de [C-env].
Codigo: `fixed_wing.py`:187-191 (cotas ±1.5) y 694-700; `CFG`:112 y 216-224.
Nota: declarado en `REFERENCIAS_PROTOCOLO.md` §3.

### (5.5) Recompensa por paso (codigo)

$$r_k=-\left(R_{\phi,k}+R_{\theta,k}+R_{V_a,k}+R_{\Delta a,k}+R_{b,k}\right)\in(-\infty,0]$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| peso del termino `linear` | `terms[0].weight` | 1 |
| `form` | `absolute`, sin potencial | `shaping: true` no tiene efecto |
| termino de exito | no hay | 0 |

Fuente: bohn2019, §IV.C, p. 529, ec. (30), con las desviaciones de las ecs. 5.2-5.4.
Codigo: `fixed_wing.py`:393-395, 680-681, 753-772; `CFG`:165-175. Comprobado numericamente contra `get_reward` del entorno real: diferencia maxima 8.9e-16 en 4772 pasos (niveles 0.25, 0.5 y 1.0).
Nota: el rango [-1, 0] del paper no se cumple y la recompensa no esta acotada por abajo (D3, seccion 11). El espacio de acciones es $\pm$3.4e38 (`CFG`:116-127; `fixed_wing.py`:151-152 y 168-169), SB3 recorta a el (`SB3/common/on_policy_algorithm.py`:216), lo que en la practica no recorta nada, y la recompensa usa la accion sin recortar (`fixed_wing.py`:345 y 393; al simulador va recortada a [-1, 1], 349-354). Con acciones alternas $\pm A$ en los tres actuadores, desde el paso 5, $r_k=-(e+0.4A+3\max(0,A-1.5))$ con $e\in[0,0.9]$ la suma de los tres terminos de error: cota -1.3 si $|a|\le1$ (el termino de variacion, sin $\gamma_4$, llega a 0.4) y sin cota por abajo si $A$ crece. Comprobado en `tests/verificar.py`, bloque 4: -0.701 con $A$ = 1 y -29.801 con $A$ = 10 (nivel 0.25, reinicio con semilla 7, paso 8). Con acciones aleatorias $\mathcal N(0,1)$, las de la politica inicial de SB3, el minimo por paso depende del numero de pasos muestreados (el maximo de una normal): no es una propiedad del entorno y no se da como cifra.

### (5.6) Recompensa por fallo del simulador (`step_fail`)

$$r_k=k-T_{\max}\quad\text{si el simulador lanza una restriccion en el paso }k\ \text{(sustituye a la ec. 5.5)}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $k$ | pasos del episodio, contando el que falla | 1 a 2000 |
| $T_{\max}$ | `steps_max` | 2000 |
| rango | | [-1999, 0]; -1999 es la cota (fallo en $k$ = 1), no un valor medido |

Fuente: sin fuente en bohn2019; config de [C-env] (`"step_fail": "timesteps"`), posterior al paper (`VERIFICACION.md` §8).
Codigo: `fixed_wing.py`:409-416; `CFG`:168. Comprobado: en 4 fallos por Va, la recompensa fue exactamente $k-2000$.
Nota: tras `VecNormalize` queda recortada a ±10 (ec. 7.3; `VERIFICACION.md` §8).

## 6. Curriculo, exito y terminacion en entrenamiento

### (6.1) Escalado de los rangos con el nivel $L$

$$x_{\min}(L)=m-L\,(m-x_{\min}),\qquad x_{\max}(L)=m+L\,(x_{\max}-m),\qquad m=\tfrac{x_{\min}+x_{\max}}{2},\qquad \Delta(L)=L\,\Delta,\qquad x_0\sim\mathcal{U}\big(x_{\min}(L),x_{\max}(L)\big)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $x_{\min},x_{\max}$ | rangos a nivel 1.0: iniciales (alabeo ±110°, cabeceo ±45°, u 10-23 m/s, v y w ±5 m/s, p, q, r ±60°/s) y del objetivo (alabeo ±60°, cabeceo ±25°, Va 15-28 m/s) | |
| $\Delta$ | `delta` del objetivo | 180°, 45°, 6 m/s |
| no escalan | restricciones, `bound` y la guinada inicial (±30°, de PyFly) | |
| ejemplo, $L$ = 0.25 | alabeo inicial ±27.5°, alabeo objetivo ±15°, Va objetivo 19.875-23.125 m/s con $\Delta$ = 1.5 m/s | comprobado en ejecucion |

Fuente: bohn2019, §IV.C, p. 528: *"beginning close to target setpoints and in stable conditions, until finally spanning the entirety of Table I"* (Tabla I, p. 528). La ley lineal solo esta en [C-env].
Codigo: `fixed_wing.py`:224-285 (240-245, simulador; 256-265, objetivo); `PYFLY/pyfly.py`:77; `CFG`:137-162 y 229-283.
Nota: rangos del codigo en vez de los de la Tabla I, declarado en `REFERENCIAS_PROTOCOLO.md` §3 y `VERIFICACION.md` §24.

### (6.2) Sorteo del objetivo acotado por $\Delta$

$$\ell=\max\!\big(x^d_{\min}(L),\,x_0-\Delta(L)\big),\qquad h=\max\!\big(\min(x^d_{\max}(L),\,x_0+\Delta(L)),\,\ell\big),\qquad x^d\sim\mathcal{U}(\ell,h)$$

Fuente: sin fuente en bohn2019; [C-env].
Codigo: `fixed_wing.py`:480-494 y 514.
Nota: `REFERENCIAS_PROTOCOLO.md` §3; `VERIFICACION.md` §24.

### (6.3) Regla de avance del nivel

Al final de cada rollout $u$, si $L_u<1$ y termino al menos un episodio desde el rollout anterior:

$$\bar S_u=\frac{1}{|\mathcal{B}_u|}\sum_{e\in\mathcal{B}_u}S_e,\qquad |\mathcal{B}_u|\le100$$

$$c_u\le0\ \wedge\ \bar S_u>L_u\ \Rightarrow\ L_{u+1}=\begin{cases}\min(2\bar S_u,\,1) & \text{regla del paper}\\ \min(L_u+0.25,\,1) & \text{regla progresiva}\end{cases},\quad c_{u+1}=15;\qquad c_u>0\ \Rightarrow\ c_{u+1}=c_u-1$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $L_0$ | nivel inicial | 0.25 |
| $c_0$ | enfriamiento inicial | 25 actualizaciones con episodios nuevos |
| $c$ tras cada ajuste | | 15 |
| $\mathcal{B}_u$ | ultimos episodios terminados | hasta 100 |
| $S_e$ | exito del episodio $e$ (ec. 6.4) | 0 o 1 |

Fuente: bohn2019, §IV.C, p. 528: *"Episode conditions are progressively made more difficult as the controller improves"*, solo cualitativo. Los numeros salen de [C-train] (`train_rl_controller.py`:45, 80-87 y 162-163); la ventana de 100, de [SB-src] `base_class.py`:230. La regla progresiva es propia.
Codigo: `mroc/entrenar_ppo.py`:169-172, 187-188, 280-282, 308-338 (330-333, las dos reglas; 336, enfriamiento; 338); gancho en `SB3/common/on_policy_algorithm.py`:266.
Nota: regla progresiva, desviacion declarada (`REFERENCIAS_PROTOCOLO.md` §3; `VERIFICACION.md` §10-11). Que el enfriamiento solo baje con episodios nuevos, `VERIFICACION.md` §31.

### (6.4) Exito del episodio en entrenamiento

$$g_{x,k}=\mathbb{1}\!\left[|e_{x,k}|\le b_x\right],\qquad g_k=\prod_{x\in\{\phi,\theta,V_a\}}g_{x,k},\qquad S=\mathbb{1}\!\left[\exists\,k\ge N-1:\ \frac1N\sum_{m=k-N+1}^{k}g_m\ge\rho\right]$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $b_\phi,b_\theta,b_{V_a}$ | bandas | 5°, 5°, 2 m/s |
| $N$ | `success_streak_req` | 100 pasos |
| $\rho$ | `success_streak_fraction` | 0.95 en entrenamiento; 1 en evaluacion (ec. 9.2) |

Fuente: el criterio de bohn2019, §IV.D, p. 529 (*"remain within the bounds for at least 100 consecutive time steps"*), es el de evaluacion, con $\rho$ = 1. $\rho$ = 0.95 sale de la config de [C-env] y de los dos modelos de los autores; sin fuente en el paper.
Codigo: `fixed_wing.py`:322-325, 373-375, 510-512, 916-931, 1116-1128 (1123-1124); `CFG`:133-135; `mroc/entrenar_ppo.py`:310-314.
Nota: el 0.95 no estaba documentado (discrepancia D4, seccion 11). Solo afecta al curriculo, no a la evaluacion.

### (6.5) Terminacion y truncamiento

$$\text{truncado}_k=\mathbb{1}[k\ge T_{\max}],\qquad \text{terminado}_k=\mathbb{1}\!\left[\max(|p_k|,|q_k|,|r_k|)>720^\circ/\text{s}\ \vee\ V_{a,k}>70\ \text{m/s}\right]$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $T_{\max}$ | `steps_max` | 2000 pasos = 20 s |
| restricciones | `constraint_*` de PyFly | ±720°/s; 70 m/s |
| exito | no termina el episodio en entrenamiento (`on_success: "none"`) | |

Fuente: bohn2019, §IV.C, p. 528: *"Each episode is terminated after a maximum of 2000 time steps, corresponding to 20 seconds"*. Las restricciones no tienen fuente en el paper: se anadieron en `b5b593f`, despues del paper (`VERIFICACION.md` §8).
Codigo: `fixed_wing.py`:366-368, 383-391, 409-416; `PYFLY/pyfly.py`:102-106 y 1069-1111; `CFG`:2, 135 y 256-283; `mroc/env.py`:231-232.

### (6.6) Valor de arranque al truncar (SB3)

$$\hat r_T\leftarrow\hat r_T+\gamma\,V_\psi(\hat{\mathbf{o}}_T)\quad\text{si el episodio se trunca en }T$$

Fuente: andrychowicz2021, §3.6, pp. 7-8 (fin por limite de pasos; *"Proper handling of episodes abandoned due to the timestep limit seems not to affect the performance"*, p. 7; la formula no esta en el texto principal, y el apendice B.4 del preprint describe otro tratamiento, ventaja nula en el ultimo estado); bohn2019, §IV.C, p. 528: *"the task at hand is not truly episodic in the sense of having natural terminal states"*.
Codigo: `SB3/common/on_policy_algorithm.py`:234-245; `SB3/common/vec_env/vec_normalize.py`:199-204; `mroc/env.py`:222-234.
Nota: [C-train] usaba la API de cuatro valores, sin marca de truncamiento, asi que su PPO2 veia el limite de 2000 pasos como fin de episodio. Declarado en `REFERENCIAS_PROTOCOLO.md` §3 (discrepancia D5, seccion 11).

### (6.7) Semilla de cada actor

$$\text{semilla}_{s,r}=1000\,s+100\,r,\qquad \text{semilla de la variable } i \text{ de PyFly}=\text{semilla}_{s,r}+i$$

Con $s$ de 0 a 9 y $r$ de 0 a 5, la mayor es 9528, por debajo de las de evaluacion (10000 + indice del caso, ec. 9.1).

Fuente: propia (`REFERENCIAS_PROTOCOLO.md` §1, fila Semillas; `VERIFICACION.md` §31). [C-train] usaba semilla + rango (`train_rl_controller.py`:154).
Codigo: `mroc/entrenar_ppo.py`:206-233, 254 y 259; `PYFLY/pyfly.py`:984-993; `SB3/common/vec_env/base_vec_env.py`:308.

## 7. PPO y normalizacion

Notacion: $t$ es el paso de 0.01 s; $T$ = `n_steps`, pasos por actor y
actualizacion; $N$ = 6 actores; $B$, un minilote; $r_t$, la recompensa que
devuelve `step` en $t$ (notacion de GAE; Sutton y Barto escriben $R_{t+1}$).

### (7.1) Media y varianza moviles (`RunningMeanStd`)

$$\delta=\bar x_B-\mu,\qquad n'=n+n_B,\qquad \mu'=\mu+\delta\frac{n_B}{n'},\qquad \sigma'^2=\frac{\sigma^2 n+\sigma_B^2 n_B+\delta^2\frac{n\,n_B}{n'}}{n'}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\bar x_B,\sigma_B^2,n_B$ | media, varianza y tamano del lote nuevo | $n_B$ = 6 (un dato por actor) |
| $\mu,\sigma^2,n$ iniciales | | 0, 1, $10^{-4}$ |

Fuente: sin fuente primaria en la bibliografia: el codigo de SB3 remite a Wikipedia (*"Algorithms for calculating variance"*, algoritmo paralelo). Se cita raffin2021 como el software.
Codigo: `SB3/common/running_mean_std.py`:5-15, 35-39, 41-55.

### (7.2) Normalizacion de la observacion

$$\hat{\mathbf{o}}=\operatorname{clip}\!\left(\frac{\mathbf{o}-\boldsymbol{\mu}_o}{\sqrt{\boldsymbol{\sigma}_o^2+\epsilon}},-c_o,c_o\right)\quad\text{(por componente, 60)}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $c_o$ | `clip_obs` | 10 |
| $\epsilon$ | `epsilon` | $10^{-8}$ |
| actualizacion | en cada `step` y `reset` mientras `training=True`; congelada al evaluar | |

Fuente: bohn2019, §IV.C, p. 529: *"accomplished with the VecNormalize class of [52], which estimates a running mean and variance of each observation component and normalizes based on these estimates"*. engstrom2020, §3, p. 3, puntos 6 y 7 (*"normalized to mean-zero, variance-one vectors"*, recorte *"usually [-10, 10]"*); andrychowicz2021, §3.3, p. 6 (*"Always use observation normalization"*).
Codigo: `mroc/entrenar_ppo.py`:563-564 (`VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0, gamma=GAMMA)`); `SB3/common/vec_env/vec_normalize.py`:41, 44, 71, 186-193, 214-221, 301-307; al evaluar, `training=False` y `norm_reward=False` (`mroc/evaluar.py`:206-208).
Nota: `REFERENCIAS_PROTOCOLO.md` §1, fila de `VecNormalize`.

### (7.3) Normalizacion de la recompensa con el retorno descontado

$$\tilde G_t=\gamma\tilde G_{t-1}+r_t,\qquad \hat r_t=\operatorname{clip}\!\left(\frac{r_t}{\sqrt{\sigma_{\tilde G}^2+\epsilon}},-c_r,c_r\right),\qquad \tilde G\leftarrow0\ \text{al terminar o truncar}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\sigma_{\tilde G}^2$ | varianza movil de $\tilde G$ (ec. 7.1), actualizada antes de normalizar | sin restar la media |
| $\gamma$ | descuento | 0.99 |
| $c_r$ | `clip_reward`, sobre la recompensa normalizada de cada paso | 10 |

Fuente: engstrom2020, §3, p. 3, punto 2: *"divided through by the standard deviation of a rolling discounted sum of the rewards (without subtracting and re-adding the mean)"*; punto 5, el recorte; apendice A.2, algoritmo 1, p. 12. bohn2019 no lo menciona.
Codigo: `SB3/common/vec_env/vec_normalize.py`:88, 92, 195-197, 206, 209-212, 250-259 (256).
Nota: que el paper solo normaliza observaciones y el codigo tambien la recompensa, `REFERENCIAS_PROTOCOLO.md` §1. El docstring de SB3 (linea 25) dice que `clip_reward` acota el *"discounted reward"*; la linea 256 recorta la recompensa normalizada de cada paso.

### (7.4) Retorno descontado

$$G_t=\sum_{k=0}^{\infty}\gamma^{k}r_{t+k}=r_t+\gamma G_{t+1},\qquad G_{T_{ep}}=0$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\gamma$ | factor de descuento | 0.99 |
| $T_{ep}$ | ultimo paso del episodio | hasta 2000 |

Fuente: sutton2018, §3.3, p. 55, ecs. (3.8)-(3.9) (*"provided we define G_T = 0"*); bohn2019, §IV, p. 527: *"maximizes the sum of future discounted rewards"*.
Codigo: ninguna linea lo calcula tal cual; $\gamma$ entra en la GAE (`SB3/common/buffers.py`:433-434) y en la ec. 7.3. Valor: `mroc/entrenar_ppo.py`:82 (paper; 116 en sb3).
Nota: las ecs. (23)-(26) de bohn2019 (p. 527) no llevan $\gamma$ aunque el texto hable de descuento.

### (7.5) Funciones de valor y ventaja

$$V^{\pi,\gamma}(s_t)=\mathbb E\Big[\textstyle\sum_{l\ge0}\gamma^{l}r_{t+l}\,\Big|\,s_t\Big],\qquad Q^{\pi,\gamma}(s_t,a_t)=\mathbb E\Big[\textstyle\sum_{l\ge0}\gamma^{l}r_{t+l}\,\Big|\,s_t,a_t\Big],\qquad A^{\pi,\gamma}=Q^{\pi,\gamma}-V^{\pi,\gamma}$$

Fuente: schulman2016gae, §2, p. 3, ecs. (4)-(5); sutton2018, §3.5, p. 58, ecs. (3.12)-(3.13); bohn2019, §IV.A, p. 527, ecs. (25)-(27).
Codigo: $V$ es el critico (`SB3/common/policies.py`:609, 739, 754); $Q$ no se calcula; $A$ se estima con la GAE (ec. 7.6).

### (7.6) Residuo TD y estimador GAE

$$\delta_t^{V}=r_t+\gamma V(s_{t+1})-V(s_t),\qquad \hat A_t^{GAE(\gamma,\lambda)}=\sum_{l=0}^{\infty}(\gamma\lambda)^{l}\delta^{V}_{t+l}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\lambda$ | parametro de la GAE | 0.95 |
| $T$ | pasos por actor y actualizacion | 128 (paper); 2048 (sb3) |

Fuente: schulman2016gae, §3, p. 4 ($\delta^V_t$, definida en el texto que precede a la ec. 10) y p. 5, ec. (16); schulman2017, §5, p. 5, ecs. (11)-(12); sutton2018, §6.1, p. 121, ec. (6.5).
Codigo: `SB3/common/buffers.py`:426-435, en forma recursiva (ec. 7.7).
Nota: schulman2017 (arXiv v1 y v2, p. 5) imprime en el ultimo termino de las ecs. (10) y (11) el exponente $T-t+1$ ($\gamma^{T-t+1}r_{T-1}$ y $(\gamma\lambda)^{T-t+1}\delta_{T-1}$). Es una errata: la suma truncada $\hat A_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}$ acaba en $(\gamma\lambda)^{T-t-1}\delta_{T-1}$ y, con $\lambda$ = 1, da $-V(s_t)+\sum_{l=0}^{T-t-1}\gamma^l r_{t+l}+\gamma^{T-t}V(s_T)$, la ec. (14) de schulman2016gae (p. 4) con $k=T-t$. La propia ec. (10) lo delata: tras $\gamma^{T-t+1}r_{T-1}$ viene $\gamma^{T-t}V(s_T)$, con un exponente menor. Aqui va la forma de schulman2016gae (revisado en las dos versiones el 24 sep 2026).

### (7.7) GAE tal como la implementa SB3

$$\delta_t=\tilde r_t+\gamma(1-d_t)V_{\phi_{old}}(s_{t+1})-V_{\phi_{old}}(s_t),\qquad \hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1},\qquad \hat A_T=0,\ t=T-1,\dots,0$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $d_t$ | 1 si el paso $t$ cerro el episodio (terminado o truncado) | {0, 1} |
| $\tilde r_t$ | recompensa normalizada (ec. 7.3) mas el arranque por truncamiento (ec. 6.6) | |
| $V_{\phi_{old}}$ | critico con que se recogieron los datos | |
| $s_T$ | observacion tras el ultimo paso del segmento | |

Fuente: schulman2017, §5, p. 5, ecs. (10)-(12) (segmento de longitud $T$ con $V(s_T)$). La mascara $(1-d_t)$ no esta escrita en ninguna de las dos fuentes.
Codigo: `SB3/common/on_policy_algorithm.py`:247-262 (`episode_start` = `done` del paso anterior, 256; valor final, 258-262); `SB3/common/buffers.py`:426-435 y 474.

### (7.8) Objetivo del critico (retorno $\lambda$)

$$R_t=\hat A_t+V_{\phi_{old}}(s_t)$$

Fuente: schulman2016gae, §5, p. 7, nota 2 ($\hat V^\lambda_t=V_{\phi_{old}}(s_n)+\sum(\gamma\lambda)^l\delta_{t+l}$); sutton2018, §12.3, p. 297, ec. (12.10). schulman2017 (p. 5) solo dice $V_t^{targ}$.
Codigo: `SB3/common/buffers.py`:438 (SB PPO2 hace lo mismo).

### (7.9) Razon de probabilidades

$$r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}=\exp\big(\log\pi_\theta(a_t|s_t)-\log\pi_{\theta_{old}}(a_t|s_t)\big)$$

Fuente: schulman2017, §3, p. 3, y algoritmo 1, p. 5; bohn2019, §IV.A, p. 528, ec. (29).
Codigo: `SB3/ppo/ppo.py`:213 y 222; log-probabilidad antigua en `SB3/common/on_policy_algorithm.py`:202 y 253.
Nota: el buffer guarda la accion sin recortar (`on_policy_algorithm.py`:249): $r_t$ se refiere a la gaussiana no acotada.

### (7.10) Objetivo recortado

$$L^{CLIP}(\theta)=\hat{\mathbb E}_t\big[\min\big(r_t\hat A_t,\ \operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\big)\big],\qquad \mathcal L_\pi=-\frac1{|B|}\sum_{t\in B}\min\big(r_t\bar A_t,\ \operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\bar A_t\big)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\epsilon$ | recorte de la razon | 0.2 |
| $\bar A_t$ | ventaja normalizada (ec. 7.11) | |
| $\lvert B\rvert$ | tamano del minilote | 192 (paper); 64 (sb3) |

Fuente: schulman2017, §3, p. 3, ec. (7): *"say, ε = 0.2"*; Tabla 1, p. 6; bohn2019, §IV.A, p. 528, ec. (28).
Codigo: `SB3/ppo/ppo.py`:90, 177, 193, 225-227.
Nota: SB3 minimiza $\mathcal L_\pi$ (signo cambiado) y usa $\bar A$ en vez de $\hat A$.

### (7.11) Normalizacion de ventajas por minilote

$$\bar A_t=\frac{\hat A_t-\mu_B}{\sigma_B+10^{-8}},\qquad \mu_B=\frac{1}{|B|}\sum_{t\in B}\hat A_t,\qquad \sigma_B=\sqrt{\frac{1}{|B|-1}\sum_{t\in B}(\hat A_t-\mu_B)^2}$$

Fuente: no esta en schulman2017; andrychowicz2021, §3.3, p. 6 (*"per-minibatch advantage normalization (C67) seems not to affect the performance too much"*).
Codigo: `SB3/ppo/ppo.py`:92 y 216-219; minilotes por permutacion sin reemplazo en cada epoca, `SB3/common/buffers.py`:483 y 504-506.
Nota: SB PPO2 usa la desviacion con $1/|B|$; efecto despreciable.

### (7.12) Perdida del critico

$$\text{perfil sb3 (matriz archivada): }\ \mathcal L_V=\frac1{|B|}\sum_{t\in B}\big(R_t-V_\phi(s_t)\big)^2$$

$$\text{perfil paper (adoptado; la de SB PPO2, [C-train]): }\ V^{clip}_\phi=V_{\phi_{old}}+\operatorname{clip}(V_\phi-V_{\phi_{old}},-\epsilon_v,\epsilon_v),\qquad \mathcal L_V=\frac12\cdot\frac1{|B|}\sum_{t\in B}\max\big((V_\phi-R_t)^2,\,(V^{clip}_\phi-R_t)^2\big)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\epsilon_v$ | `clip_range_vf` | 0.2 (paper); sin recorte (sb3) |

Fuente: schulman2017, §5, p. 5, ec. (9): *"L^VF_t is a squared-error loss (V_θ(s_t) − V^targ_t)^2"*. El recorte no esta en el paper de PPO: andrychowicz2021, §3.4, p. 6 (*"present in the original PPO implementation but not mentioned in the PPO paper"*; p. 7, empeora el rendimiento).
Codigo: perfil sb3, `SB3/ppo/ppo.py`:91, 178-182, 234-244. Perfil paper, `mroc/critico_ppo2.py` (clase `PPOCriticoPPO2`, copia de `PPO.train` de SB3 2.9.0, `ppo.py`:184-300, con la linea 244 sustituida) y `mroc/entrenar_ppo.py`:85-90, 119-134, 575 y 584. SB PPO2: fork de Bøhn, `stable_baselines/ppo2/ppo2.py`:174-182 (commit `ece376f`, https://github.com/eivindeb/stable-baselines); la misma en hill-a/stable-baselines, 170-178 del commit `45beb24`. La linea de la perdida esta desde que PPO2 entro en ese repositorio, heredada de OpenAI Baselines (`2dd7d30`, 16 nov 2017), y `cliprange_vf`, desde `fefff48` (5 jun 2019): las dos son anteriores al paper.
Nota: el perfil sb3 no recorta el critico, como los defaults de SB3; el adoptado desde el 25 sep 2026, el paper, si (`REFERENCIAS_PROTOCOLO.md` §1, prueba 1.d). Hasta el 24 sep 2026 el perfil paper usaba `F.mse_loss` de SB3 sobre $V^{clip}$, sin el $\max$ ni el factor 1/2 (D10, seccion 11; `VERIFICACION.md` §32.3). Cuando ningun valor se recorta los dos terminos coinciden y, por el factor 1/2, el critico pesa en la perdida total (ec. 7.14) la mitad que con la formula de SB3.

### (7.13) Entropia de la politica

$$S(\theta)=\frac1{|B|}\sum_{t\in B}\mathcal H[\pi_\theta(\cdot|s_t)],\qquad \mathcal H=\sum_{j=1}^{3}\Big(\tfrac12+\tfrac12\ln 2\pi+\ln\sigma_j\Big)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\sigma_j$ | desviacion tipica de la componente $j$ | inicial 1 |
| $\mathcal H$ | entropia diferencial | nats; inicial 4.257 |

Fuente: schulman2017, §5, p. 5, ec. (9); §6.1, p. 6: *"we don't use an entropy bonus"* (MuJoCo). La formula analitica es la entropia de una gaussiana (resultado estandar).
Codigo: `SB3/common/distributions.py`:180-181; `SB3/ppo/ppo.py`:248-252.
Nota: con el perfil paper $c_2$ = 0.01; con el sb3 ($c_2$ = 0) no aporta gradiente, aunque se registra.

### (7.14) Perdida total

$$\mathcal L(\theta,\phi)=\mathcal L_\pi+c_1\mathcal L_V-c_2S$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $c_1$ | `vf_coef` | 0.5 |
| $c_2$ | `ent_coef` | 0.01 (paper); 0.0 (sb3) |

Fuente: schulman2017, §5, p. 5, ec. (9) (con el signo de maximizacion).
Codigo: `SB3/ppo/ppo.py`:256; `loss.backward()` en 275.
Nota: schulman2017, p. 6: sin parametros compartidos, *"coefficient c1 is irrelevant"*. Con un solo Adam y recorte global del gradiente, $c_1$ sigue influyendo a traves de la norma global (observacion propia).

### (7.15) Recorte global de la norma del gradiente

$$g\leftarrow g\cdot\min\Big(1,\frac{G_{\max}}{\lVert g\rVert_2+10^{-6}}\Big),\qquad \lVert g\rVert_2=\sqrt{\textstyle\sum_{p\in\{\theta,\log\sigma,\phi\}}\lVert\nabla_p\mathcal L\rVert_2^2}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $G_{\max}$ | `max_grad_norm` | 0.5 |

Fuente: engstrom2020, §3, p. 3, punto 9 (*"global ℓ2 norm ... does not exceed 0.5"*); andrychowicz2021, §3.3, p. 6. No esta en schulman2017.
Codigo: `SB3/ppo/ppo.py`:95 y 277; `TORCH/nn/utils/clip_grad.py`:164-168.

### (7.16) Politica gaussiana diagonal y log-verosimilitud

$$\pi_\theta(a|s)=\mathcal N\big(a;\mu_\theta(s),\operatorname{diag}(\sigma^2)\big),\qquad \sigma=e^{\boldsymbol\ell},\ \boldsymbol\ell\in\mathbb R^3,\qquad a=\mu_\theta(s)+\sigma\odot\xi,\ \xi\sim\mathcal N(0,I_3)$$

$$\log\pi_\theta(a|s)=\sum_{j=1}^{3}\Big[-\frac{(a_j-\mu_{\theta,j}(s))^2}{2\sigma_j^2}-\ln\sigma_j-\tfrac12\ln 2\pi\Big]$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\boldsymbol\ell$ | `log_std`, parametro entrenable independiente del estado | inicial 0 |
| $\mu_\theta(s)$ | salida lineal del actor | no acotada |

Fuente: schulman2017, §6.1, p. 6: *"outputting the mean of a Gaussian distribution, with variable standard deviations"*; bohn2019, §IV.A, p. 527: *"means and variances of a multivariate Gaussian"*. La densidad es la gaussiana estandar.
Codigo: `SB3/common/distributions.py`:150-152, 165-178, 183-185; `SB3/common/policies.py`:457, 596-599, 691-694.
Nota: bohn2019 habla de *"variances"* que salen de la red; en SB (el codigo del paper) y en SB3, $\log\sigma$ es un parametro que no depende del estado.

### (7.17) Red actor-critico MLP [64, 64] tanh

$$\mu_\theta(s)=W_3\tanh\big(W_2\tanh(W_1s+b_1)+b_2\big)+b_3,\qquad V_\phi(s)=w^{\top}\tanh\big(W_2'\tanh(W_1's+b_1')+b_2'\big)+b'$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $s$ | observacion normalizada | $\mathbb R^{60}$ |
| $W_1, W_2, W_3$ | pesos del actor | 64x60, 64x64, 3x64 |
| $W_1', W_2', w$ | pesos del critico, separado del actor | 64x60, 64x64, 64 |
| parametros | total | 8262 (actor con `log_std`) + 8129 (critico) = 16391, comprobado instanciando PPO |
| inicializacion | ortogonal | ganancia $\sqrt2$ en capas ocultas, 0.01 en la media de la accion, 1 en el valor; sesgos 0 |

Fuente: bohn2019, §IV.C, p. 528: *"default two hidden layer, 64 nodes MLP"*; §IV.A, p. 527: *"critic network, a separate NN"*; schulman2017, §6.1, p. 6 (2 x 64, tanh, sin compartir); [SB-src] `policies.py`:553-555.
Codigo: `mroc/entrenar_ppo.py`:149-150 y 584-588; `SB3/common/policies.py`:454, 500, 609, 612-631; `SB3/common/torch_layers.py`:224-248.
Nota: sin la capa CNN del paper, desviacion declarada (`REFERENCIAS_PROTOCOLO.md` §2).

### (7.18) Accion en evaluacion

$$a^{eval}_t=\mu_\theta(s_t)$$

Fuente: bohn2019, §IV.A, p. 527: *"the mean is taken as the action when training is completed"*.
Codigo: `mroc/evaluar.py`:224; `SB3/common/distributions.py`:82-91 y 187-188. Despues se recorta y escala con la ec. 4.1.

### (7.19) Metricas de diagnostico registradas

$$\widehat{KL}=\frac1{|B|}\sum\big[(r_t-1)-\ln r_t\big],\qquad f_{clip}=\frac1{|B|}\sum\mathbb 1[|r_t-1|>\epsilon],\qquad EV=1-\frac{\operatorname{Var}[R-V_{\phi_{old}}]}{\operatorname{Var}[R]}$$

Fuente: sin fuente en la bibliografia (el codigo remite a joschu.net/blog/kl-approx.html). Solo diagnostico: `target_kl` es None, no hay parada temprana.
Codigo: `SB3/ppo/ppo.py`:231, 262-265, 284; `SB3/common/utils.py`:49-65; se guardan en `metricas_ppo/progress.csv` (`mroc/entrenar_ppo.py`:601-603).

### Hiperparametros

| Hiperparametro | sb3 (matriz archivada) | Fuente | paper (adoptado) | Fuente |
|---|---|---|---|---|
| Actores $N$ | 6 | bohn2019 §IV.C p. 528 | 6 | idem |
| `n_steps` $T$ | 2048 | `SB3/ppo/ppo.py`:85; schulman2017 Tabla 3, p. 10 | 128 | SB PPO2 `ppo2.py`:53 |
| Muestras por actualizacion | 12288 | $N\cdot T$ | 768 | $N\cdot T$ |
| `batch_size` $\lvert B\rvert$ | 64 | `ppo.py`:86; Tabla 3 | 192 | `nminibatches`=4 (`ppo2.py`:54); `REFERENCIAS_PROTOCOLO.md` §1 |
| `n_epochs` $K$ | 10 | `ppo.py`:87; Tabla 3 | 4 | `ppo2.py`:54 |
| `learning_rate` (Adam, constante) | 3e-4 | `ppo.py`:84; Tabla 3 | 2.5e-4 | `ppo2.py`:53 |
| $\gamma$ | 0.99 | `ppo.py`:88; Tabla 3 | 0.99 | `ppo2.py`:53 |
| $\lambda$ | 0.95 | `ppo.py`:89; Tabla 3 | 0.95 | `ppo2.py`:54 |
| `clip_range` $\epsilon$ | 0.2 | `ppo.py`:90; schulman2017 p. 3 y Tabla 1, p. 6 | 0.2 | `ppo2.py`:54 |
| `clip_range_vf` $\epsilon_v$ | sin recorte | `ppo.py`:91 | 0.2 | `ppo2.py`:153-157 |
| `normalize_advantage` | si | `ppo.py`:92 | si | `ppo2.py`:264-265 |
| `ent_coef` $c_2$ | 0.0 | `ppo.py`:93; schulman2017 p. 6 | 0.01 | `ppo2.py`:53 |
| `vf_coef` $c_1$ | 0.5 | `ppo.py`:94 | 0.5 | `ppo2.py`:53 |
| `max_grad_norm` $G_{\max}$ | 0.5 | `ppo.py`:95; engstrom2020 p. 3 | 0.5 | `ppo2.py`:54 |
| Adam | betas (0.9, 0.999), eps 1e-5 | `SB3/common/policies.py`:470-472 | eps 1e-5 | `ppo2.py`:206 |
| Perdida del critico | MSE, sin recorte (ec. 7.12) | `ppo.py`:244 | la de SB PPO2 (ec. 7.12) | `ppo2.py`:180-182 del fork de Bøhn; `mroc/critico_ppo2.py` |
| Red | actor y critico separados, [64, 64], tanh | `mroc/entrenar_ppo.py`:149-150 | idem | idem |
| Pasos totales | 5.000.000 (407 actualizaciones, 5.001.216 pasos) | `REFERENCIAS_PROTOCOLO.md` §4 | 5.000.000 (6.511 actualizaciones, 5.000.448 pasos) | idem |
| Semillas | $s\in\{0,\dots,9\}$ (ec. 6.7) | `REFERENCIAS_PROTOCOLO.md` §1 | | |

Perfil sb3: `mroc/entrenar_ppo.py`:115-117 (defaults en `SB3/ppo/ppo.py`:84-100). Perfil paper: `entrenar_ppo.py`:74-94 y 111-134. El reentrenamiento usa el perfil paper desde el 25 sep 2026 (`scripts/lote_reentrenamiento.sh`:69; prueba 1.d, `REFERENCIAS_PROTOCOLO.md` §1); hasta entonces, sb3. Los seis valores de la Tabla 3 de schulman2017 (p. 10, *"PPO hyperparameters used for the Mujoco 1 million timestep benchmark"*) coinciden con el perfil sb3: era una fuente primaria para la desviacion, ademas de la documentacion de SB3. Esa tabla no fija el numero de actores.

## 8. PID de referencia

Tres lazos desacoplados de un solo nivel (acelerador para Va, aleron virtual
para el alabeo, elevador virtual para el cabeceo), sin lazos exteriores de
rumbo ni de altitud. La accion derivativa se toma sobre la velocidad angular
medida, no sobre el error.

### (8.1) Ley PID continua

$$\delta_t^c=-k_{p_V}(V_a-V_a^d)-k_{i_V}\int_0^t (V_a-V_a^d)\,d\tau$$

$$\delta_a^c=-k_{p_\phi}(\phi-\phi^d)-k_{i_\phi}\int_0^t(\phi-\phi^d)\,d\tau-k_{d_\phi}\,p$$

$$\delta_e^c=-k_{p_\theta}(\theta-\theta^d)-k_{i_\theta}\int_0^t(\theta-\theta^d)\,d\tau-k_{d_\theta}\,q$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\delta_t^c$ | consigna de acelerador | adimensional, [0, 1] |
| $\delta_a^c,\ \delta_e^c$ | consignas de aleron y elevador virtuales | rad |
| $p,\ q$ | velocidades angulares de alabeo y cabeceo, ejes cuerpo | rad/s |
| $k_\cdot$ | ganancias | ec. 8.3 |

Fuente: bohn2019, §IV.D, p. 529, ecs. (31)-(33): *"fixed-gain PID controllers for roll, pitch and airspeed"*; *"The throttle is used to control airspeed, while virtual aileron and elevator commands are calculated to control roll and pitch"*. La misma estructura de lazo interno en beard2012: §6.3, p. 99 (*"The derivative gain kdφ provides roll rate damping"*); §6.3.1, p. 102 (alabeo); §6.4.1, p. 108 (cabeceo); §6.4.4, pp. 111-113 (velocidad con acelerador; la ley esta en la p. 113).
Codigo: `PYFLY/pid_controller.py`:55-57.

### (8.2) Ley PID discreta implementada

$$e_{V,k}=V_{a,k}-V^d_{a,k},\qquad e_{\phi,k}=\phi_k-\phi^d_k,\qquad e_{\theta,k}=\theta_k-\theta^d_k$$

$$I_{x,k}=I_{x,k-1}+T_s\,e_{x,k},\qquad I_{x,-1}=0,\qquad x\in\{V,\phi,\theta\}$$

$$\delta^c_{t,k}=\operatorname{sat}_{[0,\,1]}\!\left(-k_{p_V}e_{V,k}-k_{i_V}I_{V,k}\right)$$

$$\delta^c_{a,k}=\operatorname{sat}_{[-30^\circ,\,30^\circ]}\!\left(-k_{p_\phi}e_{\phi,k}-k_{i_\phi}I_{\phi,k}-k_{d_\phi}p_k\right)$$

$$\delta^c_{e,k}=\operatorname{sat}_{[-30^\circ,\,35^\circ]}\!\left(-k_{p_\theta}e_{\theta,k}-k_{i_\theta}I_{\theta,k}-k_{d_\theta}q_k\right)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $T_s$ | periodo de muestreo | 0.01 s |
| $I_{x,k}$ | integral acumulada del error | unidad del error por s |
| saturaciones | limites del PID | acelerador [0, 1]; aleron ±30°; elevador [-30°, +35°] |

Fuente: bohn2019, §IV.D, p. 529, ecs. (31)-(33) y *"The integral terms in (31)-(33) are implemented numerically using forward Euler"*; $T_s$, §IV.C, p. 528; $\delta_t\in[0,1]$, §III.B, p. 526. Las saturaciones angulares del PID no tienen fuente en el paper (solo PyFly).
Codigo: `PYFLY/pid_controller.py`:42-44 (errores), 47-49 (integradores, actualizados antes de la salida), 55-57 (ley), 16-19 y 61-64 (saturaciones), 36-39 (reinicio), 66 (orden [δe, δa, δt]). Propio: `mroc/evaluar.py`:152 (`PIDController(env.simulator.dt)`), 157 (reinicio por caso), 161-162 (referencia en cada paso), 163-169. [C-eval] `evaluate_controller.py`:141-151 (bucle; referencia en 146-149).
Nota: sin anti-windup (beard2012, §6.5, p. 116, lo recomienda: *"that each loop have an anti-wind-up scheme"*), sin filtro derivativo, sin trim ni prealimentacion; error de alabeo sin envolver (no importa en [C-test]: alabeo inicial ±60°, objetivo ±15°). La integral incluye la muestra actual, $I_k=I_{k-1}+T_s e_k$; el Euler explicito estricto usaria $e_{k-1}$ (discrepancia menor D6). Referencia en cada paso: `VERIFICACION.md` §19; `REFERENCIAS_PROTOCOLO.md` §6.

### (8.3) Ganancias

$$\big(k_{p_V},k_{i_V},k_{p_\phi},k_{i_\phi},k_{d_\phi},k_{p_\theta},k_{i_\theta},k_{d_\theta}\big)=\big(0.5,\ 0.1,\ 1,\ 0,\ 0.5,\ -4,\ -0.75,\ -0.1\big)$$

| Simbolo | Significado | [P] Tabla II | Codigo | Unidades (analisis dimensional propio) |
|---|---|---|---|---|
| $k_{p_V}$ | proporcional de velocidad | 0.5 | 0.5 (l. 7) | s/m |
| $k_{i_V}$ | integral de velocidad | 0.1 | 0.1 (l. 8) | 1/m |
| $k_{p_\phi}$ | proporcional de alabeo | 1 | 1 (l. 9) | rad/rad |
| $k_{i_\phi}$ | integral de alabeo | 0 | 0 (l. 10) | 1/s |
| $k_{d_\phi}$ | derivativa de alabeo sobre $p$ | 0.5 | 0.5 (l. 11) | s |
| $k_{p_\theta}$ | proporcional de cabeceo | -4 | -4 (l. 12) | rad/rad |
| $k_{i_\theta}$ | integral de cabeceo | -0.75 | -0.75 (l. 13) | 1/s |
| $k_{d_\theta}$ | derivativa de cabeceo sobre $q$ | -0.1 | -0.1 (l. 14) | s |

Fuente: bohn2019, §IV.D, p. 529, Tabla II; sintonia *"manually tuned using a trial-and-error approach"*, *"Wind was turned off in the simulator during tuning"*.
Codigo: `PYFLY/pid_controller.py`:7-14. Las ocho coinciden con la Tabla II.
Nota: el signo negativo del cabeceo lo explica el comentario de `pid_controller.py`:51-53 (*"Positive elevator -> NEGATIVE pitch moment"*); el paper no lo dice. `REFERENCIAS_PROTOCOLO.md` §6.

## 9. Metricas de evaluacion

Protocolo de bohn2019, §IV.D: los 100 casos de [C-test], episodios de hasta
1500 pasos que terminan al lograr el exito. Los errores son los de la ec. 4.2.

### (9.1) Semilla de cada caso de evaluacion

$$\text{semilla}_m=10000+m,\qquad m=0,\dots,99$$

Fuente: propia (23 sep 2026); [C-eval] logra lo mismo guardando el ruido de Dryden en cada caso (`REFERENCIAS_PROTOCOLO.md` §5, fila Semilla de la evaluacion).
Codigo: `mroc/evaluar.py`:69-79 (`SEMILLA_EVALUACION`), 155 (PID) y 217 (PPO), 276-277 (`--semilla`).
Nota: numeros aleatorios comunes: todos los controladores ven la misma turbulencia en el mismo caso y escenario (`VERIFICACION.md` §13).

### (9.2) Banda y criterio de exito

$$g_{x,k}=\mathbb{1}\big[\,|e_{x,k}|\le b_x\,\big],\qquad g_{\mathrm{all},k}=\prod_{x\in\{\phi,\theta,V_a\}}g_{x,k}$$

$$S_x=\mathbb{1}\Big[\exists\,i\in\{N-1,\dots,K\}:\ \tfrac1N\textstyle\sum_{j=i-N+1}^{i}g_{x,j}\ge f\Big],\qquad x\in\{\phi,\theta,V_a,\mathrm{all}\}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $b_\phi,\ b_\theta$ | banda de alabeo y cabeceo | 5° (0.0873 rad) |
| $b_{V_a}$ | banda de velocidad | 2 m/s |
| $N$ | racha requerida | 100 pasos (1 s) |
| $f$ | fraccion minima de la racha | 1 en evaluacion |
| $K$ | ultimo paso del episodio | como mucho 1500 (15 s) |

Fuente: bohn2019, §IV.D, p. 529: *"The bound was chosen to be ±5° for the roll and pitch angles, and ±2m/s for the airspeed"*; *"The state must remain within the bounds for at least 100 consecutive time steps to be counted as a success"*; *"a maximum of 1500 time steps, corresponding to 15 seconds"*.
Codigo: `fixed_wing.py`:916-931 (comparacion `<=` en 927), 510-512 (banda a rad), 373-375, 1116-1128, 377-385 (fin al exito); `mroc/evaluar.py`:54-64; [C-eval] `evaluate_controller.py`:68-73.
Nota: fin al exito y $f$ = 1, `REFERENCIAS_PROTOCOLO.md` §5. La banda se evalua con el objetivo antes de avanzarlo y el historial de error con el ya avanzado; solo afecta a Va, en un paso.

### (9.3) Tiempo de establecimiento

$$T_{s,x}=\Delta t\cdot\min\{\,i:\ g_{x,i-N+1}=\dots=g_{x,i}=1\,\}=t_{\text{entrada}}+(N-1)\,\Delta t$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $t_{\text{entrada}}$ | instante en que empieza la primera racha completa | s |

Fuente: bohn2019, §IV.D, p. 529: *"Settling time, the time it takes the controller to settle within the success setpoint bounds, and never leave this bound again."*
Codigo: `fixed_wing.py`:1116-1128 (`settling_time = i`, 1125); `mroc/evaluar.py`:251 y 254; `mroc/analisis_replica.py`:27 y 111-113.
Nota: el codigo da el final de la primera racha, no la entrada (suma 0.99 s), y por variable no comprueba que no vuelva a salir. Para "all" coincide con la duracion del episodio (comprobado en los 100 exitos de `datos/replica/replica_pid_none_original_correcto.csv`). Discrepancia D7, seccion 11.

### (9.4) Tiempo de subida

$$k_\alpha=\min\{\,k:\ |e_{x,k}|\ge\alpha|e_{x,0}|\ \wedge\ |e_{x,k+1}|<\alpha|e_{x,0}|\,\},\qquad T_{r,x}=\Delta t\,(k_{0.1}-k_{0.9})$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\alpha$ | umbrales sobre el error inicial | 0.9 y 0.1 |
| $e_{x,0}$ | error en el reinicio | rad o m/s |
| $T_{r,x}$ | NaN si el error nunca baja del 10 % | s |

Fuente: bohn2019, §IV.D, p. 529: *"the time it takes the controller to reduce the initial error from 90 % to 10 %"*.
Codigo: `fixed_wing.py`:1130-1147; `CFG`:293-297; `mroc/evaluar.py`:253.
Nota: como el episodio acaba al exito y la banda puede ser mayor que el 10 % del error inicial, el error puede no bajar nunca del 10 %: sale NaN y el caso queda fuera de la media (D8).

### (9.5) Sobreoscilacion

$$OS_x=\begin{cases}\left|\dfrac{\min_k e_{x,k}}{e_{x,0}}\right| & e_{x,0}>0,\ \min_k e_{x,k}\le 0\\[2mm]\left|\dfrac{\max_k e_{x,k}}{e_{x,0}}\right| & e_{x,0}<0,\ \max_k e_{x,k}\ge 0\\[2mm]\text{NaN} & \text{si no cruza la referencia}\end{cases}\qquad OS_x[\%]=100\,OS_x$$

Fuente: bohn2019, §IV.D, p. 529: *"the peak value reached on the opposing side of the setpoint wrt. the initial error, expressed as a percentage of the initial error"*.
Codigo: `fixed_wing.py`:1149-1157; `mroc/evaluar.py`:255.
Nota: sin cruce da NaN, no 0; los NaN salen de la media (D8). Se mide solo hasta el paso del exito.

### (9.6) Variacion de control

$$CV=\frac{1}{3\,(K-1)\,\Delta t}\sum_{j\in\{e,a,t\}}\ \sum_{k=1}^{K-1}\big|u_{j,k}-u_{j,k-1}\big|$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $u_{j,k}$ | comando registrado del actuador $j$, ya saturado y reconstruido desde los elevones (ec. 1.2) | rad (e, a); adimensional (t) |
| $K$ | comandos registrados = pasos del episodio | |
| 3 | numero de actuadores, fijo en el codigo | |
| $CV$ | resultado | s⁻¹ en [P] (suma rad/s y 1/s) |

Fuente: bohn2019, §IV.D, p. 529: *"the average change in actuator commands per second, where the average is taken over time steps and actuators"*; Tabla III, p. 531, en s⁻¹.
Codigo: `fixed_wing.py`:1109-1114; registro del comando en `PYFLY/pyfly.py`:275-283 (recorte en 95-114; elevones, 468-500); `mroc/evaluar.py`:256.

### (9.7) Agregacion por controlador y escenario (formato de la Tabla III)

$$\text{Exito}_x(\%)=\frac{100}{M}\sum_{m=1}^{M}S_x^{(m)},\qquad \bar Y=\frac{1}{|\mathcal E_Y|}\sum_{m\in\mathcal E_Y}Y^{(m)},\qquad \mathcal E_Y=\{m:\ S^{(m)}_{\mathrm{all}}=1,\ Y^{(m)}\neq\text{NaN}\}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $M$ | casos de prueba | 100 |
| $Y$ | $T_r$, $T_s$, $OS$ o $CV$ | s, s, %, s⁻¹ |

Fuente: bohn2019, §IV.D, pp. 529-530: *"Rise time, settling time, overshoot and control variation are only measured when the episode is counted as a success"*.
Codigo: `mroc/evaluar.py`:241-257 (`ok = success_all`, 242 y 250; `mean()` de pandas omite NaN); [C-eval] `evaluate_controller.py`:32-41 (`np.nanmean`, 38); `mroc/analisis_replica.py`:105-115.
Nota: "episodio con exito" se interpreta como exito en "all", como [C-eval]; el paper no lo precisa. La exclusion de NaN no estaba documentada (D8).

### (9.8) Metricas propias de la linea base archivada (`pid_baseline.py`)

$$\mathrm{MSE}_\phi=\tfrac1K\textstyle\sum_k(\phi_k-\phi^d)^2,\qquad D_j=\Delta t\sum_k|\delta_{j,k}|,\qquad VT_j=\sum_{k=1}^{K-1}|\delta_{j,k}-\delta_{j,k-1}|$$

$$\text{conv}=\mathbb{1}\Big[\exists i:\ \sqrt{e_{\phi,j}^2+e_{\theta,j}^2}<5^\circ\ \ \forall j\in[i-99,i]\Big]$$

Fuente: propia, declarada (`REFERENCIAS_PROTOCOLO.md` §5, "Relacion con la linea base PID"; `VERIFICACION.md` §6.5). Umbral y ventana de bohn2019, p. 529, aplicados a la norma del error.
Codigo: `mroc/pid_baseline.py`:50, 53, 68-86, 109-132.
Nota: solo para la linea base archivada; no entra en el analisis del reentrenamiento.

## 10. Estadistica y potencia

Plan registrado en `REFERENCIAS_PROTOCOLO.md` §9. Notacion: semilla
$s=0,\dots,9$ ($n$ = 10); escenario $e$, $E$ = 7; caso $k$, $N$ = 100 casos
de [C-test]. Versiones: scipy 1.18.1, statsmodels 0.15.0, numpy 2.5.3, pandas
3.0.5.

### (10.1) Exito por controlador y escenario

$$\hat p_{c,e}=\frac{100}{N}\sum_{k=1}^{N}\mathbb{1}[S^{(k)}_{\mathrm{all},c,e}]$$

Fuente: criterio de exito, ec. 9.2 (bohn2019, §IV.D, p. 529); `REFERENCIAS_PROTOCOLO.md` §9, punto 3.
Codigo: `mroc/analisis_resultados.py`:295-306 (304). Un agente con fallo declarado entra con 0 % en todos los casos (283-284; plan, punto 11).

### (10.2) Unidad del analisis principal: media de cada semilla en los escenarios

$$\bar p_s=\frac{1}{E}\sum_{e=1}^{E}\hat p_{s,e},\qquad \bar p_{PID}=\frac{1}{E}\sum_{e=1}^{E}\hat p_{PID,e},\qquad d_s=\bar p_s-\bar p_{PID}=\frac{1}{E}\sum_{e}\left(\hat p_{s,e}-\hat p_{PID,e}\right)$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $E$ | escenarios, con el mismo peso | 7 |
| $\bar p_{PID}$ | exito medio del PID (determinista, sin semillas) | % |
| $d_s$ | diferencia de la semilla $s$ con el PID (F1) | puntos |

Fuente: colas2018, §2.1, p. 3 (*"Repeating the procedure N times, one obtains a statistical sample"*). La agregacion en los 7 escenarios es propia (`REFERENCIAS_PROTOCOLO.md` §9, punto 6; `VERIFICACION.md` §29 y §31).
Codigo: `mroc/analisis_resultados.py`:346-355, 457; F4 usa la misma media (409-413).
Nota: como el PID es fijo, F1 es una t de una muestra sobre $d_s$.

### (10.3) Variacion de control por semilla y diferencia emparejada con el PID

$$v_{s,e}=\frac{1}{|K_{s,e}|}\sum_{k\in K_{s,e}}CV_{s,e,k},\qquad \bar v_s=\frac{1}{|E_s|}\sum_{e\in E_s}v_{s,e}$$

$$\Delta v_{s,e}=\frac{1}{|K^{\cap}_{s,e}|}\sum_{k\in K^{\cap}_{s,e}}\left(CV_{s,e,k}-CV_{PID,e,k}\right),\qquad \Delta v_s=\frac{1}{|E^{\cap}_s|}\sum_{e\in E^{\cap}_s}\Delta v_{s,e}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $CV$ | variacion de control por caso (ec. 9.6) | s⁻¹ |
| $K_{s,e}$, $K^{\cap}_{s,e}$ | casos con exito de la semilla; de la semilla y del PID | |
| $E_s$, $E^{\cap}_s$ | escenarios con $K$ o $K^{\cap}$ no vacio | 0 a 7 |

Fuente: bohn2019, §IV.D (solo con exito), via `REFERENCIAS_PROTOCOLO.md` §9, puntos 3 y 6. Excluir los escenarios vacios es propio y declarado (punto 6).
Codigo: `mroc/analisis_resultados.py`:305, 313-320, 421-430, 453-457; F2 y F3 usan $v_{s,e}$ (381-382, 400-401) y F4 $\bar v_s$ (412-413).

### (10.4) Media y desviacion tipica muestral

$$\bar x=\frac{1}{n}\sum_{i=1}^{n}x_i,\qquad s=\sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar x)^2}$$

Fuente: colas2018, §2.1, p. 3, ec. (1).
Codigo: `mroc/analisis_resultados.py`:175 (`std(ddof=1)`), 520-522, 681, 693-698.

### (10.5) Prueba t de una muestra sobre las semillas (F1 a F4)

$$t=\frac{\bar d-\delta_0}{s_d/\sqrt{n}},\qquad \nu=n-1;\qquad p_{>}=1-F_{t_\nu}(t),\qquad p_{\neq}=2\left[1-F_{t_\nu}(|t|)\right]$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $d_s$ | F1: $d_s$ o $\Delta v_s$. F2: agente MROC menos otro PPO, por escenario. F3: dentro menos fuera del dominio. F4: regla progresiva menos regla del paper | puntos o s⁻¹ |
| $\delta_0$ | F1 exito: -5 (no inferioridad) y 0 (superioridad); resto: 0 | puntos |
| alternativa | F1 exito: unilateral (mayor); resto: bilateral | |
| $\nu$ | grados de libertad | 9 |

Fuente: cohen1988, §2.3.4, pp. 45-46 (*"test the hypothesis that the population mean equals some specified value"*; *"t is perforce based on only n - 1 degrees of freedom"*); §2.3.5, p. 48, ec. (2.3.5) (la pareada es la de una muestra sobre $Z=X-Y$); demsar2006, §3.1.2, p. 6. Eleccion de la t: colas2018, §6, p. 19.
Codigo: `mroc/analisis_resultados.py`:163-186; llamadas F1 359, 363 y 368; F2 385; F3 404; F4 417. scipy `ttest_1samp` (`scipy/stats/_stats_py.py`:6278-6302).
Nota: "t pareada" es la t de una muestra sobre las diferencias emparejadas por semilla. No se usa la de Welch en ninguna parte. Comprobado en `tests/verificar.py`:691-695 y 834-835.

### (10.6) Intervalo de confianza t

$$IC_\gamma=\bar d\pm t_{(1+\gamma)/2,\,n-1}\,\frac{s_d}{\sqrt n}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\gamma$ | nivel: F1 exito, $1-2\alpha$ = 0.90; resto, 0.95 | |
| $t_{0.95,9}$, $t_{0.975,9}$ | cuantiles | 1.8331; 2.2622 |

Fuente: walker2011, p. 193: *"Noninferiority is established, at the α significance level, if the lower limit of a (1–2α) × 100% confidence interval for the difference (new – current) is above -δ"*; *"using a 90% confidence interval yields a 0.05 significance level for testing equivalence"*; p. 196: *"the correct procedure to test equivalence at significance level α is to use a (1–2α) × 100% confidence interval"* (cita tambien en `REFERENCIAS_PROTOCOLO.md` §9, punto 4). La formula del intervalo t no esta en walker2011.
Codigo: `mroc/analisis_resultados.py`:87-88 y 154-160; si $s_d$ = 0, el intervalo es $[\bar d,\bar d]$.

### (10.7) No inferioridad y superioridad (F1, exito)

$$H_0^{NI}:\mu_d\le-\delta\ \text{frente a}\ H_1^{NI}:\mu_d>-\delta,\qquad t_{NI}=\frac{\bar d+\delta}{s_d/\sqrt n}$$

$$H_0^{sup}:\mu_d\le0\ \text{frente a}\ H_1^{sup}:\mu_d>0,\qquad t_{sup}=\frac{\bar d}{s_d/\sqrt n}$$

$$L_{0.90}>-\delta\iff t_{NI}>t_{0.95,9}\iff p_{NI}<0.05\quad\text{(sin corregir)}$$

Regla de decision: "supera" si Holm (ec. 10.13) rechaza $H_0^{sup}$; si no, "iguala" si Holm rechaza $H_0^{NI}$; si no, "no concluyente".

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\delta$ | margen de no inferioridad | 5 puntos |
| $L_{0.90}$ | limite inferior del IC al 90 % | puntos |

Fuente: walker2011: hipotesis, tabla 1, p. 193 (nula de no inferioridad, *"The new therapy is inferior to the current therapy"*); limite inferior del IC al $1-2\alpha$ frente a $-\delta$, p. 193; *"the test is just a slightly modified traditional one-sided test"*, p. 194; con $\delta$ = 0, *"the problem simplifies to a traditional one-sided superiority test"*, p. 192. walker2011 no da la formula de $t_{NI}$: la equivalencia de la ultima linea es deduccion propia. El margen de 5 puntos y la regla de decision son propios, justificados en `REFERENCIAS_PROTOCOLO.md` §9, punto 4 (el unico margen de 5 puntos de walker2011, p. 194, es el de otro estudio que cita como ejemplo).
Codigo: `mroc/analisis_resultados.py`:85, 355-363, 639-660 (regla en 649-654).

### (10.8) Convencion para desviacion nula

$$s_d:=0\ \text{si}\ \max_i d_i-\min_i d_i\le10^{-9}\max(1,\max_i|d_i|);\qquad \text{entonces}\ p=\begin{cases}0 & \bar d>\delta_0\ \text{(unilateral) o}\ \bar d\neq\delta_0\ \text{(bilateral)}\\1&\text{en otro caso}\end{cases}$$

Fuente: propia, declarada (`REFERENCIAS_PROTOCOLO.md` §9, punto 6; `VERIFICACION.md` §31). La tolerancia $10^{-9}$ no tiene fuente.
Codigo: `mroc/analisis_resultados.py`:176-182; `tests/verificar.py`:699-705.
Nota: la comparacion $\bar d>\delta_0$ no lleva tolerancia; con todas las semillas exactamente en -5, la media puede salir -4.999999999999993 y dar p = 0 (D22).

### (10.9) McNemar mid-p (analisis secundario, exito por casos)

$$f(x\mid n)=\binom{n}{x}\left(\tfrac12\right)^n,\qquad p_{ex}=\min\Big\{1,\;2\sum_{x=0}^{k}f(x\mid n)\Big\},\qquad k=\min(n_{12},n_{21}),\qquad n=n_{12}+n_{21}$$

$$p_{mid}=\begin{cases}p_{ex}-f(k\mid n)&n_{12}\neq n_{21}\\ 1-\tfrac12 f(n_{12}\mid n)&n_{12}=n_{21}>0\\ 1&n=0\ \text{(propio)}\end{cases}\qquad \hat\Delta=100\,\frac{n_{12}-n_{21}}{N}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $n_{12}$ | casos con exito de a y fallo de b | |
| $n_{21}$ | casos con fallo de a y exito de b | |
| $\hat\Delta$ | exito de a menos exito de b | puntos |

Fuente: fagerland2013, p. 2 (tabla 3, notacion) y p. 3, ecs. (3)-(6); tabla 6, p. 7 (valores de control); recomendacion, pp. 1 y 8. mcnemar1947, p. 157, solo da la version asintotica, que no se usa.
Codigo: `mroc/analisis_resultados.py`:135-151, 549-558; comprobado con la tabla 6 en `tests/verificar.py`:684-689.
Nota: con $n$ = 0 la ec. (6) literal daria 0.5; el codigo da 1 (propio, declarado en `REFERENCIAS_PROTOCOLO.md` §9; D23). La replica (`mroc/analisis_replica.py`:126-135) usa el exacto condicional de statsmodels, que fagerland2013 (p. 8) desaconseja, sin correccion multiple (D23).

### (10.10) Wilcoxon de rangos con signo, ceros segun Pratt (secundario, suavidad)

$$d_k=x_{a,k}-x_{b,k}\ (k\in K^{\cap}),\qquad R_k=\mathrm{rango}(|d_k|)\ \text{(rangos medios, ceros incluidos)},\qquad T^+=\sum_{d_k>0}R_k$$

$$\mu_{T^+}=\frac{n(n+1)-n_0(n_0+1)}{4},\qquad \sigma^2_{T^+}=\frac{n(n+1)(2n+1)-n_0(n_0+1)(2n_0+1)-\tfrac12\sum_g(t_g^3-t_g)}{24},\qquad z=\frac{T^+-\mu_{T^+}}{\sigma_{T^+}},\qquad p=2\left[1-\Phi(|z|)\right]$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $n$ | casos con exito de ambos, ceros incluidos | 0 a 100 |
| $n_0$ | diferencias nulas | |
| $t_g$ | tamano de cada grupo de empates no nulos | |

Con `method="auto"` de scipy: z sin correccion de continuidad si $n>50$, o si hay empates o ceros y $n\ge14$; permutacion exacta si hay empates o ceros y $n\le13$; distribucion exacta de $T^+$ si $n\le50$ sin empates ni ceros. Con $n<6$, o todas las diferencias nulas, p = NaN: $p_{\min}(n)=2\cdot2^{-n}$ y $p_{\min}(5)$ = 0.0625.

Fuente: wilcoxon1945, pp. 81-82; pratt1959, resumen, p. 655 (*"rank the observations including the 0's, drop the ranks of the 0's"*). La z sin ceros ni empates: demsar2006, §3.1.3, p. 7. Las correcciones de ceros y empates de la varianza (Cureton 1967, Conover 1971) solo figuran en el docstring de scipy y no estan en la bibliografia.
Codigo: `mroc/analisis_resultados.py`:91 y 560-567; `scipy/stats/_wilcoxon.py`:76-273.
Nota: con $n$ hasta 100, lo habitual es la z asintotica; declarado en `REFERENCIAS_PROTOCOLO.md` §9 (D24).

### (10.11) Delta de Cliff

$$d=\frac{1}{n_a n_b}\sum_{i=1}^{n_a}\sum_{j=1}^{n_b}\operatorname{sign}(x_{a,i}-x_{b,j}),\qquad n_a=n_b=n\ \text{(emparejado: los } n^2 \text{ pares)}$$

Fuente: cliff1993, p. 499, ecs. (4) y (6); p. 501, caso emparejado (*"d = ΣΣd_ij/n² can be used to estimate δ"*).
Codigo: `mroc/analisis_resultados.py`:189-199 y 580.
Nota: solo descriptivo: no se calculan su varianza ni su intervalo (cliff1993, pp. 499-502), ni se ponen etiquetas de tamano (`REFERENCIAS_PROTOCOLO.md` §9).

### (10.12) Intervalo bootstrap de percentiles (secundario)

$$\hat\theta^*_b=\theta\big(z_{k^*_{b,1}},\dots,z_{k^*_{b,N}}\big),\ k^*_{b,i}\sim U\{1,\dots,N\};\qquad IC_{95}=\big[Q_{2.5}(\hat\theta^*),\,Q_{97.5}(\hat\theta^*)\big]$$

$$\theta_{exito}=100(\bar S_a-\bar S_b),\qquad \theta_{suav}=\frac{\sum_k c_k\,\Delta CV_k}{\sum_k c_k}\quad(c_k=1\ \text{si ambos tienen exito})$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $B$ | remuestreos | 10.000 |
| semilla | `default_rng([20260924, crc32(clave del contraste)])` | |

Fuente: agarwal2021, §4.1, p. 5 (percentiles 2.5 y 97.5 de la distribucion bootstrap) y p. 8; colas2018, §6, p. 19 (*"should not be used with less than N = 20 samples"*: se aplica a los 100 casos, no a las 10 semillas). $B$, la semilla y descartar remuestreos NaN son propios (`REFERENCIAS_PROTOCOLO.md` §9, punto 7). El bootstrap de percentiles no tiene fuente primaria en la bibliografia.
Codigo: `mroc/analisis_resultados.py`:89-90, 202-231, 550-552 y 571-575.

### (10.13) Correccion de Holm y p ajustados

$$p_{(1)}\le\dots\le p_{(m)},\qquad \tilde p_{(i)}=\min\Big\{1,\ \max_{j\le i}(m-j+1)\,p_{(j)}\Big\},\qquad \text{se rechaza }H_{(i)}\iff\tilde p_{(i)}\le\alpha$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\alpha$ | nivel por familia | 0.05 |
| $m$ (principal) | por (analisis, familia, criterio): F1 exito 12, F1 suavidad 6, F2 28, F3 36, F4 3 | |

Fuente: holm1979, p. 67 (niveles *"α/n, α/(n-1), ..., α/1"*). La forma con p ajustados (maximo acumulado) esta en aickin1996, p. 727 (*"q_i = max (n −j + 1) P_j or 1, whichever is smaller (1 ≤ j ≤ i)"*; se rechaza si *"q_i ≤ α"*, y *"each q_i is the "Holmed" P value"*) y la implementa statsmodels (seabold2010).
Codigo: `mroc/analisis_resultados.py`:622-636; `statsmodels/stats/multitest.py`:189-191, 233-245, 312-322.
Nota: los p NaN no cuentan en $m$ (D24).

### (10.14) Razon de desviaciones entre reglas del curriculo (OE5, descriptiva)

$$r=\frac{s_{prog}}{s_{paper}}\quad(\text{NaN si }s_{paper}=0)$$

Fuente: propia (`VERIFICACION.md` §29, decision del 24 sep 2026; `REFERENCIAS_PROTOCOLO.md` §9, punto 6, F4).
Codigo: `mroc/analisis_resultados.py`:506-527 (518-525), sobre $\bar p_s$ y $\bar v_s$.
Nota: es razon de desviaciones, no de varianzas ($r^2$), y no se contrasta.

### (10.15) Potencia de la t (t no central)

$$\lambda=\frac{\sqrt n\,(\mu-\delta_0)}{\sigma},\qquad \pi_{uni}=1-F_{t'_{n-1,\lambda}}\!\left(t_{1-\alpha^*,n-1}\right),\qquad \pi_{bil}=1-F_{t'_{n-1,\lambda}}(c)+F_{t'_{n-1,\lambda}}(-c),\quad c=t_{1-\alpha^*/2,n-1}$$

| Simbolo | Significado | Valor y unidades |
|---|---|---|
| $\mu$ | diferencia real | 0 ("iguala"); 10, 20, 30 puntos |
| $\sigma$ | desviacion real entre semillas | 10, 15, 25 puntos |
| $\alpha^*$ | umbral del primer paso de Holm | $\alpha$, $\alpha/12$, $\alpha/3$ |
| $t'$ | t no central | |

Resultado (reproducido): F1 "iguala" con $\sigma$ = 10, 15, 25: 42.7, 25.2 y 14.5 % sin corregir; 9.0, 3.8 y 1.7 % a $\alpha/12$. F1 "supera" con +20 puntos: 99, 77 y 28 %. F4 con 20 puntos: 100, 87 y 40 %.

Fuente: cohen1988, §2.3.4, p. 46, ec. (2.3.3) ($d_3'=(m-c)/\sigma$); §12.2, p. 544, ecs. (12.2.2) y (12.2.4) (parametro de no centralidad), de donde $\lambda=d_3'\sqrt n$; §2.3.5, p. 48 (pareada). La formula exacta es la de statsmodels (seabold2010); la t no central, `scipy.stats.nct` (virtanen2020).
Codigo: `mroc/potencia.py`:38-57 y 82-101; comprobado frente a statsmodels en `tests/verificar.py`:851-867. Simulacion de control, `potencia.py`:60-68 ($R$ = 20.000).
Nota: con $\alpha/m$ se obtiene una cota inferior de la probabilidad de rechazo con Holm; la superior es la cifra sin corregir. `REFERENCIAS_PROTOCOLO.md` §9, punto 13, da las dos (D25).

### (10.16) Potencia de Brown-Forsythe (justifica no contrastar varianzas)

$$W=\frac{(N-k)\sum_i N_i(\bar Z_{i\cdot}-\bar Z_{\cdot\cdot})^2}{(k-1)\sum_i\sum_j(Z_{ij}-\bar Z_{i\cdot})^2},\qquad Z_{ij}=|Y_{ij}-\mathrm{mediana}_i|,\qquad p=P(F_{k-1,N-k}>W)$$

Con $k$ = 2, $N_i$ = 10 y razones de desviacion 1.5, 2 y 2.5 ($R$ = 20.000): 12, 31 y 49 % con $\alpha$ = 0.05; 5, 14 y 25 % con 0.05/3.

Fuente: scipy `levene(center="median")`; Brown y Forsythe (1974), citado en su docstring, no esta en la bibliografia.
Codigo: `mroc/potencia.py`:71-79 y 102-106.

## 11. Diferencias encontradas en esta comprobacion

Diferencias entre el codigo, sus fuentes y el paper encontradas en la
comprobacion del 24 sep 2026 (D29-D32, en la revision del 25 sep). Las marcadas
antes de la tanda 1 tocan archivos de `config/congelados.txt` o el
protocolo del entrenamiento, y solo se podian cambiar sin romper la
comparabilidad antes de la primera tanda.

Estado. D10, D12 y D19 se corrigieron en el codigo (`VERIFICACION.md`
§32), y D29 en `mroc/env.py` (§36); D22 cambia ademas la comparacion con el umbral en
`mroc/analisis_resultados.py`; las demas se declaran. Cada punto describe lo
que se encontro, no el estado actual. Faltan D9, D16, D21 y D27, que eran
erratas de la documentacion ya corregidas.

### Protocolo de entrenamiento y evaluacion

- D1. Amortiguamiento de los elevones. bohn2019, p. 526, ec. (21): $\zeta=1/\sqrt2$; PyFly usa 1.71 (`PYFLY/pyfly_config.json`:157 y 171). Es el codigo de los autores y se replica, pero la diferencia no esta declarada (ec. 1.3).
- D2. Limites de los elevones. bohn2019, p. 526: ±30°. PyFly: [-30°, +35°] (`pyfly_config.json`:149-166), de donde salen el elevador virtual [-30°, 35°], el aleron virtual [-32.5°, 32.5°], la accion nula en $\delta_e$ = +2.5° (ec. 4.1) y el limite de 35° del elevador en el PID. No declarado. Ademas, `mroc/env.py`:95-97 dice que el aleron va de -30 a 35 y vale -0.08 en el reinicio: va de -32.5 a 32.5 y vale 0.
- D3. Rango de la recompensa. `VERIFICACION.md` §8 (*Analisis de la recompensa*) la daba en [-1, 0]; con el termino de accion y `action_bound` sin tope no esta acotada (ec. 5.5): minimo medido -3.25 por paso con acciones aleatorias, y -1999 con `step_fail`. Reverificada el 24 sep 2026: la conclusion es correcta; las cifras, no. El -3.25 no se reproduce ni hay script que lo generara: con acciones $\mathcal N(0,1)$ el minimo crece con los pasos muestreados (depende del maximo de una normal) y con `action_space.sample()` la recompensa es -inf; -1999 es la cota de `step_fail` (fallo en el paso 1), no un valor medido. Queda la cota analitica de la ec. 5.5, comprobada en `tests/verificar.py`, bloque 4.
- D4. Exito en entrenamiento con 95 de 100 pasos. `CFG`:134, `success_streak_fraction` 0.95 (como el paquete y los modelos de los autores); `VERIFICACION.md` §8 decia que el exito de entrenamiento "exige 100 pasos consecutivos". Solo afecta al curriculo (ec. 6.4).
- D5. Truncamiento frente a [C-train]. El entorno marca el limite de 2000 pasos como truncado y SB3 arranca con el valor (ec. 6.6); [C-train] usaba la API de cuatro valores y SB PPO2 no distingue truncamiento, asi que lo trataba como fin de episodio. `mroc/env.py`:226-230 lo presenta como correccion, pero `REFERENCIAS_PROTOCOLO.md` no lo lista como diferencia con [C-train].
- D6. Discretizacion del integrador del PID (menor). bohn2019, p. 529: *"forward Euler"*. El codigo suma el error actual antes de calcular la salida (ec. 8.2), lo que es una diferencia hacia atras.
- D7. Tiempo de establecimiento. El codigo da el final de la primera racha de 100 pasos (+0.99 s sobre la entrada) y, por variable, no comprueba que no vuelva a salir de la banda (ec. 9.3), frente al *"never leave this bound again"* del paper.
- D8. NaN y metricas cortadas en el exito. El tiempo de subida y la sobreoscilacion son NaN cuando no hay cruce y quedan fuera de las medias (ecs. 9.4, 9.5 y 9.7). En la replica del PID sin turbulencia, 73 de 100 sobreoscilaciones de alabeo son NaN. Como el episodio acaba al exito, la sobreoscilacion y la variacion de control se miden solo hasta ese paso.
- D10. El perfil paper no reproduce la perdida del critico de SB PPO2. SB3 con `clip_range_vf=0.2` usa solo el termino recortado y sin factor 1/2; SB PPO2, $\tfrac12\,\mathrm{mean}(\max(\cdot,\cdot))$ (ec. 7.12). `REFERENCIAS_PROTOCOLO.md` §1 y `mroc/entrenar_ppo.py`:84-89 lo presentan como traduccion exacta. Corregida el 24 sep 2026, antes de la prueba de los hiperparametros del paper (`VERIFICACION.md` §32.3 y §34): el perfil paper entrena con `PPOCriticoPPO2` (`mroc/critico_ppo2.py`), con prueba en `tests/verificar.py`, bloque 5. Afecta a la ablacion archivada de `VERIFICACION.md` §8, no al perfil sb3.

### Viento y turbulencia

- D11. El defecto de orden de argumentos debilita la turbulencia de los autores, no la refuerza. `PYFLY/pyfly.py`:648 pasa `(turbulence_sim_length, dt, b)` a `(dt, b, h)`: el ruido queda escalado por $\sqrt{\pi/1500}$ en vez de $\sqrt{\pi/0.01}$ y las muestras, separadas 1500 s: la salida es casi ruido blanco de amplitud minima. Medido en esta comprobacion (50 semillas, ligera, 1500 pasos): desviacion tipica de $u$, $v$, $w$ de 0.045, 0.032 y 0.006 m/s con la llamada de PyFly, frente a 1.06, 1.04 y 0.77 m/s con los argumentos en su sitio (2000 s simulados), lo que pide la MIL-F-8785C a 100 m. `VERIFICACION.md` §1.1 y `mroc/dryden_mroc.py`:16-17 lo describen solo como "ganancias hasta ~6 veces mayores" (cierto para el numerador del filtro, no para el efecto neto); `VERIFICACION.md` §16 ya concluye, por la via empirica, que [C-res] se obtuvo "con una turbulencia que exige menos". Historia (comprobada en el repositorio de pyfly): el defecto no existia en el codigo del paper. Hasta `4150d82` (23 abr 2020) la firma era `(size, dt, b, h=100, V_a=25, intensity)` y la llamada coincidia; ese commit quito `size` sin cambiar la llamada. El commit del paper (`131fc42`, 14 nov 2019) pedia `pyfly==0.1.1` del master, que era `c6353e0` (13 nov 2019). [C-res] (`cd691e1`, 23 abr 2020, 8 minutos despues de `4150d82`) pudo generarse ya con el defecto; no se puede saber. Afecta a PyFly 0.1.2 y a la replica con `--dryden original`, no a la Tabla III del paper; `MROCDrydenGustModel` construye el modelo con los argumentos correctos.
- D12. Ruido cruzado en las rafagas angulares (antes de la tanda 1). Corregida el 24 sep 2026 en `MROCDrydenGustModel.simulate`, con prueba en `tests/verificar.py` (`VERIFICACION.md` §32.2). Hallazgo: `PYDRY/`:192-193 alimenta $H_q$ (construido con $H_w$) con el ruido de $H_v$, y $H_r$ (construido con $H_v$) con el de $H_w$; la MIL-F-8785C (p. 60) exige $q_g$ correlada con $w_g$ y $r_g$ con $v_g$. Medido: corr($r$, $w$) = 0.250 y corr($r$, $v$) = 0.003. Los espectros de cada componente son correctos; falla la correlacion entre componentes. `MROCDrydenGustModel` hereda `simulate`, asi que afecta a los escenarios del reentrenamiento (ec. 2.12).
- D13. Ejes de la turbulencia. PyFly suma $u_g$, $v_g$, $w_g$ en ejes cuerpo (`PYFLY/pyfly.py`:1389), como beard2012 (p. 55); la MIL-F-8785C (p. 60) orienta $u_g$ con el viento medio relativo y $w_g$ en vertical, y MathWorks transforma despues a ejes cuerpo. Con $\sigma_u/\sigma_w$ = 1.38 la eleccion importa. (ec. 2.18).
- D14. `mroc_extremo` usa la racha como viento medio. La racha es un pico de 3 s que solo se informa si supera la media en 10 kt (wmo2019, 15.5.5, p. A-29), y $W_{20}$ es *"mean wind speed at 20 feet"* (milf8785c, figura 9, p. 52). La media sale de 192 de los 299 eventos. La decision esta declarada (`REFERENCIAS_PROTOCOLO.md` §7); el choque de definiciones, no.
- D15. Redondeos y filtros sin declarar en los escenarios. $W_{20}$ se redondea a 0.1 kt (7.451 → 7.5, +0.66 %) mientras el viento medio usa 4 decimales. La media de `mroc_tipico` excluye calmas (2.3 %) y VRB, pero `mroc/dryden_mroc.py`:168 y `REFERENCIAS_PROTOCOLO.md` §7 dicen "media del viento sostenido".
- D17. Altura del modelo de Dryden. bohn2019 no menciona la altitud. En el PyFly del paper la $h$ de Dryden era 100 m, su valor por defecto (en PyFly 0.1.2, 2.1 m por el defecto de D11), pero la altitud del avion se sortea entre 20 y 100 m: la altura del modelo de turbulencia no es la del vuelo. Menores del mismo modulo, sin efecto practico: la rejilla de `lsim` tiene paso $L\Delta t/(L-1)$; la interpolacion lineal del ruido atenua un 1.5 % la $\sigma$ de $p$ (ec. 2.14); la direccion del viento medio y el ruido de Dryden salen de dos generadores con la misma semilla (`PYFLY/pyfly.py`:660-662); el factor 3.281.

### Densidad y modelo del X8

- D18. Densidad frente a CIPM-2007. El factor de mejora $f$ = 1 no esta declarado (solo $Z$ = 1), y el efecto que el codigo llama "no cuantificado" es -0.031 % (ec. 3.5). `VERIFICACION.md` §4 habla de "Magnus-Tetens" (los coeficientes son los de Alduchov y Eskridge) y de "1.225 exacto" (da 1.225022). `mroc/densidad_mroc.py`:56-58 atribuye $R$, $M_a$ y $M_v$ a la "tabla 1" de picard2008, pero estan en el texto de las pp. 150-151.
- D19. QNH imposibles en la media de la densidad (antes de la tanda 1). Corregida el 24 sep 2026: filtro con los extremos mundiales de la OMM (870-1083.8 hPa; omm2025extremos, p. 1), `RHO_MROC` = 1.0502 y escenarios regenerados (`VERIFICACION.md` §32). Hallazgo: 53 de 129.344 reportes tienen QNH fuera de 950-1050 hPa (de 2.0 a 1693 hPa) y ningun filtro los quita, a diferencia del viento. Sin ellos, $\rho_{MROC}$ pasa de 1.050073 a 1.050216: 1.0502 en vez del 1.0501 de `mroc/escenarios.py`:48 (+0.014 %). Efecto despreciable, pero el valor esta en un archivo congelado.
- D20. Coeficientes del X8. Varios de `x8_param.mat` no son los de la tabla V de gryte2018 (p. 831): $C_{m_0}$ 0.018, $C_{m_\alpha}$ -0.2524, $C_{m_{\delta_e}}$ -0.2292, $C_{n_r}$ -0.072; $C_{D_p}$ no esta en la tabla; el polinomio de resistencia de Gryte esta comentado (`PYFLY/pyfly.py`:1219). $C_{m_q}$ va con $b/(2V_a)$, como la ec. (6) impresa de gryte2018; su tabla IV (p. 831), el codigo de los autores (`forces.m`:56) y beard2012 usan $c/(2V_a)$. bohn2019, p. 526: *"coefficients are taken from [27]"*. Es el modelo de los autores; solo documentacion (ecs. 1.6-1.7). Reverificada el 24 sep 2026 contra la imagen de la tabla V: las cuatro cifras y la linea 1219 son correctas (tabla: $C_{m_0}$ 0.0302 WT, 0.00439 XFLR5; $C_{m_\alpha}$ -0.126, -0.227; $C_{m_{\delta_e}}$ -0.206, -0.325; $C_{n_r}$ -0.012, XFLR5). Faltaba: $C_{Y_0}=C_{l_0}=C_{n_0}$ = 0 (WT: 0.00316, 0.00413, -0.000471); $C_{D_0}$, $C_{D_{\alpha1}}$ y $C_{D_{\alpha2}}$ coinciden con la tabla pero no se usan; $C_{D_q}$ = 0 porque gryte2018 no lo estima (p. 831), y $C_{m_{fp}}$, $e$, $\alpha_0$ y $M$ tampoco estan. El resto coincide con la columna WT (estaticos) o la de XFLR5 (amortiguamiento). El repositorio que enlaza gryte2018 (p. 834, nota 7; github.com/krisgry/x8, README del commit `f9686c2`, 14 jun 2018) explica $C_{n_r}$ (*"C_n_r has been multiplied with 6, compared to the value found from XFLR"*), los tres ceros (*"C_l_0 = C_n_0 = C_Y_0 = 0 due to symmetries"*; gryte2018, pp. 833-834) y $C_{m_{\delta_e}}$ (*"C_m_alpha = -0.4629, C_m_0 = 0.0227, C_m_delta_e = -0.2292"*). $C_{m_0}$ = 0.018, $C_{m_\alpha}$ = -0.2524, $C_{D_p}$, $C_{m_{fp}}$, $e$, $\alpha_0$ y $M$ no estan en ninguna fuente: los fija PyFly (en `pyfly.py` desde `0c678c3`, 6 jun 2019; en `x8_param.mat` desde `f58a26f`, 21 ago 2019).

### Estadistica

- D22. Desviacion nula justo en el margen. La tolerancia se aplica a la desviacion pero no a la comparacion $\bar d>\delta_0$ (`mroc/analisis_resultados.py`:181): con todas las semillas exactamente 5 puntos por debajo del PID, la media puede salir -4.999999999999993 y dar p = 0 (73 de 2000 configuraciones simuladas). Improbable con datos reales; el archivo no esta congelado.
- D23. McNemar. `mcnemar_midp(0, 0)` devuelve 1; la ec. (6) de fagerland2013 daria 0.5 (propio, no declarado). La replica usa el exacto condicional (`mroc/analisis_replica.py`:134), que fagerland2013 (p. 8) desaconseja, sin correccion multiple; `REFERENCIAS_PROTOCOLO.md` §9 lo da por sustituido.
- D24. Wilcoxon y Holm. Con hasta 100 casos, scipy da casi siempre la z asintotica con la correccion de ceros de Cureton (sin fuente en la bibliografia); la documentacion solo dice `scipy.stats.wilcoxon`. Holm excluye los p NaN de la familia (`analisis_resultados.py`:629-635), lo que reduce $m$; no esta en el plan (punto 8).
- D25. "Entre el 1.7 % y el 9 %". Es la potencia al umbral del primer paso de Holm ($\alpha/12$): una cota inferior de la probabilidad de concluir "iguala"; la superior es la cifra sin corregir (14.5-42.7 %). `REFERENCIAS_PROTOCOLO.md` §9 la presenta como exacta ("solo se confirma"); `mroc/potencia.py`:20-21 si dice "primer paso".
- D26. Cifras de la potencia. Las de Benjamini-Hochberg salen de simulaciones no versionadas: 3.5 % de "iguala" con Holm y 4.1 % con BH (`VERIFICACION.md` §29). La mediana de 15.7 que usan `mroc/potencia.py`:41-43 y `REFERENCIAS_PROTOCOLO.md`, recalculada sobre `datos/archivo_2026-09-23/`, es 15.65 (desviacion entre 3 semillas por tipo y escenario).

### Descripciones

- D28. Descripciones inexactas en comentarios del codigo y en la bibliografia.
  - `mroc/evaluar.py`:73-74: las semillas de entrenamiento no llegan "como mucho a 14", sino a 9528 (ec. 6.7).
  - `mroc/escenarios.py`:20-22 dice que el paper "simula al nivel del mar"; el paper no da la densidad, es una inferencia del codigo.
  - El PID de PyFly no es "en cascada": son tres lazos desacoplados sin lazo exterior.
  - `mroc/entrenar_ppo.py`:209 (congelado) remite a `REFERENCIAS_PROTOCOLO.md` 3 para las semillas; la fila *Semillas* esta en la seccion 1.

- D29. La Va inicial con viento sorteado (encontrada el 25 sep 2026 en la revision previa a la tanda 1; corregida). La velocidad del estado inicial, sorteada en entrenamiento o del caso de [C-test] en evaluacion, se trataba como respecto a tierra y el viento se sumaba despues: la Va inicial iba de 8 a 25 m/s en entrenamiento a nivel 0.25 con 7 m/s (frente a 15-18) y de 5.6 a 42.9 m/s en [C-test] con 15 m/s, con errores de Va del objetivo de hasta 18 m/s. Los conjuntos con viento de los autores conservan la Va del caso. Se corrige en `mroc/env.py`:249-277 (ec. 2.18); `sin_turbulencia` no cambia. `VERIFICACION.md` §36.

- D30. La turbulencia arranca en cero en cada episodio (declarada el 25 sep 2026). PyFly reinicia los filtros de Dryden sin estado inicial (`PYDRY/`:155-156; `mroc/dryden_mroc.py`:103): las rafagas valen 0 en $t=0$ y tardan en alcanzar su regimen. En los 100 casos de `mroc_severo`, la rms de $u_g$, $v_g$ y $w_g$ es 0.28 / 0.27 / 0.48 veces la $\sigma$ de las ecs. 2.14 y 2.19 en el primer segundo, 0.45 / 0.47 / 0.71 en los tres primeros y 0.74 / 0.83 / 0.95 en los 15 s; en una simulacion continua de 2000 s quedan dentro del 2 %. [P] usa el mismo PyFly: se conserva. `VERIFICACION.md` §37.
- D31. El escenario severo cuenta 3 reportes VRB que el tipico excluye (declarada el 25 sep 2026). `mroc/analisis_mroc.py`:231 filtra los eventos WS R07 solo por el control de calidad del viento, no por la regla de reporte valido del tipico (D15): entran 3 VRB de 1, 2 y 3 kt entre 298. Sin ellos, 14.7017 kt de media, $W_{20}$ = 13.4 kt en lugar de 13.2 y 7.56 m/s en lugar de 7.50, un 1 %. Se conserva. `VERIFICACION.md` §37.
- D32. Defecto latente de PyFly al encadenar tramos de Dryden (declarado el 25 sep 2026; no se activa). Si la turbulencia se simulara en un segundo tramo, `scipy.signal.lsim` con $T_0>0$ hace decaer el estado heredado sin entrada. No ocurre porque la longitud simulada es la del episodio (2000 pasos en entrenamiento y 1500 en evaluacion); morderia si se alargaran los episodios. `VERIFICACION.md` §37.

## 12. Lo que queda sin fuente

Valores y formulas que solo tienen el codigo como respaldo, o una fuente que
no esta en la bibliografia. Los propios ya declarados en
`REFERENCIAS_PROTOCOLO.md` no se repiten salvo que falte algo.

### Solo en el codigo de los autores ([C-env], [C-train], PyFly)

Se replican porque son el codigo del paper; en la memoria se citan como tal.

- Ley `compensate` del objetivo de Va y sus constantes (ec. 4.3).
- $\zeta_\phi=\zeta_\theta$ = 3.2 (el paper dice 3.3 y 2.25), el termino `action_bound`, `step_fail` y $\rho$ = 0.95 del exito en entrenamiento (ecs. 5.2, 5.4, 5.6 y 6.4).
- Restricciones de 70 m/s y ±720°/s (ec. 6.5), anadidas despues del paper.
- Ruido de reinicio de ±dt y suma de cambios en la observacion (ec. 4.4).
- Numeros del curriculo (0.25, 25, 15, factor 2), escalado lineal por nivel y sorteo con $\Delta$ (ecs. 6.1-6.3).
- Formula lineal del escalado de la accion (ec. 4.1).
- $\zeta$ = 1.71 y limites -30/+35° de los elevones (ecs. 1.2-1.3), saturaciones angulares del PID (ec. 8.2).
- Integracion RK45 con el comando retenido (ec. 1.1) y retencion de la turbulencia durante cada paso (ec. 2.15).
- Signo de $H_q$ y $H_r$ (ec. 2.12): la rama de PyFly es la contraria a la definicion de milf8785c (p. 58); su equivalencia por restar $\boldsymbol\omega_w$ es propia. $h$ = 100 m de Dryden (ec. 2.16).
- NaN del tiempo de subida y de la sobreoscilacion, su exclusion de las medias y el establecimiento al final de la racha (ecs. 9.3-9.5 y 9.7); el 3 fijo del denominador de la variacion de control (ec. 9.6).
- $C_{m_0}$ = 0.018, $C_{m_\alpha}$ = -0.2524, $C_{D_p}$, $C_{m_{fp}}$, $e$, $\alpha_0$, $M$ y los terminos de placa plana (ecs. 1.6-1.7): solo en PyFly (`0c678c3`, `f58a26f`). $S$ = 0.75 m², $C_{n_r}$ = -0.072, $C_{m_{\delta_e}}$ = -0.2292 y $C_{Y_0}=C_{l_0}=C_{n_0}$ = 0: en github.com/krisgry/x8 (README), que no esta en la bibliografia (D20).

### Solo en la biblioteca (SB3, scipy, statsmodels, numpy)

- Actualizacion de `RunningMeanStd` y sus epsilon (ec. 7.1): el codigo remite a Wikipedia; la fuente primaria (algoritmo paralelo de Chan et al.) no esta en la bibliografia.
- Arranque con el valor al truncar (ec. 6.6): solo andrychowicz2021 como fuente secundaria; Pardo et al. (2018), la directa, no esta en la bibliografia.
- Recorte del critico de SB3 (solo el termino recortado), `vf_coef` = 0.5, `log_std` inicial 0 e independiente del estado, ganancias de la inicializacion ortogonal, eps de Adam (1e-5) y las constantes 1e-8 y 1e-6 (ecs. 7.11-7.17). Adam (Kingma y Ba, [KB14] en schulman2017) no esta en la bibliografia.
- Metricas de diagnostico de PPO (ec. 7.19).
- Percentil de tipo 7 de Hyndman y Fan (1996) (ec. 2.4).
- Integracion de `lsim` (ec. 2.15).
- Correcciones de ceros y empates de la varianza de Wilcoxon (Cureton 1967, Conover 1971) (ec. 10.10); exclusion de los NaN en Holm (ec. 10.13); bootstrap de percentiles, sin Efron en la bibliografia (ec. 10.12); Brown y Forsythe (1974) (ec. 10.16).

### Propios

- Factor $\sqrt{\pi/\Delta t}$ del ruido de Dryden (ec. 2.14): se deduce de la pagina *Band-Limited White Noise* de MathWorks, que falta en la bibliografia; su aplicacion al Dryden es propia.
- Componente de frente con el coseno (ec. 2.5); tope de 60 kt de la racha.
- Redondeo de $W_{20}$ a 0.1 kt (ec. 2.19), declarado desde el 24 sep 2026 en `REFERENCIAS_PROTOCOLO.md` §7 (D15).
- Densidad: gradiente ISA aplicado a la temperatura real y punto de rocio constante con la altura (ec. 3.6); media aritmetica como valor del escenario (ec. 3.7).
- Estadistica: tolerancia 1e-9 de la desviacion nula (ec. 10.8); `mcnemar_midp` con $n$ = 0 igual a 1 (ec. 10.9); $B$ = 10.000 y la semilla del bootstrap (ec. 10.12); parametros de la potencia ($\sigma$ = 10, 15, 25; +10, 20, 30 puntos; razones 1.5, 2, 2.5; $R$ = 20.000) y la mediana de 15.65 (D26).
- Unidades de las ganancias del PID (ec. 8.3): analisis dimensional propio.
