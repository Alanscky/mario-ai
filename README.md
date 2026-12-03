# Mario AI: agente PPO para Super Mario Bros. 1-1

Agente autónomo que juega el Mundo 1-1 de Super Mario Bros. usando **aprendizaje por
refuerzo (PPO)**. Solo ve la imagen del juego (los últimos 4 fotogramas en gris de 84×84)
y decide una acción cada 4 fotogramas.
Proyecto para el *Mario AI Challenge* del curso de Inteligencia Artificial.

**Agente final: `models/config_cd`** (configuración C+D, 6 millones de pasos).

| Métrica (100 intentos, política estocástica) | C+D |
|---|---|
| Completa el nivel | 94% |
| Puntaje final promedio (intentos completados) | 25,751 |
| Intento determinista | **26,300 puntos** en 1,080 fotogramas (18.0 s) |

---

## 1. Estructura

```
mario-ai/
├── mario_ai/                # paquete del agente
│   ├── env.py               # juego + capas de entrenamiento (frame-skip, recompensa, conteo final)
│   ├── preprocessing.py     # imagen -> 84x84 gris y apilado de 4 frames
│   └── agent.py             # clase Agent: LO QUE SE ENTREGA AL EVALUADOR
├── configs/                 # una configuración por archivo (A, B, C, D, prueba rápida)
├── models/                  # modelos entrenados (model.zip + configuración + métricas)
├── results/                 # evaluaciones de 100 intentos y gráficas (results/figuras)
├── notebooks/               # notebook de experimentación y entrenamiento en Colab
├── check_env.py             # verifica la instalación (correr primero)
├── train.py                 # entrena con PPO
├── evaluate.py              # evalúa como el evaluador: métricas, puntaje final, video
└── plot_results.py          # genera las gráficas a partir de los CSV
```

Recorrido de los datos: `check_env.py` → `train.py` → `evaluate.py` → `plot_results.py`.

## 2. Instalación

> **Requisitos clave:** Python 3.10 (probado también 3.12) y `numpy<2`.
> El emulador (`nes-py`) se compila al instalarse y **no funciona con NumPy 2**
> (`OverflowError: ... out of bounds for uint8`).

### Linux (Fedora, Mint, Ubuntu)
```bash
# Fedora:      sudo dnf install -y gcc-c++ git uv
# Mint/Ubuntu: sudo apt install -y build-essential git curl && curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/Alanscky/mario-ai.git && cd mario-ai
uv python install 3.10
uv venv -p 3.10 venv
source venv/bin/activate
# PyTorch: versión CPU (sin GPU NVIDIA, incluidas GPUs AMD viejas tipo RX 470/570/580)
uv pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
# o con GPU NVIDIA:  uv pip install torch==2.3.1
uv pip install -r requirements.txt
python check_env.py
```

### macOS
```bash
xcode-select --install                       # compilador para el emulador
curl -LsSf https://astral.sh/uv/install.sh | sh    # luego cerrar y abrir la Terminal
cd mario-ai
uv python install 3.10 && uv venv -p 3.10 venv && source venv/bin/activate
uv pip install torch==2.3.1
uv pip install -r requirements.txt
python check_env.py
```
En algunas Mac la ventana `--render` no abre; usar `--video` en su lugar.

### Windows
1. Instalar Python 3.10 (python.org) y **Visual Studio Build Tools** con
   "Desktop development with C++".
2. En PowerShell:
   ```powershell
   py -3.10 -m venv venv
   venv\Scripts\activate
   pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   python check_env.py
   ```

### Google Colab
Abrir `notebooks/colab_train.ipynb` y seguir las celdas (incluye reiniciar la sesión
para que tome `numpy<2`).

### ¿Funcionó?
`python check_env.py` debe terminar con `Todo listo.` y mostrar
`[OK] N observaciones idénticas entre entrenamiento y Agent`.
Al importar aparece un aviso de que *Gym has been unmaintained*: es normal.

## 3. Uso rápido

```bash
# Ver jugar al agente final (ventana a velocidad real, incluye el conteo final)
python evaluate.py --model models/config_cd --deterministic --episodes 1 --render

# Grabar video
python evaluate.py --model models/config_cd --deterministic --episodes 1 --video results/final.mp4

# Evaluación formal: 100 intentos con política estocástica
python evaluate.py --model models/config_cd --episodes 100 --label config_cd_100

# Gráficas de todas las configuraciones
python plot_results.py
```

Opciones de `evaluate.py`:

| Opción | Qué hace |
|---|---|
| `--model` | Carpeta del modelo (`models/config_X`) o un checkpoint `.zip` |
| `--deterministic` | Siempre la acción más probable: el intento sale idéntico cada vez |
| `--episodes N` | Número de intentos |
| `--seed N` | Semilla del azar; el intento N+1 de una evaluación se repite exacto con `--seed N` |
| `--render` / `--fps 30` | Ventana en vivo (60 fps = velocidad real; 30 = cámara lenta) |
| `--video ruta.mp4` | Graba el primer intento, incluido el conteo final |
| `--max-frames N` | Límite de fotogramas por intento (provisional: 10,000) |

## 4. Cómo funciona

### Ciclo del agente
```
fotograma crudo (240x256 RGB) ──► Agent.act()
                                   ├─ ¿toca decidir? (cada 4 fotogramas)
                                   │    ├─ gris + 84x84
                                   │    ├─ apilar con los 3 anteriores -> (84,84,4)
                                   │    └─ red convolucional (PPO) -> acción
                                   └─ si no, repetir la acción anterior
                              ◄── índice de acción (0..6, conjunto SIMPLE_MOVEMENT)
```

### Formalización (MDP)
| Elemento | Definición |
|---|---|
| Estado | Últimos 4 fotogramas en gris 84×84 (el movimiento se infiere entre frames; es un POMDP tratado como MDP) |
| Acciones | `RIGHT_ONLY` (5) en A; `SIMPLE_MOVEMENT` (7) en B, C, D y C+D |
| Transición | El emulador; el agente decide cada 4 fotogramas (1/15 s) |
| Recompensa | Avance en X − reloj − muerte, más lo que agrega cada configuración (abajo) |
| Descuento | γ = 0.9 (horizonte efectivo ≈ 10 decisiones ≈ 0.7 s) |
| Éxito / fracaso | Tocar la bandera / morir (una sola vida), o llegar al límite de fotogramas |
| Política | Red convolucional (`CnnPolicy` de Stable-Baselines3) entrenada con PPO |

### Cómo se calcula el puntaje
La librería termina el episodio en cuanto Mario toca el asta; los puntos del asta y del
tiempo se suman después. `evaluate.py` deja correr el juego (sin que el agente actúe) para
medir el **puntaje final**:

**Puntaje final = enemigos (100 c/u) + asta (100 a 5,000 según la altura)
+ fuegos artificiales (500 c/u) + tiempo sobrante × 50**

Salen 1, 3 o 6 fuegos si el último dígito del reloj al tocar el asta es 1, 3 o 6.
Máximo en el asta: 5,000 + 3,000 = 8,000.

### Configuraciones
Cada una cambia solo lo indicado respecto a la anterior:

| Config | Qué cambia | Pasos | Motivo |
|---|---|---|---|
| A | Base: 5 acciones a la derecha, recompensa del entorno | 2M | Línea base |
| B | 7 acciones + bonus por bandera + castigo extra por morir | 2M | Más maniobra y más seguridad |
| C | B + puntos del marcador (enemigos) en la recompensa | 2M (+2M) | El puntaje cuenta para la competencia |
| D | C + puntaje final (asta, fuegos, tiempo) en la recompensa | 4M | La recompensa sigue exactamente el puntaje oficial |
| **C+D** | Continúa C (4M) con la recompensa de D | +2M = 6M | Aprendizaje por etapas: primero terminar el nivel, luego optimizar el final |

La comparación en igualdad de condiciones es **A, B, C y D a 2M pasos**
(D a 2M: `models/config_d_2m`, el checkpoint de 2M de D). Los entrenamientos
posteriores (C a 4M, D a 4M, C+D, E, F, G y G+D) son refinamientos o experimentos y se reportan aparte.

### Resultados (100 intentos, política estocástica)
| | A | B | C (2M) | C (4M) | D (4M) | **C+D (6M)** |
|---|---|---|---|---|---|---|
| Completa el nivel | 90% | 90% | 81% | 92% | 91% | **94%** |
| Enemigos (puntos) | 580 | 400 | 937 | 975 | 721 | 985 |
| Puntaje final (completados) | 18,283 | 19,683 | 20,660 | 22,824 | 21,219 | **25,751** |
| Puntaje final (determinista) | 18,350 | 19,750 | 21,700 | 23,300 | 23,100 | **26,300** |
| Fotogramas (mediana al completar) | 1,076 | 1,067 | 1,084 | 1,080 | **1,055** | 1,080 |

### Experimentos adicionales (no superaron a C+D)
| | E (9M) | F (8M) | G (4M) | G+D (6M) |
|---|---|---|---|---|
| Cambio | C+D con γ 0.97 y entropía 0.02 | C+D con bonos por bloques, monedas y champiñón | Desde cero: C + bonos de F | G afinado con la recompensa de D |
| Completa el nivel | 57% | 85% | 92% | 88% |
| Puntaje final (completados) | 21,675 | 22,918 | 21,535 | 18,834 |
| Puntaje final (determinista) | muere (1,100) | 23,350 | 22,000 | 20,250 |

Modelos en `models/config_e`, `config_f`, `config_g` y `config_gd`. El análisis de cada uno
está en las secciones 8 y 9 del notebook.

Detalle por intento: `results/<config>_100/episodes.csv`; resumen: `summary.json`.
Intentos deterministas: `results/det_<config>/`.

## 5. Reproducir los entrenamientos

```bash
python train.py --config configs/config_a.yaml --run-dir runs/config_a
python train.py --config configs/config_b.yaml --run-dir runs/config_b
python train.py --config configs/config_c.yaml --run-dir runs/config_c
python train.py --config configs/config_c.yaml --run-dir runs/config_c_4m --resume runs/config_c/model.zip --timesteps 2000000
python train.py --config configs/config_d.yaml --run-dir runs/config_d
python train.py --config configs/config_d.yaml --run-dir runs/config_cd --resume runs/config_c_4m/model.zip --timesteps 2000000
# Experimentos adicionales
python train.py --config configs/config_e.yaml --run-dir runs/config_e --resume models/config_cd/model.zip --timesteps 3000000
python train.py --config configs/config_f.yaml --run-dir runs/config_f --resume models/config_cd/model.zip --timesteps 2000000
python train.py --config configs/config_g.yaml --run-dir runs/config_g
python train.py --config configs/config_d.yaml --run-dir runs/config_gd --resume models/config_g/model.zip --timesteps 2000000
```

- Tiempo de referencia: **~1 h 45 min por cada 2 millones de pasos** en CPU de 12 núcleos
  sin GPU (~320 pasos/s). Las configuraciones con conteo del puntaje final (D, C+D, E)
  tardan 1.4–2.1 h por millón de pasos. En total, los experimentos sumaron ~34 h. Cada `meta.json`
  registra el hardware, las versiones y la duración real.
- `Ctrl+C` guarda el modelo antes de salir; se reanuda con `--resume` desde
  `runs/<run>/checkpoints/`.
- En Linux, para que la PC no se suspenda:
  `systemd-inhibit --what=sleep:idle --why="Entrenando" python train.py ...`
- Progreso en vivo: `tensorboard --logdir runs` → http://localhost:6006
  (métrica clave: `mario/x_pos_mean_100`).

Salidas de cada entrenamiento en `runs/<run>/` (no se sube a git): `model.zip`,
`agent_config.json`, `checkpoints/`, `episodes.csv`, `tb/`, `config.yaml`, `meta.json`.
Para conservar un modelo:
```bash
mkdir -p models/<nombre>
cp runs/<run>/{model.zip,agent_config.json,config.yaml,meta.json,episodes.csv} models/<nombre>/
```

## 6. Conectar el agente a otro evaluador

La interfaz (sección 3.10 del proyecto) está en `mario_ai/agent.py`:

```python
from mario_ai.agent import Agent

agent = Agent("models/config_cd")   # 1. inicializar: carga el modelo
agent.reset()                       # 2. reiniciar el estado interno (al inicio de cada intento)
action = agent.act(frame)           # 3-4. observación -> acción válida
agent.close()                       # 5. finalizar
```

- **Observación:** el fotograma crudo del juego, `numpy uint8 (240, 256, 3)`. El agente
  hace por dentro el preprocesamiento, el apilado de frames y la repetición de acciones.
- **Acción:** índice del conjunto `SIMPLE_MOVEMENT` de `gym-super-mario-bros`
  (mismo orden, verificado).

Ejemplo con el entorno estándar de `gym-super-mario-bros` (probado):

```python
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from mario_ai.agent import Agent

env = JoypadSpace(gym_super_mario_bros.make("SuperMarioBros-1-1-v0",
                  apply_api_compatibility=True, render_mode="rgb_array"), SIMPLE_MOVEMENT)
agent = Agent("models/config_cd")
obs, info = env.reset()
agent.reset()
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(agent.act(obs))
    done = terminated or truncated
agent.close()
```

Adaptaciones según el evaluador:

| Si el evaluador… | Hacer |
|---|---|
| ya repite cada acción varios fotogramas (frame skip) | `Agent(..., frame_skip=1)` |
| usa otro conjunto de acciones (p. ej. `COMPLEX_MOVEMENT`) | `COMPLEX_MOVEMENT.index(agent.action_buttons(a))` |
| pide los botones como byte del control de NES | `agent.action_byte(a)` |
| quiere una política reproducible | `Agent(..., deterministic=True)` (valor por defecto) |
| pasa otra imagen (otro tamaño o ya procesada) | Ajustar `preprocess_frame` en `preprocessing.py` (**obliga a reentrenar** si cambia lo que ve la red) |

El agente se entrenó con la versión **v0** del nivel (gráficos originales). Otra versión
visual (v1–v3) puede degradar su desempeño.

## 7. Entorno probado

| | Versión |
|---|---|
| Python | 3.10 (también 3.12 con numpy 1.26) |
| numpy | 1.26.4 |
| gym / gym-super-mario-bros / nes-py | 0.26.2 / 7.4.0 / 8.2.1 |
| gymnasium | 0.29.1 |
| stable-baselines3 | 2.3.2 |
| torch | 2.3.1 (CPU) |
| SO de entrenamiento | Fedora 44, CPU 12 núcleos, sin GPU |

## 8. Reglas del proyecto que cumple

- **Autonomía:** el agente decide solo a partir de la imagen; no lee ni modifica la memoria
  del juego para decidir (la memoria solo se usa para calcular recompensas de entrenamiento
  y métricas).
- **Sin secuencias fijas:** la política decide cada 4 fotogramas según lo que ve; en modo
  estocástico cada intento es distinto.
- **Resultados verificables:** todas las métricas salen de ejecuciones reales
  (`results/*/episodes.csv`) y se pueden repetir con las mismas semillas.
