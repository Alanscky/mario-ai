"""
Entorno de Super Mario Bros. 1-1 para el proyecto.

Problema que resuelve este archivo:
  - `gym-super-mario-bros` usa la librería vieja `gym` (API de 2021).
  - `stable-baselines3` (SB3) usa la librería nueva `gymnasium`.
  Aquí creamos el juego "crudo" y lo envolvemos en un `gymnasium.Env`
  para que SB3 lo acepte, sin depender de los wrappers de `gym`.

Capas (de adentro hacia afuera):
  MarioGymnasium      -> juego crudo, 1 paso = 1 fotograma, acciones discretas
  SkipFrame           -> repite la acción `skip` fotogramas (1 paso = 4 frames)
  Preprocess          -> RGB 240x256 -> gris 84x84 (misma función que usa Agent)
  ShapeReward         -> (opcional) bonificación por bandera / castigo por morir
  FrameLimit          -> corta el episodio al llegar al límite de fotogramas
El apilado de 4 frames se hace afuera con VecFrameStack (en train.py).
"""
from __future__ import annotations

import warnings

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .preprocessing import preprocess_frame

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Posición X aproximada del asta de la bandera en el 1-1 (para normalizar progreso).
# Ajustar si el anexo técnico del profe define otro valor.
FLAG_X_1_1 = 3161

# Bits del control de NES (igual que nes_py.JoypadSpace)
_BUTTONS = {
    "right": 0b10000000, "left": 0b01000000, "down": 0b00100000, "up": 0b00010000,
    "start": 0b00001000, "select": 0b00000100, "B": 0b00000010, "A": 0b00000001,
    "NOOP": 0b00000000,
}


def get_action_set(name: str) -> list[list[str]]:
    """Devuelve la lista de combinaciones de botones de un conjunto de acciones."""
    from gym_super_mario_bros import actions

    sets = {
        "RIGHT_ONLY": actions.RIGHT_ONLY,              # 5 acciones
        "SIMPLE_MOVEMENT": actions.SIMPLE_MOVEMENT,    # 7 acciones
        "COMPLEX_MOVEMENT": actions.COMPLEX_MOVEMENT,  # 12 acciones
    }
    if name not in sets:
        raise ValueError(f"Conjunto de acciones desconocido: {name}. Opciones: {list(sets)}")
    return sets[name]


def buttons_to_byte(combo: list[str]) -> int:
    value = 0
    for b in combo:
        value |= _BUTTONS[b]
    return value


def make_raw_mario(world: int = 1, stage: int = 1):
    """Juego crudo (API vieja de gym): reset() -> obs, step() -> (obs, r, done, info)."""
    from gym_super_mario_bros import SuperMarioBrosEnv

    # target=(1,1) => "single stage": el episodio termina al morir o al tocar la bandera
    return SuperMarioBrosEnv(rom_mode="vanilla", target=(world, stage))


class MarioGymnasium(gym.Env):
    """Adaptador del juego crudo a gymnasium. 1 paso = 1 fotograma."""

    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(self, action_set: str = "SIMPLE_MOVEMENT", render_mode: str | None = None,
                 tally_on_flag: bool = False):
        """
        tally_on_flag: al tocar la bandera, deja correr el juego unos segundos más
        (sin que el agente actúe) para leer el PUNTAJE FINAL: el juego suma ahí los
        puntos del asta (100 a 5,000 según la altura) y el tiempo sobrante x 50.
        Lo agrega a info: final_score, flag_points, fireworks, time_bonus.
        """
        super().__init__()
        self.tally_on_flag = tally_on_flag
        self.tally_frames = []          # imágenes del conteo final (para el video)
        self.show_tally = False         # True: muestra el conteo en la ventana a 60 fps
        self.full_tally = False         # True: no se salta la caminata ni el conteo (para videos)
        self._env = make_raw_mario()
        self.action_names = get_action_set(action_set)
        self._action_bytes = [buttons_to_byte(c) for c in self.action_names]
        self.action_space = spaces.Discrete(len(self._action_bytes))
        self.observation_space = spaces.Box(0, 255, (240, 256, 3), dtype=np.uint8)
        self.render_mode = render_mode
        self._last_obs = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self._env.reset()
        self._last_obs = obs
        return obs, {}

    def step(self, action):
        obs, reward, done, info = self._env.step(self._action_bytes[int(action)])
        self._last_obs = obs
        if done and info.get("flag_get") and self.tally_on_flag:
            info.update(self._tally_after_flag(info))
        # En 1-1 "done" siempre es por un evento del juego (morir o bandera) -> terminated
        return obs, float(reward), bool(done), False, info

    def _tally_after_flag(self, info: dict) -> dict:
        """Avanza el emulador con NOOP hasta que el juego termina de sumar los puntos.
        El agente ya no controla a Mario en este punto (baja solo por el asta)."""
        import time as _time
        start, best, quiet = info["score"], info["score"], 0
        self.tally_frames = []
        # La librería normalmente se salta (avanza sin mostrar) la caminata al castillo
        # y el conteo del reloj. Aquí los dejamos correr normal para poder verlos.
        raw = self._env
        saved = raw._skip_change_area, raw._skip_occupied_states
        if self.full_tally or self.show_tally:
            raw._skip_change_area = raw._skip_occupied_states = lambda: None
        for f in range(900):
            self._env.done = False            # nes-py no deja avanzar un episodio terminado
            screen, _, _, i = self._env.step(0)
            self.tally_frames.append(screen.copy())
            if self.show_tally and self.render_mode == "human":
                self._env.render(mode="human")
                _time.sleep(1 / 60)
            if i["score"] > best:
                best, quiet = i["score"], 0
            else:
                quiet += 1
            if i["stage"] != info["stage"] or (f > 150 and quiet > 90):
                break
        raw._skip_change_area, raw._skip_occupied_states = saved
        self._env.done = True
        time_bonus = info["time"] * 50
        # Fuegos artificiales: si el último dígito del reloj al tocar el asta es 1, 3 o 6,
        # salen 1, 3 o 6 fuegos de 500 puntos cada uno.
        fireworks = {1: 1, 3: 3, 6: 6}.get(info["time"] % 10, 0) * 500
        return {"final_score": int(best), "time_bonus": int(time_bonus),
                "fireworks": int(fireworks),
                "flag_points": int(best - start - time_bonus - fireworks)}

    def render(self):
        if self.render_mode == "human":
            return self._env.render(mode="human")
        return self._last_obs

    def close(self):
        self._env.close()


class SkipFrame(gym.Wrapper):
    """Repite la misma acción `skip` fotogramas y suma la recompensa.
    Lleva la cuenta total de fotogramas en info['frames']."""

    def __init__(self, env, skip: int = 4):
        super().__init__(env)
        self.skip = skip
        self.frames = 0

    def reset(self, **kwargs):
        self.frames = 0
        obs, info = self.env.reset(**kwargs)
        info["frames"] = 0
        return obs, info

    def step(self, action):
        total = 0.0
        for _ in range(self.skip):
            obs, r, terminated, truncated, info = self.env.step(action)
            self.frames += 1
            total += r
            if terminated or truncated:
                break
        info["frames"] = self.frames
        return obs, total, terminated, truncated, info


class Preprocess(gym.ObservationWrapper):
    """RGB (240,256,3) -> gris (84,84,1) usando la MISMA función que el Agent."""

    def __init__(self, env, size: int = 84):
        super().__init__(env)
        self.size = size
        self.observation_space = spaces.Box(0, 255, (size, size, 1), dtype=np.uint8)

    def observation(self, obs):
        return preprocess_frame(obs, self.size)


class ShapeReward(gym.Wrapper):
    """Modificaciones a la recompensa (configuración B).

    La recompensa original del entorno por fotograma es:
        v (avance en X) + c (castigo por reloj) + d (-15 al morir), recortada a [-15, 15]
    Aquí se puede:
        - multiplicar todo por `scale`
        - sumar `flag_bonus` al tocar la bandera
        - sumar `death_penalty` (negativo) al morir
        - sumar `score_weight` x (puntos ganados en el marcador del juego en este paso)
          (enemigos aplastados, monedas, bloques, altura en el asta de la bandera)
    """

    def __init__(self, env, scale: float = 1.0, flag_bonus: float = 0.0, death_penalty: float = 0.0,
                 score_weight: float = 0.0, final_tally: bool = False,
                 coin_bonus: float = 0.0, powerup_bonus: float = 0.0, level_score_bonus: float = 0.0):
        super().__init__(env)
        self.scale = scale
        self.flag_bonus = flag_bonus
        self.death_penalty = death_penalty
        self.score_weight = score_weight
        self.final_tally = final_tally   # sumar también los puntos del asta y del tiempo sobrante
        self.coin_bonus = coin_bonus         # extra por cada moneda (bloques "?" y monedas sueltas)
        self.powerup_bonus = powerup_bonus   # extra al pasar de Mario chico a grande/fuego
        # extra por los puntos ganados DURANTE el nivel (enemigos, bloques, ladrillos,
        # monedas, champiñón); no incluye el conteo final de asta, fuegos y tiempo
        self.level_score_bonus = level_score_bonus
        self._last_score = 0
        self._last_coins = 0
        self._last_status = "small"

    def reset(self, **kwargs):
        self._last_score = 0
        self._last_coins = 0
        self._last_status = "small"
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        score = info.get("score", 0)
        gained = max(score - self._last_score, 0)
        if self.score_weight:
            r += self.score_weight * gained
        if self.level_score_bonus:
            r += self.level_score_bonus * gained
        self._last_score = score
        coins, status = info.get("coins", 0), info.get("status", "small")
        if self.coin_bonus and coins > self._last_coins:
            r += self.coin_bonus * (coins - self._last_coins)
        if self.powerup_bonus and self._last_status == "small" and status != "small":
            r += self.powerup_bonus
        self._last_coins, self._last_status = coins, status
        if terminated:
            if info.get("flag_get", False):
                r += self.flag_bonus
                if self.final_tally and "final_score" in info:
                    r += self.score_weight * (info["final_score"] - score)
            else:
                r += self.death_penalty
        return obs, r * self.scale, terminated, truncated, info


class FrameLimit(gym.Wrapper):
    """Trunca el episodio si se rebasa el límite de fotogramas (como hará la competencia)."""

    def __init__(self, env, max_frames: int):
        super().__init__(env)
        self.max_frames = max_frames

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        if info.get("frames", 0) >= self.max_frames and not terminated:
            truncated = True
        return obs, r, terminated, truncated, info


def make_train_env(cfg: dict, render_mode: str | None = None) -> gym.Env:
    """Construye el entorno completo de entrenamiento a partir de la configuración."""
    r = cfg.get("reward", {})
    env = MarioGymnasium(cfg["action_set"], render_mode=render_mode,
                         tally_on_flag=r.get("final_tally", False))
    env = SkipFrame(env, cfg["frame_skip"])
    env = Preprocess(env, cfg["frame_size"])
    env = ShapeReward(env, r.get("scale", 1.0), r.get("flag_bonus", 0.0), r.get("death_penalty", 0.0),
                      r.get("score_weight", 0.0), r.get("final_tally", False),
                      r.get("coin_bonus", 0.0), r.get("powerup_bonus", 0.0),
                      r.get("level_score_bonus", 0.0))
    env = FrameLimit(env, cfg["max_frames"])
    return env
