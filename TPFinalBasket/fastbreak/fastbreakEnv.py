import os
import sys

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# basketballEnv.py vive en enviroments/, un nivel arriba de fastbreak/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from enviroments.basketballEnv import (
    COURT_LENGTH, COURT_WIDTH, HOOP_X, HOOP_Y, MIN_SHOOT_DISTANCE,
    SHOT_SIGMOID_MIDPOINT, SHOT_SIGMOID_STEEPNESS,
    REWARD_TWO, REWARD_THREE, MISS_PENALTY, STEP_PENALTY,
    THREE_POINT_RADIUS, MAX_STEPS,
)

N_PLAYERS = 5       # 1 con la pelota (en cada instante) + 4 compañeros
N_TEAMMATES = N_PLAYERS - 1
MOVE_STEP = 0.5

# Pasar es más barato que driblear: en la vida real un pase cruza la
# cancha mucho más rápido que correr con la pelota, así que esto
# incentiva "mover la pelota" en vez de que un solo jugador dribleé
# toda la cancha — la lógica de contraataque que buscamos.
PASS_PENALTY = -0.02

# Probabilidad de que el pase llegue bien, según la distancia (mismo
# patrón que la curva de prob. de tiro / contest_factor): los pases
# cortos casi siempre llegan, los largos ("pase de globo") arriesgan
# pérdida de pelota. Esto fuerza naturalmente la cadena de pases
# intermedios en vez de un pase directo al mejor ubicado, sin importar
# la distancia.
PASS_SIGMOID_MIDPOINT = 14.0   # metros donde la prob. de éxito es ~57%
PASS_SIGMOID_STEEPNESS = 4.0
PASS_FLOOR = 0.15              # ni el pase más largo cae a 0% (a veces sale bien)
TURNOVER_PENALTY = -1.0        # se pierde la pelota: termina el episodio, sin nada
MISS_COUNT_NORM_CAP = 5.0 #a partir de este número de fallos el feature satura en 1

# Reward shaping por potencial (mismo patrón que CONTEST_SHAPING en
# basketballEnv.py Exp3): moverse para acercarse a una mejor prob. de
# tiro da señal en CADA paso, no solo cuando finalmente tira. Sin esto,
# con 5 jugadores random casi siempre hay alguien "ya bien parado" para
# pasarle/tirar, y el agente nunca aprende a reposicionarse después de
# recibir -- encuentra el atajo de elegir entre lo que ya existe.
SHOT_SHAPING_COEF = 1.0
SHOT_SHAPING_GAMMA = 0.99


class FastbreakEnv(gym.Env):
    """
    5 jugadores random en la cancha. La política controla, en cada
    paso, a quien tenga la pelota.

    Observación (17 valores):
        [mi_x, mi_y, mi_dist_al_aro, pasos_restantes, mis_tiros_fallados, 
         comp1_x, comp1_y, comp1_dist_al_aro,   <- más cercano al aro
         comp2_x, comp2_y, comp2_dist_al_aro,
         comp3_x, comp3_y, comp3_dist_al_aro,
         comp4_x, comp4_y, comp4_dist_al_aro]   <- más lejos del aro

    Acciones (9 discretas):
        0 → moverse arriba (+y)        [el que tiene la pelota driblea]
        1 → moverse abajo (-y)
        2 → moverse adelante (-x, acercarse al aro)
        3 → moverse atrás (+x, alejarse del aro)
        4 → tirar
        5 → pasarle al compañero 1° más cercano al aro
        6 → pasarle al compañero 2° más cercano al aro
        7 → pasarle al compañero 3° más cercano al aro
        8 → pasarle al compañero 4° más cercano al aro (el más lejos)

    Rewards: mismos que basketballEnv.py (REWARD_TWO/THREE, MISS_PENALTY,
    STEP_PENALTY), más PASS_PENALTY en cada pase.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(4 + 1 + N_TEAMMATES)

        low = np.array([0.0, 0.0, 0.0, 0.0, 0.0] + [0.0, 0.0, 0.0] * N_TEAMMATES, dtype=np.float32)
        high = np.array(
            [COURT_LENGTH, COURT_WIDTH, 32.0, 1.0, 1.0] + [COURT_LENGTH, COURT_WIDTH, 32.0] * N_TEAMMATES,
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.positions = None    # (N_PLAYERS, 2) -- posición actual de cada jugador
        self.handler_idx = None  # quién tiene la pelota ahora
        self.steps_taken = None
        self.shots_missed = None #(N_PLAYERS, ) --> tiros fallados por cada jugador en este episodio

    # ---------- helpers ----------

    def _dist_to_hoop(self, idx):
        x, y = self.positions[idx]
        return float(np.sqrt((x - HOOP_X) ** 2 + (y - HOOP_Y) ** 2))

    def _teammate_order(self):
        """Índices de los N_TEAMMATES compañeros (todos menos el handler), ordenados por dist. al aro ascendente."""
        others = [i for i in range(N_PLAYERS) if i != self.handler_idx]
        others.sort(key=self._dist_to_hoop)
        return others

    def _is_three_point(self, idx):
        return self._dist_to_hoop(idx) > THREE_POINT_RADIUS

    def _shot_probability(self, idx):
        d = self._dist_to_hoop(idx)
        z = (d - SHOT_SIGMOID_MIDPOINT) / SHOT_SIGMOID_STEEPNESS
        return float(1.0 / (1.0 + np.exp(z)))

    def _pass_success_probability(self, from_idx, to_idx):
        """Prob. de que el pase llegue bien, según la distancia entre pasador y receptor."""
        x0, y0 = self.positions[from_idx]
        x1, y1 = self.positions[to_idx]
        d = float(np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2))
        z = (PASS_SIGMOID_MIDPOINT - d) / PASS_SIGMOID_STEEPNESS
        sig = 1.0 / (1.0 + np.exp(-z))
        return float(PASS_FLOOR + (1.0 - PASS_FLOOR) * sig)

    def _get_obs(self):
        hx, hy = self.positions[self.handler_idx]
        dist_h = self._dist_to_hoop(self.handler_idx)
        steps_remaining = (MAX_STEPS - self.steps_taken) / MAX_STEPS
        misses_norm = min(self.shots_missed[self.handler_idx]/ MISS_COUNT_NORM_CAP, 1.0)

        obs = [hx, hy, dist_h, steps_remaining, misses_norm]
        for i in self._teammate_order():
            x, y = self.positions[i]
            obs += [x, y, self._dist_to_hoop(i)]
        return np.array(obs, dtype=np.float32)

    # ---------- API de gymnasium ----------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        margin = 1.0
        positions = []
        for _ in range(N_PLAYERS):
            while True:
                x = float(self.np_random.uniform(margin, COURT_LENGTH - margin))
                y = float(self.np_random.uniform(margin, COURT_WIDTH - margin))
                if np.sqrt((x - HOOP_X) ** 2 + (y - HOOP_Y) ** 2) >= MIN_SHOOT_DISTANCE:
                    break
            positions.append([x, y])
        self.positions = np.array(positions, dtype=np.float32)

        self.handler_idx = int(self.np_random.integers(0, N_PLAYERS))
        self.shots_missed = np.zeros(N_PLAYERS, dtype=np.int32)
        self.steps_taken = 0

        return self._get_obs(), {}

    def step(self, action):
        action = int(action)
        assert self.action_space.contains(action), f"Acción inválida: {action}"

        self.steps_taken += 1
        reward = 0.0
        terminated = False
        truncated = False
        info = {"shot_taken": False, "pass_taken": False}

        if action in (0, 1, 2, 3):
            prob_antes = self._shot_probability(self.handler_idx)

            x, y = self.positions[self.handler_idx]
            if action == 0:
                y += MOVE_STEP
            elif action == 1:
                y -= MOVE_STEP
            elif action == 2:
                x -= MOVE_STEP
            else:
                x += MOVE_STEP

            if x < 0.0 or x > COURT_LENGTH or y < 0.0 or y > COURT_WIDTH:
                reward = -1.0
                x = float(np.clip(x, 0.0, COURT_LENGTH))
                y = float(np.clip(y, 0.0, COURT_WIDTH))
                self.positions[self.handler_idx] = [x, y]
            else:
                self.positions[self.handler_idx] = [x, y]
                prob_despues = self._shot_probability(self.handler_idx)
                reward = STEP_PENALTY + SHOT_SHAPING_COEF * (SHOT_SHAPING_GAMMA * prob_despues - prob_antes)
            self.positions[self.handler_idx] = [x, y]

        elif action == 4:  # tirar
            prob = self._shot_probability(self.handler_idx)
            scored = self.np_random.random() < prob
            info["shot_taken"] = True
            info["shooter_idx"] = self.handler_idx
            info["dist_to_hoop"] = self._dist_to_hoop(self.handler_idx)
            info["is_three_point"] = self._is_three_point(self.handler_idx)
            if scored:
                reward = REWARD_THREE if info["is_three_point"] else REWARD_TWO
                terminated = True
            else:
                reward = MISS_PENALTY
                self.shots_missed[self.handler_idx] += 1

        else:  # 5..8: pase al compañero ranqueado (action-5)-ésimo más cercano al aro
            rank = action - 5
            order = self._teammate_order()
            receiver_idx = order[rank]
            info["pass_taken"] = True
            info["pass_rank"] = rank
            info["passer_idx"] = self.handler_idx
            info["receiver_idx"] = receiver_idx

            prob_antes = self._shot_probability(self.handler_idx)
            prob_exito = self._pass_success_probability(self.handler_idx, receiver_idx)
            info["pass_distance"] = float(np.sqrt(
                (self.positions[receiver_idx][0] - self.positions[self.handler_idx][0]) ** 2
                + (self.positions[receiver_idx][1] - self.positions[self.handler_idx][1]) ** 2
            ))
            info["pass_success_prob"] = prob_exito

            if self.np_random.random() < prob_exito:
                info["turnover"] = False
                self.handler_idx = receiver_idx
                prob_despues = self._shot_probability(self.handler_idx)
                reward = PASS_PENALTY + SHOT_SHAPING_COEF * (SHOT_SHAPING_GAMMA * prob_despues - prob_antes)
            else:
                info["turnover"] = True
                reward = TURNOVER_PENALTY
                truncated = True  # se pierde la pelota -- termina el episodio (no es un tiro anotado)

        if self.steps_taken >= MAX_STEPS:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            hx, hy = self.positions[self.handler_idx]
            print(
                f"Paso {self.steps_taken:>3} | pelota: jugador {self.handler_idx} "
                f"en ({hx:5.1f},{hy:5.1f}) dist_aro={self._dist_to_hoop(self.handler_idx):5.2f}m"
            )