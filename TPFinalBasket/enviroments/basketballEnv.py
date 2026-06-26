import numpy as np
import gymnasium as gym
from gymnasium import spaces

#las distancias están en metros

COURT_LENGTH = 28.0   #(eje x)
COURT_WIDTH  = 15.0   #(eje y)

HOOP_X = 1.2
HOOP_Y = COURT_WIDTH / 2

#pongo pos inicial fija para probar que ande, desp cuando ande bien hacemos que sea random 
PLAYER_START_X = 24.0
PLAYER_START_Y = COURT_WIDTH / 2

MAX_STEPS = 100

# Distancia mínima al aro para que el tiro cuente como intento válido
# (evita que tire desde mitad de cancha y entre siempre por suerte)
MIN_SHOOT_DISTANCE = 0.5

# Radio de la línea de 3 puntos (NBA: 6.75 m desde el aro)
THREE_POINT_RADIUS = 6.75

# Curva de probabilidad de tiro (sigmoide)
SHOT_SIGMOID_MIDPOINT  = 5.5   # distancia (m) donde la prob es 50%
SHOT_SIGMOID_STEEPNESS = 2.0   # qué tan abrupta es la caída

# Experimento 3: defensor estático
# Aparece en un anillo alrededor del aro (ángulo random "de cara" a la
# cancha, radio random), independiente de dónde arrancó el jugador. Así
# el defensor siempre cae en la zona donde realmente se tira, en vez de
# quedar anclado a un punto de partida que el jugador después abandona.
DEFENDER_RING_MIN_RADIUS = 5.0    # metros desde el aro
DEFENDER_RING_MAX_RADIUS = 10.5   # cubre la franja donde el agente tira (~6-10m)
DEFENDER_ANGLE_NOISE = np.radians(25)  # +/- grados de ruido respecto al ángulo del jugador
DEFENDER_TYPICAL_SHOT_RADIUS = 7.5  # para estimar el ángulo "real" de tiro, no el de arranque

# Currículum de entrenamiento (curriculum_close_defender=True, ver
# constructor): fuerza que el jugador arranque pegado al defensor con
# esta probabilidad, en vez de depender de que pase "solo" ~4% de las
# veces por azar. Solo se usa para entrenar — la evaluación real sigue
# usando la distribución natural (curriculum_close_defender=False).
PROB_FORCE_CLOSE_SPAWN = 0.5
CLOSE_SPAWN_MAX_RADIUS = 2.5   # metros, qué tan "pegado" al defensor

# Curva de "contest" (cuánto reduce el defensor la prob. de encestar).
# Mismo estilo sigmoideo que SHOT_SIGMOID, pero nunca llega a 0:
# incluso con el defensor encima, conserva CONTEST_FLOOR de la prob. base.
CONTEST_SIGMOID_MIDPOINT  = 2.5   # distancia (m) al defensor con contest "a medio camino"
CONTEST_SIGMOID_STEEPNESS = 0.5
CONTEST_FLOOR             = 0.10

# Reward shaping basado en potencial (Ng et al. 1999): el agente recibe
# una recompensa chica en CADA paso de movimiento por acercarse/alejarse
# del defensor, usando contest_factor como función de potencial. Esto NO
# cambia la política óptima (matemáticamente probado para shaping basado
# en potencial) — solo le da señal de aprendizaje más densa, en vez de
# que el único feedback sobre el defensor llegue recién en el tiro final.
CONTEST_SHAPING_COEF = 1.0
CONTEST_SHAPING_GAMMA = 0.99   # debe ser igual (o muy cercano) al gamma de PPO en train.py

# Rewards
REWARD_THREE  = 4.25   # antes 3.0 -- ahora el triple vale más para incentivar acercarse a la línea
REWARD_TWO    = 1.4   # antes 1.0 -- ahora el doble vale menos para incentivar más los tiros de 3 y el movimiento
MISS_PENALTY  = -0.1   # antes -0.1 -- ahora penaliza más fallar un tiro
STEP_PENALTY  = -0.05  # antes -0.1 -- bajamos la penalidad de tiempo

class BasketballEnv(gym.Env):
    """
    Environment 2D continuo de básquet. Por defecto, un solo jugador sin
    defensa (Experimento 1). Con random_start=True spawnea en cualquier
    punto de la cancha (Experimento 2). Con static_defender=True agrega un
    defensor que aparece fijo durante todo el episodio en un anillo
    alrededor del aro (radio ~5-10m, ángulo de cara a la cancha),
    independiente de dónde arrancó el jugador, y reduce la prob. de
    encestar cuanto más cerca está (Experimento 3).

    Observación:
        Sin defensor (4 valores): x, y, dist. al aro, pasos restantes
        Con defensor (7 valores): + defensor_x, defensor_y, dist. al defensor

    Acciones (5 acciones discretas):
        0 → moverse arriba (+y)
        1 → moverse abajo (-y)
        2 → moverse adelante (-x, acercarse al aro)
        3 → moverse atrás (+x, alejarse del aro)
        4 → tirar al aro

    Rewards:
        +4.25 si el tiro entra desde zona de 3 puntos
        +1.4 si el tiro entra desde zona de 2 puntos
        -0.1 si el tiro sale errado
        -0.05 por cada paso sin anotar (penalidad de tiempo)
        -1 si el jugador sale de los límites de la cancha
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None, random_start=False, static_defender=False, curriculum_close_defender=False):
        super().__init__()

        self.render_mode = render_mode
        self.random_start = random_start  # Experimento 2: spawn random en toda la cancha
        self.static_defender = static_defender  # Experimento 3: defensor fijo durante el episodio
        self.curriculum_close_defender = curriculum_close_defender  # solo para entrenar: fuerza más práctica del caso difícil
        self.action_space = spaces.Discrete(5)

        # Espacio de observaciones:
        #   sin defensor (4):     [x, y, dist_al_aro, pasos_restantes]
        #   con defensor (7):     [x, y, dist_al_aro, pasos_restantes, defensor_x, defensor_y, dist_al_defensor]
        if self.static_defender:
            low = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            high = np.array([COURT_LENGTH, COURT_WIDTH, 32.0, 1.0,
                              COURT_LENGTH, COURT_WIDTH, 32.0], dtype=np.float32)
        else:
            low = np.array([0.0,  0.0,  0.0,  0.0], dtype=np.float32)
            high = np.array([COURT_LENGTH, COURT_WIDTH, 32.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Variables de estado interno (se inicializan en reset)
        self.player_x = None
        self.player_y = None
        self.defender_x = None
        self.defender_y = None
        self.steps_taken = None

        # Tamaño del paso de movimiento en metros
        self.move_step = 0.5

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        force_close_spawn = (
            self.static_defender
            and self.curriculum_close_defender
            and self.np_random.random() < PROB_FORCE_CLOSE_SPAWN
        )

        if force_close_spawn:
            # Currículum (solo entrenamiento, ver curriculum_close_defender):
            # primero ubico al defensor en su anillo de siempre, y fuerzo
            # al jugador a arrancar pegado a él, para practicar mucho más
            # seguido la situación que naturalmente solo aparece ~4% de
            # las veces.
            radius = float(self.np_random.uniform(DEFENDER_RING_MIN_RADIUS, DEFENDER_RING_MAX_RADIUS))
            angle = float(self.np_random.uniform(-np.pi / 2, np.pi / 2))
            self.defender_x = float(np.clip(HOOP_X + radius * np.cos(angle), 0.0, COURT_LENGTH))
            self.defender_y = float(np.clip(HOOP_Y + radius * np.sin(angle), 0.0, COURT_WIDTH))

            close_radius = float(self.np_random.uniform(0.5, CLOSE_SPAWN_MAX_RADIUS))
            close_angle = float(self.np_random.uniform(0.0, 2 * np.pi))
            self.player_x = float(np.clip(self.defender_x + close_radius * np.cos(close_angle), 0.0, COURT_LENGTH))
            self.player_y = float(np.clip(self.defender_y + close_radius * np.sin(close_angle), 0.0, COURT_WIDTH))

        else:
            # Primero el jugador (como antes: random en toda la cancha
            # para Exp2/3, o posición fija para Exp1).
            if self.random_start:
                margin = 1.0
                while True:
                    x = float(self.np_random.uniform(margin, COURT_LENGTH - margin))
                    y = float(self.np_random.uniform(margin, COURT_WIDTH - margin))
                    if np.sqrt((x - HOOP_X) ** 2 + (y - HOOP_Y) ** 2) >= MIN_SHOOT_DISTANCE:
                        break
                self.player_x = x
                self.player_y = y
            else:
                self.player_x = float(PLAYER_START_X)
                self.player_y = float(PLAYER_START_Y)

            if self.static_defender:
                # El defensor cae del mismo lado que el jugador respecto
                # al aro (ángulo del jugador + ruido), para que se vea
                # "entre" los dos. El radio NO depende de la distancia
                # real del jugador — sigue siendo random dentro de la
                # franja donde se tira (5-10.5m), que es lo que garantiza
                # que el defensor importe aunque el jugador se reposicione
                # antes de tirar.
                # OJO: NO uso el ángulo real del jugador (arctan2(dy, dx) con
                # su dx actual) porque se distorsiona mucho según a qué
                # distancia esté parado -- el mismo offset lateral (dy)
                # representa un ángulo chico si está lejos y uno grande si
                # está cerca. En cambio, estimo el ángulo "como si ya
                # estuviera a la distancia típica de tiro", usando solo su
                # offset lateral -- así predice mucho mejor dónde va a
                # terminar tirando, sin importar de dónde arrancó.
                theta_player = float(np.arctan2(self.player_y - HOOP_Y, DEFENDER_TYPICAL_SHOT_RADIUS))
                noise = float(self.np_random.uniform(-DEFENDER_ANGLE_NOISE, DEFENDER_ANGLE_NOISE))
                angle = float(np.clip(theta_player + noise, -np.pi / 2, np.pi / 2))
                radius = float(self.np_random.uniform(DEFENDER_RING_MIN_RADIUS, DEFENDER_RING_MAX_RADIUS))
                self.defender_x = float(np.clip(HOOP_X + radius * np.cos(angle), 0.0, COURT_LENGTH))
                self.defender_y = float(np.clip(HOOP_Y + radius * np.sin(angle), 0.0, COURT_WIDTH))
            else:
                self.defender_x = None
                self.defender_y = None

        self.steps_taken = 0

        observation = self._get_obs()
        info = {}

        return observation, info

    def _get_obs(self):
        """Construye el vector de observación a partir del estado actual."""
        dist_to_hoop = self._distance_to_hoop()
        steps_remaining = (MAX_STEPS - self.steps_taken) / MAX_STEPS  # normalizado 0-1

        obs = [self.player_x, self.player_y, dist_to_hoop, steps_remaining]
        if self.static_defender:
            obs += [self.defender_x, self.defender_y, self._distance_to_defender()]
        return np.array(obs, dtype=np.float32)

    def _distance_to_hoop(self):
        """Distancia euclidiana entre el jugador y el aro."""
        return float(np.sqrt((self.player_x - HOOP_X) ** 2 + (self.player_y - HOOP_Y) ** 2))

    def _distance_to_defender(self):
        """Distancia euclidiana entre el jugador y el defensor (Experimento 3)."""
        if not self.static_defender:
            return None
        return float(np.sqrt((self.player_x - self.defender_x) ** 2 + (self.player_y - self.defender_y) ** 2))

    def _is_three_point(self):
        """True si el jugador está más allá de la línea de 3 puntos"""
        return self._distance_to_hoop() > THREE_POINT_RADIUS

    def _contest_factor(self):
        """
        Factor multiplicativo (0-1] sobre la prob. de encestar, según qué
        tan cerca está el defensor. 1.0 = sin efecto (defensor lejos o no
        existe). Nunca llega a 0: incluso con el defensor encima, el tiro
        conserva CONTEST_FLOOR de su probabilidad base — un defensor
        estático dificulta el tiro, no lo garantiza bloqueado.
        """
        if not self.static_defender:
            return 1.0
        d = self._distance_to_defender()
        z = (d - CONTEST_SIGMOID_MIDPOINT) / CONTEST_SIGMOID_STEEPNESS
        sig = 1.0 / (1.0 + np.exp(-z))
        return float(CONTEST_FLOOR + (1.0 - CONTEST_FLOOR) * sig)

    def _shot_probability(self):
        """
        Probabilidad de que el tiro entre. Combina dos sigmoideas
        independientes: una por distancia al aro (siempre) y otra por
        contest del defensor (solo si static_defender=True).
        """
        dist = self._distance_to_hoop()
        z = (dist - SHOT_SIGMOID_MIDPOINT) / SHOT_SIGMOID_STEEPNESS
        prob = 1.0 / (1.0 + np.exp(z))
        prob *= self._contest_factor()
        return float(prob)

    def _is_out_of_bounds(self):
        """True si el jugador está fuera de la cancha"""
        return (self.player_x < 0 or self.player_x > COURT_LENGTH or self.player_y < 0 or self.player_y > COURT_WIDTH)

    def step(self, action):
        """Ejecuta la acción y actualiza el estado del entorno."""
        assert self.action_space.contains(action), f"Acción inválida: {action}"

        self.steps_taken += 1
        reward = 0.0
        terminated = False # el jugador anotó
        truncated = False # terminó por límite de pasos

        # Potencial ANTES de moverse (para el shaping de contest más abajo)
        contest_before = self._contest_factor() if self.static_defender else None

        if action == 0:   # arriba
            self.player_y += self.move_step
        elif action == 1: # abajo
            self.player_y -= self.move_step
        elif action == 2: # adelante (acercarse al aro)
            self.player_x -= self.move_step
        elif action == 3: # atrás (alejarse del aro)
            self.player_x += self.move_step

        #penalidad si se sle de la cancha. Si se va, lo metemos en el borde para q no desaparezca
        if self._is_out_of_bounds():
            reward = -1.0
            self.player_x = np.clip(self.player_x, 0.0, COURT_LENGTH)
            self.player_y = np.clip(self.player_y, 0.0, COURT_WIDTH)

        #tirar al aro
        elif action == 4:
            prob = self._shot_probability()
            scored = self.np_random.random() < prob

            if scored:
                reward = REWARD_THREE if self._is_three_point() else REWARD_TWO
                terminated = True
            else:
                reward = MISS_PENALTY # falló, puede seguir moviéndose

        #penalidad de tiempo en cualquier step que no anote
        else:
            reward = STEP_PENALTY
            # Shaping de contest: solo aplica a movimiento real (no a OOB
            # ni al tiro, que no cambian la posición del jugador).
            if self.static_defender:
                contest_after = self._contest_factor()
                reward += CONTEST_SHAPING_COEF * (CONTEST_SHAPING_GAMMA * contest_after - contest_before)

        if self.steps_taken >= MAX_STEPS:
            truncated = True

        observation = self._get_obs()
        info = {
            "dist_to_hoop": self._distance_to_hoop(),
            "shot_taken": action == 4,
            "is_three_point": self._is_three_point(),
        } #nos sirve para debuggear
        if self.static_defender:
            info["dist_to_defender"] = self._distance_to_defender()
            info["contest_factor"] = self._contest_factor()

        return observation, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            dist = self._distance_to_hoop()
            zone = "3pts" if self._is_three_point() else "2pts"
            prob = self._shot_probability()
            linea = (
                f"Paso {self.steps_taken:>3} | "
                f"Jugador: ({self.player_x:5.1f}, {self.player_y:5.1f}) | "
                f"Dist al aro: {dist:5.2f}m | "
                f"Zona: {zone} | "
                f"Prob tiro: {prob:.2f}"
            )
            if self.static_defender:
                d_def = self._distance_to_defender()
                linea += f" | Defensor: ({self.defender_x:4.1f}, {self.defender_y:4.1f}) | Dist defensor: {d_def:4.2f}m"
            print(linea)


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    print("=" * 60)
    print("PASO 1: Gymnasium check_env")
    print("=" * 60)
    env = BasketballEnv(render_mode="human")
    check_env(env, warn=True)
    print("check_env pasó sin errores ✓\n")

    print("=" * 60)
    print("PASO 2: Episodio con acciones random")
    print("=" * 60)
    ACTION_NAME = {0: "arriba", 1: "abajo", 2: "adelante", 3: "atrás", 4: "tiro"}

    obs, info = env.reset(seed=42)
    env.action_space.seed(42)
    env.render()

    total_reward = 0.0
    cant_shots = 0
    scored = 0

    terminated = truncated = False
    while not (terminated or truncated):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        if info["shot_taken"]:
            cant_shots += 1
            if terminated:
                scored += 1

        print(f"  Acción: {ACTION_NAME[action]:<8} | Reward: {reward:+.1f}", end="")
        if info["shot_taken"]:
            print(f"  ← TIRO {'Anotó ✓' if terminated else 'falló  ✗'}", end="")
        print()
        env.render()

    print()
    print("=" * 60)
    print("RESUMEN DEL EPISODIO")
    print("=" * 60)
    print(f"Reward total : {total_reward:.2f}")
    print(f"Pasos tomados : {env.steps_taken}")
    print(f"Tiros intentados : {cant_shots}")
    print(f"Tiros anotados : {scored}")
    razon = f"{scored}/{cant_shots}" if cant_shots > 0 else "0/0"
    print(f"  Porcentaje tiro : {razon}")
    if not scored:
        print("  → El agente random no anotó (esperado ✓)")
    env.close()