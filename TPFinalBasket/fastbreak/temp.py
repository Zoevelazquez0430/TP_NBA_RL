import numpy as np
from enviroments.basketballEnv import (
    HOOP_X, HOOP_Y, SHOT_SIGMOID_MIDPOINT, SHOT_SIGMOID_STEEPNESS,
    THREE_POINT_RADIUS, REWARD_TWO, REWARD_THREE,
)

def dist_to_hoop(x, y):
    return np.sqrt((x - HOOP_X) ** 2 + (y - HOOP_Y) ** 2)

def shot_prob(x, y):
    d = dist_to_hoop(x, y)
    z = (d - SHOT_SIGMOID_MIDPOINT) / SHOT_SIGMOID_STEEPNESS
    return 1.0 / (1.0 + np.exp(z))

def expected_value(x, y):
    d = dist_to_hoop(x, y)
    p = shot_prob(x, y)
    reward = REWARD_THREE if d > THREE_POINT_RADIUS else REWARD_TWO
    return p, p * reward

# Reemplazá con las posiciones reales del momento exacto
handler_x, handler_y = ...   # antes de moverse
teammate_x, teammate_y = ...

p_h, ev_h = expected_value(handler_x, handler_y)
p_t, ev_t = expected_value(teammate_x, teammate_y)

print(f"Handler:    dist={dist_to_hoop(handler_x, handler_y):.2f}m  prob={p_h:.2%}  EV_tiro_directo={ev_h:.2f}")
print(f"Compañero:  dist={dist_to_hoop(teammate_x, teammate_y):.2f}m  prob={p_t:.2%}  EV_tiro={ev_t:.2f}")