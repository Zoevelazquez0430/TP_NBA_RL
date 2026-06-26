"""
reward_tuning.py
=================

Herramienta para elegir REWARD_TWO / REWARD_THREE / MISS_PENALTY de forma
que la policy óptima sea tirar lo más cerca posible (pero por detrás) de
la línea de 3 puntos, en vez de colarse a tirar de 2 desde abajo del aro.

------------------------------------------------------------------------
LA IDEA (para explicar en la entrega)
------------------------------------------------------------------------
El agente, al converger, va a tirar desde la distancia que maximice el
VALOR ESPERADO (EV) del tiro, no la que tenga mayor probabilidad de
acierto. El EV de tirar desde una distancia `d` es:

    EV(d) = prob(d) * R(d) + (1 - prob(d)) * MISS_PENALTY

donde:
    - prob(d) es la sigmoide de BasketballEnv (depende de SHOT_SIGMOID_*)
    - R(d) es REWARD_TWO si d está dentro de la línea, REWARD_THREE si
      está afuera
    - MISS_PENALTY ya viene con signo negativo

Como prob(d) es decreciente en d, dentro de la zona de 2 el mejor punto
SIEMPRE es pararse lo más cerca posible del aro (ahí EV_2 es máximo).
Dentro de la zona de 3, como R(d) es constante, EV_3 también es
decreciente en d, así que el mejor punto SIEMPRE es pararse lo más cerca
posible de la línea (sin pisarla).

Entonces la pregunta que hay que responder con los rewards no es
"¿el triple vale más que el doble?" sino:

    ¿el mejor triple posible le gana al mejor doble posible?

    EV_3(d = línea + epsilon)  >  EV_2(d = distancia mínima de tiro)

Este script barre una grilla de combinaciones de (REWARD_TWO,
REWARD_THREE, MISS_PENALTY), calcula ambos lados de esa desigualdad para
cada una, y devuelve las combinaciones que cumplen la condición,
ordenadas por margen (qué tan claramente le conviene al agente tirar de
3 en vez de 2).

Uso:
    python3 reward_tuning.py
"""

import numpy as np
import itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Constantes del entorno que NO estamos optimizando (vienen de
# BasketballEnv, las dejamos fijas para que el análisis sea
# consistente con el environment real)
# ------------------------------------------------------------------
THREE_POINT_RADIUS      = 6.75   # metros
MIN_SHOOT_DISTANCE      = 0.5    # metros (no se puede tirar más cerca que esto)
SHOT_SIGMOID_MIDPOINT   = 5.5    # metros, donde prob = 50%
SHOT_SIGMOID_STEEPNESS  = 2.0
MAX_DIST_TO_EXPLORE     = 9.5    # más allá de esto, prob ~ 0, no aporta info

STEP_PENALTY            = -0.05  # de BasketballEnv, para la nota de costo de caminar
MOVE_STEP               = 0.5    # metros por step
PLAYER_START_X          = 24.0
HOOP_X                  = 1.2

N_POINTS_PER_ZONE = 400  # resolución del barrido de distancias


def shot_probability(d):
    """Misma sigmoide que BasketballEnv._shot_probability()."""
    z = (d - SHOT_SIGMOID_MIDPOINT) / SHOT_SIGMOID_STEEPNESS
    return 1.0 / (1.0 + np.exp(z))


def ev_at_distance(d, reward, miss_penalty):
    """EV de tirar desde distancia d, si ese tiro vale `reward` puntos."""
    p = shot_probability(d)
    return p * reward + (1 - p) * miss_penalty


def best_in_zone(reward, miss_penalty, d_min, d_max):
    """
    Devuelve (mejor_d, mejor_EV) dentro de una zona [d_min, d_max],
    barriendo con resolución fina. Sirve tanto para la zona de 2
    como para la de 3.
    """
    ds = np.linspace(d_min, d_max, N_POINTS_PER_ZONE)
    evs = ev_at_distance(ds, reward, miss_penalty)
    idx = np.argmax(evs)
    return ds[idx], evs[idx]


def evaluate_combo(reward_two, reward_three, miss_penalty):
    """
    Para una combinación de rewards, devuelve un dict con:
      - mejor distancia/EV en zona de 2
      - mejor distancia/EV en zona de 3
      - margen (EV_3 - EV_2): si es > 0, la policy óptima es tirar de 3
    """
    d2, ev2 = best_in_zone(
        reward_two, miss_penalty, MIN_SHOOT_DISTANCE, THREE_POINT_RADIUS
    )
    d3, ev3 = best_in_zone(
        reward_three, miss_penalty, THREE_POINT_RADIUS, MAX_DIST_TO_EXPLORE
    )
    return {
        "reward_two": reward_two,
        "reward_three": reward_three,
        "miss_penalty": miss_penalty,
        "best_d_two": d2,
        "best_ev_two": ev2,
        "best_d_three": d3,
        "best_ev_three": ev3,
        "margin": ev3 - ev2,
    }


def grid_search(reward_two_vals, reward_three_vals, miss_penalty_vals):
    results = []
    for r2, r3, mp in itertools.product(
        reward_two_vals, reward_three_vals, miss_penalty_vals
    ):
        results.append(evaluate_combo(r2, r3, mp))
    return results


def print_table(results, title, n=10):
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)
    header = (
        f"{'R2':>5} {'R3':>5} {'MISS':>6} | "
        f"{'d* (2pts)':>10} {'EV (2pts)':>10} | "
        f"{'d* (3pts)':>10} {'EV (3pts)':>10} | {'margen':>7}"
    )
    print(header)
    print("-" * 96)
    for r in results[:n]:
        print(
            f"{r['reward_two']:5.2f} {r['reward_three']:5.2f} {r['miss_penalty']:6.2f} | "
            f"{r['best_d_two']:9.2f}m {r['best_ev_two']:10.3f} | "
            f"{r['best_d_three']:9.2f}m {r['best_ev_three']:10.3f} | "
            f"{r['margin']:+7.3f}"
        )


def main():
    # ------------------------------------------------------------
    # Grilla de búsqueda. Si quieren explorar otro rango, modificar
    # estas tres líneas.
    # ------------------------------------------------------------
    reward_two_vals = np.round(np.arange(0.3, 2.01, 0.1), 2)
    reward_three_vals = np.round(np.arange(2.5, 5.01, 0.25), 2)
    miss_penalty_vals = np.round(np.arange(-1.0, -0.09, 0.1), 2)

    print(f"Barriendo {len(reward_two_vals)} x {len(reward_three_vals)} x "
          f"{len(miss_penalty_vals)} = "
          f"{len(reward_two_vals) * len(reward_three_vals) * len(miss_penalty_vals)} combinaciones...")

    results = grid_search(reward_two_vals, reward_three_vals, miss_penalty_vals)

    # Solo nos importan las combinaciones donde el triple le gana al doble
    valid = [r for r in results if r["margin"] > 0]
    print(f"\nDe esas, {len(valid)} hacen que el mejor triple le gane al mejor doble.")

    # --- Ranking 1: mayor margen absoluto (más "robusto") ---------------
    valid_by_margin = sorted(valid, key=lambda r: -r["margin"])
    print_table(
        valid_by_margin,
        "TOP 10 — Mayor margen (la diferencia entre tirar de 3 vs de 2 es más clara)",
    )

    # --- Ranking 2: cambio mínimo respecto a los valores originales -----
    # Originales del env: REWARD_TWO=2.0, REWARD_THREE=4.0, MISS_PENALTY=-0.5
    orig = np.array([2.0, 4.0, -0.5])

    def distancia_a_original(r):
        v = np.array([r["reward_two"], r["reward_three"], r["miss_penalty"]])
        return np.linalg.norm(v - orig)

    valid_by_closeness = sorted(valid, key=distancia_a_original)
    print_table(
        valid_by_closeness,
        "TOP 10 — Menor cambio respecto a los valores originales del env "
        "(R2=2.0, R3=4.0, MISS=-0.5)",
    )

    # ------------------------------------------------------------
    # Recomendación final: la más cercana a los valores originales
    # que además tenga un margen "cómodo" (> 0.1, no al filo)
    # ------------------------------------------------------------
    comodas = [r for r in valid_by_closeness if r["margin"] > 0.1]
    recomendada = comodas[0] if comodas else valid_by_closeness[0]

    print("\n" + "=" * 96)
    print("RECOMENDACIÓN")
    print("=" * 96)
    print(
        f"REWARD_TWO   = {recomendada['reward_two']}\n"
        f"REWARD_THREE = {recomendada['reward_three']}\n"
        f"MISS_PENALTY = {recomendada['miss_penalty']}\n"
    )
    print(
        f"Con estos valores, el mejor tiro de 2 posible da "
        f"EV = {recomendada['best_ev_two']:.3f} (parado a "
        f"{recomendada['best_d_two']:.2f}m del aro),\n"
        f"mientras que el mejor tiro de 3 posible da "
        f"EV = {recomendada['best_ev_three']:.3f} (parado a "
        f"{recomendada['best_d_three']:.2f}m del aro).\n"
        f"Margen a favor del triple: {recomendada['margin']:+.3f}"
    )

    # ------------------------------------------------------------
    # Nota sobre el costo de caminar hasta la línea (relevante para
    # explicar por qué el agente no tira de 3 desde el primer step)
    # ------------------------------------------------------------
    dist_inicial = abs(PLAYER_START_X - HOOP_X)
    pasos_hasta_linea = max(0, (dist_inicial - THREE_POINT_RADIUS) / MOVE_STEP)
    costo_caminata = pasos_hasta_linea * abs(STEP_PENALTY)
    print(
        f"\nNota: desde la posición inicial (x={PLAYER_START_X}), el jugador "
        f"está a {dist_inicial:.1f}m del aro.\n"
        f"Le toma ~{pasos_hasta_linea:.0f} steps llegar a la línea de 3, lo que "
        f"cuesta ~{costo_caminata:.2f} de STEP_PENALTY acumulado.\n"
        f"Eso es un costo único por episodio (no por tiro), así que no cambia "
        f"cuál tiro es mejor una vez que está parado en la cancha — "
        f"solo afecta cuántos episodios tarda en aprender a caminar hasta ahí."
    )

    plot_comparison(
        original=(2.0, 4.0, -0.5),
        recomendado=(
            recomendada["reward_two"],
            recomendada["reward_three"],
            recomendada["miss_penalty"],
        ),
        path="../results/plots/ev_comparison.png",
    )
    print("\nGráfico guardado en ev_comparison.png")

    return recomendada


def plot_comparison(original, recomendado, path):
    """
    Genera un gráfico de EV(d) para la configuración original del env
    vs. la configuración recomendada, en dos paneles. Sirve para mostrar
    visualmente por qué la policy cambia de comportamiento.
    """
    ds = np.linspace(MIN_SHOOT_DISTANCE, MAX_DIST_TO_EXPLORE, 300)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, (r2, r3, mp), titulo in zip(
        axes,
        [original, recomendado],
        ["Original (R2=2.0, R3=4.0, MISS=-0.5)",
         f"Recomendado (R2={recomendado[0]}, R3={recomendado[1]}, MISS={recomendado[2]})"],
    ):
        ev_2 = np.where(
            ds <= THREE_POINT_RADIUS, ev_at_distance(ds, r2, mp), np.nan
        )
        ev_3 = np.where(
            ds >= THREE_POINT_RADIUS, ev_at_distance(ds, r3, mp), np.nan
        )

        ax.plot(ds, ev_2, label="EV si fuera tiro de 2", color="tab:green", lw=2)
        ax.plot(ds, ev_3, label="EV si fuera tiro de 3", color="tab:blue", lw=2)
        ax.axvline(THREE_POINT_RADIUS, color="gray", ls="--", lw=1, label="Línea de 3 (6.75m)")
        ax.axhline(0, color="black", lw=0.5)

        # marcar el óptimo de cada zona
        d2, ev2 = best_in_zone(r2, mp, MIN_SHOOT_DISTANCE, THREE_POINT_RADIUS)
        d3, ev3 = best_in_zone(r3, mp, THREE_POINT_RADIUS, MAX_DIST_TO_EXPLORE)
        ax.scatter([d2], [ev2], color="tab:green", zorder=5, s=60, edgecolor="black")
        ax.scatter([d3], [ev3], color="tab:blue", zorder=5, s=60, edgecolor="black")

        mejor = "3 puntos ✓" if ev3 > ev2 else "2 puntos ✗"
        ax.set_title(f"{titulo}\nÓptimo: tirar de {mejor}", fontsize=10)
        ax.set_xlabel("Distancia al aro (m)")
        ax.set_ylabel("Valor esperado del tiro (EV)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    main()