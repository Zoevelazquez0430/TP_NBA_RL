"""
eval_shot_distances.py
========================

Corre el modelo YA ENTRENADO (no hace falta reentrenar) durante muchos
episodios de evaluación, y registra desde qué distancia tira cada vez
que elige la acción "tirar" (acción 4). Con eso arma un histograma que
muestra si la policy converge a tirar cerca de la línea de 3 puntos
(el óptimo según reward_tuning.py) o si todavía hay mucha dispersión.

También sirve para chequear que el caso "tiro desde 8.3m con prob 0.20"
que viste en el render fue un caso aislado y no el comportamiento típico.

Uso:
    python3 eval_shot_distances.py --model models/ppo_basketball_final.zip --episodes 200
"""

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

# enviroments/ vive en la raíz del proyecto, un nivel arriba de analysis/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from enviroments.basketballEnv import BasketballEnv, THREE_POINT_RADIUS


def evaluar(model_path, n_episodes):
    model = PPO.load(model_path)
    env = BasketballEnv()

    shot_distances = []
    shot_scored = []
    episode_rewards = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)  # seed distinto por episodio, pero reproducible
        terminated = truncated = False
        total_reward = 0.0

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += reward

            if info["shot_taken"]:
                shot_distances.append(info["dist_to_hoop"])
                shot_scored.append(bool(terminated))  # si terminó en este step, fue porque convirtió

        episode_rewards.append(total_reward)

    return (
        np.array(shot_distances),
        np.array(shot_scored),
        np.array(episode_rewards),
    )


def plot_histogram(shot_distances, shot_scored, out_path="shot_distance_histogram.png"):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    bins = np.linspace(0, max(9.5, shot_distances.max() + 0.5), 40)

    ax.hist(
        shot_distances[shot_scored],
        bins=bins,
        alpha=0.7,
        label="Tiros convertidos",
        color="tab:green",
    )
    ax.hist(
        shot_distances[~shot_scored],
        bins=bins,
        alpha=0.7,
        label="Tiros errados",
        color="tab:red",
    )
    ax.axvline(
        THREE_POINT_RADIUS,
        color="black",
        ls="--",
        lw=1.5,
        label=f"Línea de 3 ({THREE_POINT_RADIUS}m)",
    )
    ax.set_xlabel("Distancia al aro en el momento del tiro (m)")
    ax.set_ylabel("Cantidad de tiros")
    ax.set_title("Distribución de distancias desde donde tira el agente")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Histograma guardado en {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="../results/models/ppo_basketball_final.zip")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--out", default="../results/plots/shot_distance_histogram.png")
    args = parser.parse_args()

    shot_distances, shot_scored, episode_rewards = evaluar(args.model, args.episodes)

    is_three = shot_distances > THREE_POINT_RADIUS
    is_two = ~is_three

    print("=" * 70)
    print(f"RESUMEN — {args.episodes} episodios de evaluación")
    print("=" * 70)
    print(f"Reward promedio por episodio : {episode_rewards.mean():.2f} +/- {episode_rewards.std():.2f}")
    print(f"Tiros totales intentados     : {len(shot_distances)}")
    print(f"  De 2 puntos  : {is_two.sum():4d}  ({is_two.mean()*100:5.1f}%)  "
          f"-- acierto: {shot_scored[is_two].mean()*100 if is_two.any() else 0:5.1f}%")
    print(f"  De 3 puntos  : {is_three.sum():4d}  ({is_three.mean()*100:5.1f}%)  "
          f"-- acierto: {shot_scored[is_three].mean()*100 if is_three.any() else 0:5.1f}%")
    print(f"Distancia promedio de tiro    : {shot_distances.mean():.2f}m")
    print(f"Distancia mediana de tiro     : {np.median(shot_distances):.2f}m")

    # Qué tan cerca de la línea (el óptimo teórico) están los tiros de 3
    if is_three.any():
        dist_a_linea = shot_distances[is_three] - THREE_POINT_RADIUS
        print(f"\nDe los tiros de 3, distancia PASADA la línea:")
        print(f"  promedio: {dist_a_linea.mean():.2f}m   mediana: {np.median(dist_a_linea):.2f}m")
        pct_cerca = (dist_a_linea <= 1.0).mean() * 100
        print(f"  {pct_cerca:.0f}% de los triples se tiraron a menos de 1m de la línea (cerca del óptimo)")

    plot_histogram(shot_distances, shot_scored, out_path=args.out)


if __name__ == "__main__":
    main()