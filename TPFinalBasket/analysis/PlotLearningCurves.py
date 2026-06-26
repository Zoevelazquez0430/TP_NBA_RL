"""
plot_eval_curve.py
====================

Tu train.py YA genera todo lo necesario para la curva de aprendizaje,
gracias al EvalCallback con log_path="./logs/". No hace falta
reentrenar ni agregar ningún callback nuevo.

El EvalCallback, cada `eval_freq` timesteps, pausa el entrenamiento,
corre `n_eval_episodes` episodios con la policy actual en modo
determinístico sobre el eval_env, y guarda los resultados en
"./logs/evaluations.npz" con estas keys:

    timesteps   -> shape (n_evals,)                  : en qué timestep se evaluó
    results     -> shape (n_evals, n_eval_episodes)   : reward de cada episodio evaluado
    ep_lengths  -> shape (n_evals, n_eval_episodes)   : largo de cada episodio evaluado

Este script lee ese .npz y arma la curva de aprendizaje clásica:
reward promedio (con desvío estándar como banda) vs. timesteps de
entrenamiento, más la curva de duración de episodio.

Esta es, de hecho, una curva MÁS prolija que la de reward-por-episodio-
de-entrenamiento: cada punto es el promedio de varios episodios
evaluados con policy determinística (sin ruido de exploración), así
que no hace falta promediar con media móvil para que se entienda.

Uso:
    python3 plot_eval_curve.py logs/evaluations.npz
    python3 plot_eval_curve.py logs/evaluations.npz --out curva_eval.png
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_eval_curve(npz_path, out_path="eval_learning_curve.png"):
    data = np.load(npz_path)
    timesteps = data["timesteps"]
    results = data["results"]        # (n_evals, n_eval_episodes)
    ep_lengths = data["ep_lengths"]   # (n_evals, n_eval_episodes)

    reward_mean = results.mean(axis=1)
    reward_std = results.std(axis=1)
    length_mean = ep_lengths.mean(axis=1)
    length_std = ep_lengths.std(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # --- Panel 1: reward de evaluación ---
    ax = axes[0]
    ax.plot(timesteps, reward_mean, color="tab:blue", lw=2, marker="o", markersize=4)
    ax.fill_between(
        timesteps,
        reward_mean - reward_std,
        reward_mean + reward_std,
        alpha=0.2,
        color="tab:blue",
        label="±1 desvío estándar",
    )
    ax.set_xlabel("Timesteps de entrenamiento")
    ax.set_ylabel(f"Reward promedio ({results.shape[1]} episodios eval.)")
    ax.set_title("Curva de aprendizaje — Reward de evaluación")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # --- Panel 2: duración de episodio en evaluación ---
    ax = axes[1]
    ax.plot(timesteps, length_mean, color="tab:orange", lw=2, marker="o", markersize=4)
    ax.fill_between(
        timesteps,
        length_mean - length_std,
        length_mean + length_std,
        alpha=0.2,
        color="tab:orange",
        label="±1 desvío estándar",
    )
    ax.set_xlabel("Timesteps de entrenamiento")
    ax.set_ylabel(f"Pasos promedio ({ep_lengths.shape[1]} episodios eval.)")
    ax.set_title("Curva de aprendizaje — Duración del episodio")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"Gráfico guardado en {out_path}")
    print(f"\nResumen ({len(timesteps)} puntos de evaluación, "
          f"cada uno con {results.shape[1]} episodios):")
    print(f"  Timestep   |  Reward promedio  |  Pasos promedio")
    print(f"  " + "-" * 50)
    for t, r, l in zip(timesteps, reward_mean, length_mean):
        print(f"  {t:9d}  |  {r:14.2f}    |  {l:13.1f}")

    mejora = reward_mean[-1] - reward_mean[0]
    print(f"\nMejora total de reward (primera eval -> última eval): {mejora:+.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "npz_path",
        nargs="?",
        default="../results/logs/evaluations.npz",
        help="Ruta al evaluations.npz generado por EvalCallback (default: logs/evaluations.npz)",
    )
    parser.add_argument("--out", default="../results/plots/eval_learning_curve.png")
    args = parser.parse_args()
    plot_eval_curve(args.npz_path, out_path=args.out)