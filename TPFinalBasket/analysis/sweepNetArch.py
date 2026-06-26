"""
sweep_net_arch.py
====================

Igual que sweep_ent_coef.py, pero comparando arquitecturas de red
(net_arch) en vez de ent_coef. Usa el ent_coef ya elegido (0.005) fijo
para todas las corridas, así la única variable que cambia es el
tamaño/profundidad de la red.

Reusa las funciones de train.py (create_env, create_model, train,
evaluate) — no las duplica ni las modifica.

Al final tira una tabla comparativa y dos gráficos:
  - reward vs arquitectura
  - distribución de distancias de tiro por arquitectura (boxplot),
    con la línea de 3 puntos marcada y el punto teórico óptimo (6.80m,
    el más cercano a la línea alcanzable con move_step=0.5m)

Igual que el sweep anterior: no guarda los modelos intermedios en
disco. Una vez que elijas la arquitectura, la dejás hardcodeada en el
create_model() de tu train.py (pasándole net_arch=[...] fijo, o
agregándolo como default).

Uso:
    python3 sweep_net_arch.py
    python3 sweep_net_arch.py --timesteps 150000 --episodes 100
"""

import argparse
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# train.py vive en la raíz del proyecto, un nivel arriba de analysis/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from train import create_env, create_model, train, evaluate

# Arquitecturas a comparar. [64, 64] es el default de SB3 (la que ya
# vienen usando). Modificar esta lista para explorar otras.
NET_ARCH_OPTIONS = {
    "[64,64] (actual)": [64, 64],
    "[128,128]": [128, 128],
    "[256,256]": [256, 256],
    "[128,128,128]": [128, 128, 128],
}

ENT_COEF_FIJO = 0.005  # el valor que ya eligieron con sweep_ent_coef.py

THREE_POINT_RADIUS = 6.75
DISTANCIA_OPTIMA_TEORICA = 6.80  # punto más cercano a la línea alcanzable con move_step=0.5m


def medir_distancias_de_tiro(model, n_episodios):
    env = create_env(monitor=False, seed=123)
    distancias = []
    for ep in range(n_episodios):
        obs, _ = env.reset(seed=123 + ep)
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            if info.get("shot_taken"):
                distancias.append(info["dist_to_hoop"])
    return np.array(distancias)


def correr_sweep(net_arch_options, ent_coef, total_timesteps, n_eval_episodes):
    resultados = []

    for nombre, net_arch in net_arch_options.items():
        print(f"\n{'='*60}\nEntrenando con net_arch={nombre}\n{'='*60}")

        env = create_env(seed=42)
        eval_env = create_env(seed=42)
        model = create_model(env, ent_coef=ent_coef, net_arch=net_arch)
        model = train(
            model,
            total_timesteps=total_timesteps,
            eval_env=eval_env,
            model_save_path=f"../results/sweeps/tmp_arch_{nombre}/models/",
            log_path=f"../results/sweeps/tmp_arch_{nombre}/logs/",
        )

        metricas = evaluate(model, create_env(seed=42), n_episodios=n_eval_episodes)
        distancias = medir_distancias_de_tiro(model, n_episodios=n_eval_episodes)

        fila = {
            "arquitectura": nombre,
            "reward_mean": metricas["reward_mean"],
            "reward_std": metricas["reward_std"],
            "pct_anotados": metricas["pct_anotados"],
            "pasos_mean": metricas["pasos_mean"],
            "dist_mean": float(distancias.mean()) if len(distancias) else float("nan"),
            "dist_median": float(np.median(distancias)) if len(distancias) else float("nan"),
            "distancia_a_optimo": float(distancias.mean() - DISTANCIA_OPTIMA_TEORICA) if len(distancias) else float("nan"),
            "_distancias": distancias,
        }
        resultados.append(fila)

        print(
            f"  reward={fila['reward_mean']:.2f} | anotado={fila['pct_anotados']:.1f}% | "
            f"dist. tiro promedio={fila['dist_mean']:.2f}m (óptimo teórico: {DISTANCIA_OPTIMA_TEORICA}m)"
        )

    return resultados


def guardar_csv(resultados, path="../results/sweeps/sweep_net_arch_resultados.csv"):
    campos = ["arquitectura", "reward_mean", "reward_std", "pct_anotados",
              "pasos_mean", "dist_mean", "dist_median", "distancia_a_optimo"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        for r in resultados:
            writer.writerow({k: r[k] for k in campos})
    print(f"\nResultados guardados en {path}")


def imprimir_tabla(resultados):
    print("\n" + "=" * 100)
    print(f"COMPARACIÓN FINAL (ent_coef={ENT_COEF_FIJO} fijo en todas)")
    print("=" * 100)
    header = (f"{'arquitectura':>18} | {'reward':>14} | {'%anotado':>9} | "
              f"{'pasos':>7} | {'dist.tiro':>10} | {'dist. a óptimo':>14}")
    print(header)
    print("-" * 100)
    for r in resultados:
        print(
            f"{r['arquitectura']:>18} | {r['reward_mean']:6.2f} +/- {r['reward_std']:4.2f} | "
            f"{r['pct_anotados']:8.1f}% | {r['pasos_mean']:7.1f} | "
            f"{r['dist_mean']:9.2f}m | {r['distancia_a_optimo']:+13.2f}m"
        )

    mejor_reward = max(resultados, key=lambda r: r["reward_mean"])
    mejor_dist = min(
        (r for r in resultados if not np.isnan(r["distancia_a_optimo"])),
        key=lambda r: abs(r["distancia_a_optimo"]),
        default=None,
    )
    print(f"\nMejor reward promedio   : {mejor_reward['arquitectura']} (reward={mejor_reward['reward_mean']:.2f})")
    if mejor_dist:
        print(f"Más cerca del óptimo teórico de distancia: {mejor_dist['arquitectura']} "
              f"(dist={mejor_dist['dist_mean']:.2f}m, a {abs(mejor_dist['distancia_a_optimo']):.2f}m del óptimo)")
    print(
        "\nOjo: una red más grande no es automáticamente mejor — revisar también si el "
        "reward se mantiene estable (std chico) y si vale la pena la complejidad extra "
        "para la mejora obtenida, antes de elegir la más grande de la lista."
    )


def plot_comparacion(resultados, out_path="../results/sweeps/sweep_net_arch_comparacion.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    nombres = [r["arquitectura"] for r in resultados]

    # --- Panel 1: reward vs arquitectura ---
    ax = axes[0]
    rewards = [r["reward_mean"] for r in resultados]
    rewards_std = [r["reward_std"] for r in resultados]
    x = np.arange(len(nombres))
    ax.errorbar(x, rewards, yerr=rewards_std, marker="o", color="tab:blue", capsize=4, lw=2)
    ax.set_xticks(x)
    ax.set_xticklabels(nombres, rotation=20, ha="right")
    ax.set_ylabel("Reward promedio (eval)")
    ax.set_title("Reward vs arquitectura de red")
    ax.grid(alpha=0.3)

    # --- Panel 2: boxplot de distancias de tiro ---
    ax = axes[1]
    datos = [r["_distancias"] for r in resultados]
    ax.boxplot(datos, tick_labels=nombres)
    ax.axhline(THREE_POINT_RADIUS, color="black", ls="--", lw=1.2, label=f"Línea de 3 ({THREE_POINT_RADIUS}m)")
    ax.axhline(DISTANCIA_OPTIMA_TEORICA, color="tab:green", ls=":", lw=1.5, label=f"Óptimo teórico ({DISTANCIA_OPTIMA_TEORICA}m)")
    ax.set_xticklabels(nombres, rotation=20, ha="right")
    ax.set_ylabel("Distancia de tiro (m)")
    ax.set_title("Distribución de distancias de tiro por arquitectura")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Gráfico guardado en {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()

    resultados = correr_sweep(NET_ARCH_OPTIONS, ENT_COEF_FIJO, args.timesteps, args.episodes)
    imprimir_tabla(resultados)
    guardar_csv(resultados)
    plot_comparacion(resultados)


if __name__ == "__main__":
    main()