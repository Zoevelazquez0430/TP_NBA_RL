"""
sweep_ent_coef.py
===================

Entrena un modelo PPO por cada valor de ent_coef en ENT_COEF_VALUES,
usando las mismas funciones de train.py (create_env, create_model,
train, evaluate) para que la comparación sea 1:1 con tu pipeline real.

Al final tira una tabla comparativa y dos gráficos:
  - reward / % anotado vs ent_coef
  - distribución de distancias de tiro por cada ent_coef (boxplot)

No reemplaza ni modifica train.py — es un script aparte que IMPORTA
las funciones de ahí. Una vez que decidas cuál ent_coef te convence,
sos vos quien lo deja hardcodeado en create_model() dentro de train.py
(cambiando el default de ent_coef=0.0 al valor elegido). Este script no
toca ese archivo.

No guarda los modelos intermedios en disco (son solo para comparar);
si después de elegir un valor querés conservar ESE modelo entrenado,
correlo una vez más desde tu train.py normal con el ent_coef elegido.

Uso:
    python3 sweep_ent_coef.py
    python3 sweep_ent_coef.py --timesteps 50000 --episodes 100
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

# Valores de ent_coef a comparar. Modificar esta lista para explorar otro rango.
ENT_COEF_VALUES = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]

THREE_POINT_RADIUS = 6.75  # para el resumen de zonas, debe coincidir con tu env


def medir_distancias_de_tiro(model, n_episodios):
    """
    Corre n_episodios episodios determinísticos y devuelve un array con
    la distancia al aro en cada tiro intentado (acción 4).
    """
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


def correr_sweep(ent_coef_values, total_timesteps, n_eval_episodes):
    resultados = []

    for ent_coef in ent_coef_values:
        print(f"\n{'='*60}\nEntrenando con ent_coef={ent_coef}\n{'='*60}")

        env = create_env(seed=42)
        eval_env = create_env(seed=42)
        model = create_model(env, ent_coef=ent_coef)
        model = train(
            model,
            total_timesteps=total_timesteps,
            eval_env=eval_env,
            model_save_path=f"../results/sweeps/tmp_ent_{ent_coef}/models/",
            log_path=f"../results/sweeps/tmp_ent_{ent_coef}/logs/",
        )

        metricas = evaluate(model, create_env(seed=42), n_episodios=n_eval_episodes)
        distancias = medir_distancias_de_tiro(model, n_episodios=n_eval_episodes)

        fila = {
            "ent_coef": ent_coef,
            "reward_mean": metricas["reward_mean"],
            "reward_std": metricas["reward_std"],
            "pct_anotados": metricas["pct_anotados"],
            "pasos_mean": metricas["pasos_mean"],
            "dist_mean": float(distancias.mean()) if len(distancias) else float("nan"),
            "dist_median": float(np.median(distancias)) if len(distancias) else float("nan"),
            "pct_tiros_3pts": float((distancias > THREE_POINT_RADIUS).mean() * 100) if len(distancias) else float("nan"),
            "_distancias": distancias,  # se usa para el boxplot, no se guarda en el CSV
        }
        resultados.append(fila)

        print(
            f"  reward={fila['reward_mean']:.2f} | anotado={fila['pct_anotados']:.1f}% | "
            f"dist. tiro promedio={fila['dist_mean']:.2f}m"
        )

    return resultados


def guardar_csv(resultados, path="../results/sweeps/sweep_ent_coef_resultados.csv"):
    campos = ["ent_coef", "reward_mean", "reward_std", "pct_anotados",
              "pasos_mean", "dist_mean", "dist_median", "pct_tiros_3pts"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        for r in resultados:
            writer.writerow({k: r[k] for k in campos})
    print(f"\nResultados guardados en {path}")


def imprimir_tabla(resultados):
    print("\n" + "=" * 90)
    print("COMPARACIÓN FINAL")
    print("=" * 90)
    header = (f"{'ent_coef':>9} | {'reward':>14} | {'%anotado':>9} | "
              f"{'pasos':>7} | {'dist.tiro':>10} | {'%tiros3pts':>10}")
    print(header)
    print("-" * 90)
    for r in resultados:
        print(
            f"{r['ent_coef']:9.3f} | {r['reward_mean']:6.2f} +/- {r['reward_std']:4.2f} | "
            f"{r['pct_anotados']:8.1f}% | {r['pasos_mean']:7.1f} | "
            f"{r['dist_mean']:9.2f}m | {r['pct_tiros_3pts']:9.1f}%"
        )

    mejor = max(resultados, key=lambda r: r["reward_mean"])
    print(f"\nMejor reward promedio: ent_coef={mejor['ent_coef']} "
          f"(reward={mejor['reward_mean']:.2f})")
    print(
        "Recordá: 'mejor reward' no es necesariamente 'más cerca del óptimo "
        "teórico de distancia' — mirá también la columna dist.tiro contra "
        "el valor teórico esperado (calculado con reward_tuning.py) antes "
        "de decidir cuál dejar en train.py."
    )


def plot_comparacion(resultados, out_path="../results/sweeps/sweep_ent_coef_comparacion.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ent_coefs = [r["ent_coef"] for r in resultados]

    # --- Panel 1: reward y % anotado vs ent_coef ---
    ax = axes[0]
    rewards = [r["reward_mean"] for r in resultados]
    rewards_std = [r["reward_std"] for r in resultados]
    ax.errorbar(ent_coefs, rewards, yerr=rewards_std, marker="o", color="tab:blue", capsize=4)
    ax.set_xlabel("ent_coef")
    ax.set_ylabel("Reward promedio (100 eps)")
    ax.set_title("Reward vs ent_coef")
    ax.grid(alpha=0.3)

    # --- Panel 2: boxplot de distancias de tiro por ent_coef ---
    ax = axes[1]
    datos = [r["_distancias"] for r in resultados]
    labels = [str(e) for e in ent_coefs]
    ax.boxplot(datos, tick_labels=labels)
    ax.axhline(THREE_POINT_RADIUS, color="black", ls="--", lw=1.2, label=f"Línea de 3 ({THREE_POINT_RADIUS}m)")
    ax.set_xlabel("ent_coef")
    ax.set_ylabel("Distancia de tiro (m)")
    ax.set_title("Distribución de distancias de tiro por ent_coef")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Gráfico guardado en {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--episodes", type=int, default=100, help="Episodios de evaluación por cada ent_coef")
    args = parser.parse_args()

    resultados = correr_sweep(ENT_COEF_VALUES, args.timesteps, args.episodes)
    imprimir_tabla(resultados)
    guardar_csv(resultados)
    plot_comparacion(resultados)


if __name__ == "__main__":
    main()