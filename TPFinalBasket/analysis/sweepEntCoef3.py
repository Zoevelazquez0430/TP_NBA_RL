"""
sweepEntCoefExp3.py
====================

Igual que sweepEntCoef.py, pero usando el environment de Experimento 3
(create_env de trainExp3.py: random_start=True, static_defender=True) en
vez del de Experimento 1. La pregunta que este sweep intenta contestar:
¿con más entropía (más exploración) el agente aprende mejor a esquivar
al defensor cuando arranca muy cerca de él?

Por eso, además de reward/%anotado, mide específicamente qué tan
contestados terminan los tiros (distancia al defensor y contest_factor
en el momento de tirar) — esa es la métrica que de verdad nos importa
para esta pregunta, no la distancia al aro.

No modifica train.py ni trainExp3.py — los importa.

Uso:
    python3 sweepEntCoefExp3.py
    python3 sweepEntCoefExp3.py --timesteps 100000 --episodes 100
"""

import argparse
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# trainExp3.py y train.py viven en la raíz del proyecto, un nivel arriba de analysis/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from train import create_model, train, evaluate
from trainExp3 import create_env

# Valores de ent_coef a comparar. Modificar esta lista para explorar otro rango.
ENT_COEF_VALUES = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]


def medir_contest_al_tiro(model, n_episodios):
    """
    Corre n_episodios episodios determinísticos y devuelve, para cada
    tiro intentado (acción 4): distancia al defensor y contest_factor
    en ese instante.
    """
    env = create_env(monitor=False, seed=123)
    dist_defensor = []
    contest_factor = []

    for ep in range(n_episodios):
        obs, _ = env.reset(seed=123 + ep)
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            if info.get("shot_taken"):
                dist_defensor.append(info["dist_to_defender"])
                contest_factor.append(info["contest_factor"])

    return np.array(dist_defensor), np.array(contest_factor)


def correr_sweep(ent_coef_values, total_timesteps, n_eval_episodes):
    resultados = []

    for ent_coef in ent_coef_values:
        print(f"\n{'='*60}\nExp3 — Entrenando con ent_coef={ent_coef}\n{'='*60}")

        env = create_env(seed=42)
        eval_env = create_env(seed=42)
        model = create_model(env, ent_coef=ent_coef)
        model = train(
            model,
            total_timesteps=total_timesteps,
            eval_env=eval_env,
            model_save_path=f"../results/sweeps/tmp_ent_exp3_{ent_coef}/models/",
            log_path=f"../results/sweeps/tmp_ent_exp3_{ent_coef}/logs/",
        )

        metricas = evaluate(model, create_env(seed=42), n_episodios=n_eval_episodes)
        dist_defensor, contest_factor = medir_contest_al_tiro(model, n_episodios=n_eval_episodes)

        fila = {
            "ent_coef": ent_coef,
            "reward_mean": metricas["reward_mean"],
            "reward_std": metricas["reward_std"],
            "pct_anotados": metricas["pct_anotados"],
            "pasos_mean": metricas["pasos_mean"],
            "dist_defensor_mean": float(dist_defensor.mean()) if len(dist_defensor) else float("nan"),
            "dist_defensor_median": float(np.median(dist_defensor)) if len(dist_defensor) else float("nan"),
            "contest_mean": float(contest_factor.mean()) if len(contest_factor) else float("nan"),
            "contest_median": float(np.median(contest_factor)) if len(contest_factor) else float("nan"),
            "pct_tiros_muy_contestados": float((contest_factor < 0.5).mean() * 100) if len(contest_factor) else float("nan"),
            "_contest_factor": contest_factor,  # para el boxplot, no se guarda en el CSV
        }
        resultados.append(fila)

        print(
            f"  reward={fila['reward_mean']:.2f} | anotado={fila['pct_anotados']:.1f}% | "
            f"contest mediano={fila['contest_median']:.3f} | "
            f"% tiros muy contestados (<0.5)={fila['pct_tiros_muy_contestados']:.1f}%"
        )

    return resultados


def guardar_csv(resultados, path="../results/sweeps/sweep_ent_coef_exp3_resultados.csv"):
    campos = ["ent_coef", "reward_mean", "reward_std", "pct_anotados", "pasos_mean",
              "dist_defensor_mean", "dist_defensor_median", "contest_mean",
              "contest_median", "pct_tiros_muy_contestados"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        for r in resultados:
            writer.writerow({k: r[k] for k in campos})
    print(f"\nResultados guardados en {path}")


def imprimir_tabla(resultados):
    print("\n" + "=" * 100)
    print("COMPARACIÓN FINAL — Experimento 3 (defensor estático)")
    print("=" * 100)
    header = (f"{'ent_coef':>9} | {'reward':>14} | {'%anotado':>9} | "
              f"{'pasos':>7} | {'contest med.':>12} | {'%muy contest.':>13}")
    print(header)
    print("-" * 100)
    for r in resultados:
        print(
            f"{r['ent_coef']:9.3f} | {r['reward_mean']:6.2f} +/- {r['reward_std']:4.2f} | "
            f"{r['pct_anotados']:8.1f}% | {r['pasos_mean']:7.1f} | "
            f"{r['contest_median']:12.3f} | {r['pct_tiros_muy_contestados']:12.1f}%"
        )

    mejor_reward = max(resultados, key=lambda r: r["reward_mean"])
    menos_contestado = min(
        (r for r in resultados if not np.isnan(r["pct_tiros_muy_contestados"])),
        key=lambda r: r["pct_tiros_muy_contestados"],
        default=None,
    )
    print(f"\nMejor reward promedio: ent_coef={mejor_reward['ent_coef']} (reward={mejor_reward['reward_mean']:.2f})")
    if menos_contestado:
        print(f"Menos tiros muy contestados: ent_coef={menos_contestado['ent_coef']} "
              f"({menos_contestado['pct_tiros_muy_contestados']:.1f}% de tiros con contest<0.5)")
    print(
        "\nOjo: 'mejor reward' y 'esquiva mejor al defensor' no siempre coinciden. "
        "Si querés priorizar que el agente aprenda a esquivar, mirá la columna "
        "'%muy contest.' antes que el reward solo."
    )


def plot_comparacion(resultados, out_path="../results/sweeps/sweep_ent_coef_exp3_comparacion.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ent_coefs = [r["ent_coef"] for r in resultados]

    # --- Panel 1: reward y % anotado vs ent_coef ---
    ax = axes[0]
    rewards = [r["reward_mean"] for r in resultados]
    rewards_std = [r["reward_std"] for r in resultados]
    ax.errorbar(ent_coefs, rewards, yerr=rewards_std, marker="o", color="tab:blue", capsize=4)
    ax.set_xlabel("ent_coef")
    ax.set_ylabel("Reward promedio (eval)")
    ax.set_title("Reward vs ent_coef (Exp 3)")
    ax.grid(alpha=0.3)

    # --- Panel 2: boxplot de contest_factor en el momento del tiro ---
    ax = axes[1]
    datos = [r["_contest_factor"] for r in resultados]
    labels = [str(e) for e in ent_coefs]
    ax.boxplot(datos, tick_labels=labels)
    ax.axhline(0.5, color="black", ls="--", lw=1.2, label="contest=0.5 (referencia)")
    ax.set_xlabel("ent_coef")
    ax.set_ylabel("Contest factor en el tiro")
    ax.set_title("Qué tan contestados terminan los tiros, por ent_coef")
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