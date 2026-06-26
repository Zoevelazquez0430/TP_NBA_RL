"""
trainFastbreak.py
===================

Entrenamiento PPO para FastbreakEnv (5 jugadores, sin defensores
todavía). Reutiliza create_model/train/evaluate/print_results de
train.py tal cual -- son genéricas, no les importa qué environment les
pases.

Guarda todo en fastbreak/results/ (carpeta propia, no se mezcla con
los resultados de basketballEnv.py).
"""

import os
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from train import create_model, train, evaluate, print_results

from fastbreakEnv import FastbreakEnv

MODEL_SAVE_PATH = "./results/models/"
LOG_PATH = "./results/logs/"
TENSORBOARD_LOG = "./results/tensorboard/"


def create_env(monitor=True, seed=42):
    env = FastbreakEnv()
    env.reset(seed=seed)
    return Monitor(env) if monitor else env


if __name__ == "__main__":
    print("=" * 60)
    print("Entrenamiento PPO — Fastbreak (5 jugadores, sin defensores)")
    print("=" * 60)

    env_train = create_env()
    env_eval = create_env()
    model = create_model(env_train, tensorboard_log=TENSORBOARD_LOG)

    model = train(
        model,
        total_timesteps=600_000,
        eval_env=env_eval,
        model_save_path=MODEL_SAVE_PATH,
        log_path=LOG_PATH,
    )
    model.save(MODEL_SAVE_PATH + "fastbreak_final")
    print(f"\nModelo final guardado en {MODEL_SAVE_PATH}fastbreak_final.zip")

    env_random = create_env()
    env_ppo = create_env()
    best_model = PPO.load(MODEL_SAVE_PATH + "best_model", env=env_ppo, device="cpu")

    met_random = evaluate("random", env_random, n_episodios=100)
    met_ppo = evaluate(best_model, create_env(), n_episodios=100)

    print_results("Agente random — Fastbreak (100 episodios)", met_random)
    print_results("PPO entrenado — Fastbreak (100 episodios)", met_ppo)