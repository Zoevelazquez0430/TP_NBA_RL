from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from enviroments.basketballEnv import BasketballEnv
from train import create_model, train, evaluate, print_results

MODEL_SAVE_PATH = "./results/models_exp2/"
LOG_PATH = "./results/logs_exp2/"
TENSORBOARD_LOG = "./results/tensorboard_exp2/"


def create_env(monitor=True, seed=42):
    """Crea el environment del Experimento 2: spawn random en toda la cancha."""
    env = BasketballEnv(random_start=True)
    env.reset(seed=seed)
    return Monitor(env) if monitor else env


if __name__ == "__main__":
    print("=" * 60)
    print("Entrenamiento PPO — Experimento 2 (posición random)")
    print("=" * 60)

    env_train = create_env()
    env_eval = create_env()
    model = create_model(env_train, tensorboard_log=TENSORBOARD_LOG)

    model = train(
        model,
        total_timesteps=100_000,
        eval_env=env_eval,
        model_save_path=MODEL_SAVE_PATH,
        log_path=LOG_PATH,
    )
    model.save(MODEL_SAVE_PATH + "exp2_final")
    print(f"\nModelo final guardado en {MODEL_SAVE_PATH}exp2_final.zip")

    env_random = create_env()
    env_ppo = create_env()
    best_model = PPO.load(MODEL_SAVE_PATH + "best_model", env=env_ppo, device="cpu")

    met_random = evaluate("random", env_random, n_episodios=100)
    met_ppo = evaluate(best_model, create_env(), n_episodios=100)

    print_results("Agente random — Exp 2 (100 episodios)", met_random)
    print_results("PPO entrenado — Exp 2 (100 episodios)", met_ppo)