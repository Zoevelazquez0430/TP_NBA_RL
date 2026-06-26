"""
Entrenamiento PPO — Experimento 3: defensor estático.

Se construye sobre Experimento 2 (random_start=True) y suma un defensor
que aparece fijo durante todo el episodio sobre la línea jugador→aro,
reduciendo la probabilidad de encestar cuanto más cerca del tirador esté
(ver `_contest_factor` en basketballEnv.py). El defensor NO bloquea
movimiento ni cambia de posición durante el episodio — eso queda para
Experimento 4 (defensor dinámico).

No modifica train.py: reutiliza create_model / train / evaluate /
print_results, que son genéricas y no dependen de cómo esté configurado
el environment. Todo lo de este experimento se guarda en carpetas
separadas (models_exp3/, logs_exp3/, tensorboard_exp3/).
"""

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from enviroments.basketballEnv import BasketballEnv
from train import create_model, train, evaluate, print_results

MODEL_SAVE_PATH = "./results/models_exp3/"
LOG_PATH = "./results/logs_exp3/"
TENSORBOARD_LOG = "./results/tensorboard_exp3/"


def create_env(monitor=True, seed=42, curriculum=False):
    """
    Crea el environment del Experimento 3: random spawn + defensor estático.

    curriculum=True fuerza que el jugador arranque pegado al defensor con
    más frecuencia de la natural (~4%), para que el agente practique mucho
    más esa situación durante el ENTRENAMIENTO. Para evaluar de verdad,
    siempre se usa curriculum=False (la distribución real), tanto en
    eval_env como en el evaluate() final más abajo.
    """
    env = BasketballEnv(random_start=True, static_defender=True, curriculum_close_defender=curriculum)
    env.reset(seed=seed)
    return Monitor(env) if monitor else env


if __name__ == "__main__":
    print("=" * 60)
    print("Entrenamiento PPO — Experimento 3 (defensor estático)")
    print("=" * 60)

    env_train = create_env(curriculum=True)
    env_eval = create_env(curriculum=False)
    model = create_model(env_train, tensorboard_log=TENSORBOARD_LOG)

    model = train(
        model,
        total_timesteps=200_000,
        eval_env=env_eval,
        model_save_path=MODEL_SAVE_PATH,
        log_path=LOG_PATH,
    )
    model.save(MODEL_SAVE_PATH + "exp3_final")
    print(f"\nModelo final guardado en {MODEL_SAVE_PATH}exp3_final.zip")

    env_random = create_env(curriculum=False)
    env_ppo = create_env(curriculum=False)
    best_model = PPO.load(MODEL_SAVE_PATH + "best_model", env=env_ppo, device="cpu")

    met_random = evaluate("random", env_random, n_episodios=100)
    met_ppo = evaluate(best_model, create_env(curriculum=False), n_episodios=100)

    print_results("Agente random — Exp 3 (100 episodios)", met_random)
    print_results("PPO entrenado — Exp 3 (100 episodios)", met_ppo)