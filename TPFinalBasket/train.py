import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
import sys
sys.path.append("environments")
from enviroments.basketballEnv import BasketballEnv


def create_env(monitor=True, seed = 42):
    """Crea una instancia del environment, opcionalmente con Monitor."""
    env = BasketballEnv()
    env.reset(seed=seed)
    return Monitor(env) if monitor else env

def create_model(env, learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99, ent_coef=0.005, net_arch=None, tensorboard_log="./results/tensorboard/", seed=42):
    """
    Crea un modelo PPO con MlpPolicy.
    Todos los hiperparámetros tienen defaults razonables para este environment.

    net_arch: lista con el tamaño de cada capa oculta de la red (ej. [128, 128]).
    Si es None, usa el default de SB3 ([64, 64]).
    """
    policy_kwargs = dict(net_arch=net_arch) if net_arch is not None else None

    return PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        ent_coef=ent_coef,
        policy_kwargs=policy_kwargs,
        verbose=0,
        tensorboard_log=tensorboard_log,
        device="cpu",
        seed=seed,
    )

def train(model, total_timesteps=100_000, eval_env=None, eval_freq=10_000, n_eval_episodes=10, model_save_path="./results/models/", log_path="./results/logs/"):
    """
    Entrena el modelo PPO.
    Si se pasa eval_env, agrega un EvalCallback que guarda el mejor modelo.
    Devuelve el modelo entrenado.
    """
    callback = None
    if eval_env is not None:
        callback = EvalCallback(
            eval_env,
            best_model_save_path=model_save_path,
            log_path=log_path,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
            render=False,
            verbose=0,
        )
 
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=True,
    )
    return model

def evaluate(model, env, n_episodios=100, deterministic=True, seed=42):
    """
    Evalúa el modelo sobre n_episodios y devuelve un dict con métricas.
 
    Retorna:
        {
            "rewards":   lista de rewards totales por episodio,
            "anotados":  lista de 0/1 si anotó en el episodio,
            "pasos":     lista de pasos por episodio,
            "reward_mean": float,
            "reward_std":  float,
            "pct_anotados": float (0-100),
            "pasos_mean":  float,
        }
    """
    rewards, anotados, pasos = [], [], []
 
    for i in range(n_episodios):
        obs, _ = env.reset(seed=seed + i if seed is not None else None)
        done = False
        r_ep, anotado, paso = 0, 0, 0
 
        while not done:
            if model == "random":
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
 
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            r_ep  += reward
            paso  += 1
            if terminated:
                anotado = 1
 
        rewards.append(r_ep)
        anotados.append(anotado)
        pasos.append(paso)
 
    return {
        "rewards":      rewards,
        "anotados":     anotados,
        "pasos":        pasos,
        "reward_mean":  float(np.mean(rewards)),
        "reward_std":   float(np.std(rewards)),
        "pct_anotados": float(np.mean(anotados) * 100),
        "pasos_mean":   float(np.mean(pasos)),
    }

def print_results(nombre, metricas):
    import sys
    out = (
        f"\n{nombre}\n"
        f"  Reward promedio     : {metricas['reward_mean']:.2f} +/- {metricas['reward_std']:.2f}\n"
        f"  % episodios anotados: {metricas['pct_anotados']:.1f}%\n"
        f"  Pasos promedio      : {metricas['pasos_mean']:.1f}\n"
    )
    sys.__stdout__.write(out)
    sys.__stdout__.flush()

if __name__ == "__main__":
    print("=" * 60)
    print("Entrenamiento PPO — Experimento 1 (posición fija)")
    print("=" * 60)

    env      = create_env()
    eval_env = create_env()
    model = create_model(env, net_arch=[128, 128])

    model = train(
        model,
        total_timesteps=100_000,
        eval_env=eval_env,
        model_save_path="./results/models/",
        log_path="./results/logs/",
    )
    model.save("results/models/ppo_basketball_final")
    print("\nModelo final guardado en results/models/ppo_basketball_final.zip")

    env_eval = create_env()
    best = PPO.load("results/models/best_model", env=env_eval, device="cpu")

    met_random = evaluate("random", create_env(), n_episodios=100)
    met_ppo    = evaluate(best, create_env(), n_episodios=100)

    print_results("Agente random", met_random)
    print_results("PPO entrenado", met_ppo)