"""
Visualización pygame — Experimento 2 (posición random en toda la cancha).

No modifica visualize.py: reutiliza todas sus funciones de dibujo, solo
cambia qué environment y qué modelo carga.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sys
from enviroments.basketballEnv import BasketballEnv
import visualize
from visualize import (
    run_visualization as _run_visualization_base,
    FPS,
)


def run_visualization_exp2(model_path="results/models_exp2/best_model", n_episodes=5, fps=FPS):
    """Igual que run_visualization de visualize.py, pero con random_start=True."""
    import pygame
    import time
    from stable_baselines3 import PPO
    from visualize import (
        court_to_px, draw_court, draw_trajectory, draw_player,
        draw_shot_feedback, draw_panel, draw_legend,
        WIN_W, WIN_H,
    )

    env = BasketballEnv(render_mode="human", random_start=True)
    model = PPO.load(model_path, env=env, device="cpu")

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Basketball RL — PPO Agent (Exp 2: random spawn)")
    clock = pygame.time.Clock()

    font_big = pygame.font.SysFont("Arial", 22, bold=False)
    font_med = pygame.font.SysFont("Arial", 17, bold=False)
    font_sm = pygame.font.SysFont("Arial", 12, bold=False)

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False

        reward_acc = 0.0
        tiros = 0
        anotados = 0
        trajectory = []
        shot_flash = None
        paused = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        pygame.quit(); sys.exit()
                    if event.key == pygame.K_SPACE:
                        paused = not paused

            if paused:
                clock.tick(FPS)
                continue

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            reward_acc += reward
            px, py = court_to_px(env.player_x, env.player_y)
            trajectory.append((px, py))

            if info["shot_taken"]:
                tiros += 1
                made = terminated
                if made:
                    anotados += 1
                shot_flash = (px, py, made, 6)

            draw_court(screen)
            draw_trajectory(screen, trajectory)

            if shot_flash:
                fx, fy, fmade, frames = shot_flash
                draw_shot_feedback(screen, fx, fy, fmade)
                shot_flash = (fx, fy, fmade, frames - 1) if frames > 1 else None

            draw_player(screen, px, py)
            draw_panel(screen, font_big, font_med, font_sm,
                       env.steps_taken,
                       info["dist_to_hoop"],
                       info["is_three_point"],
                       env._shot_probability(),
                       reward_acc, tiros, anotados)
            draw_legend(screen, font_sm)

            pygame.display.flip()
            clock.tick(fps)

        time.sleep(1.5)

    pygame.quit()


if __name__ == "__main__":
    run_visualization_exp2(model_path="results/models_exp2/best_model", n_episodes=5, fps=FPS)