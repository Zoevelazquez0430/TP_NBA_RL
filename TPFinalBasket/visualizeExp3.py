"""
Visualización pygame — Experimento 3 (random spawn + defensor estático).

No modifica visualize.py: reutiliza todas sus funciones de dibujo para
cancha/jugador/panel, y agrega acá mismo (sin tocar el archivo genérico)
el dibujo del defensor y de su radio de contest.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sys
import time
import pygame
from stable_baselines3 import PPO

from enviroments.basketballEnv import BasketballEnv, CONTEST_SIGMOID_MIDPOINT
from visualize import (
    court_to_px, meters_to_px, draw_court, draw_trajectory, draw_player,
    draw_shot_feedback, draw_panel, draw_legend,
    WIN_W, WIN_H, FPS,
)

C_DEFENDER = (168, 85, 247)   # violeta, distinto de jugador/aro/feedback


def draw_defender(surface, dx, dy):
    """Dibuja al defensor y un anillo de referencia del radio de contest."""
    contest_r_px = meters_to_px(CONTEST_SIGMOID_MIDPOINT)
    pygame.draw.circle(surface, C_DEFENDER, (dx, dy), contest_r_px, 1)  # anillo de referencia
    pygame.draw.circle(surface, C_DEFENDER, (dx, dy), 12)
    pygame.draw.circle(surface, (255, 255, 255), (dx, dy), 12, 2)


def run_visualization_exp3(model_path="results/models_exp3/best_model", n_episodes=5, fps=FPS):
    env = BasketballEnv(render_mode="human", random_start=True, static_defender=True)
    model = PPO.load(model_path, env=env, device="cpu")

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Basketball RL — PPO Agent (Exp 3: defensor estático)")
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

        dpx, dpy = court_to_px(env.defender_x, env.defender_y)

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
            draw_defender(screen, dpx, dpy)   # defensor fijo, se dibuja siempre en la misma posición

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
    run_visualization_exp3(model_path="results/models_exp3/best_model", n_episodes=5, fps=FPS)