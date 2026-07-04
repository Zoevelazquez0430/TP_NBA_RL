"""
visualizeFastbreak.py
========================

Visualización pygame para FastbreakEnv. Reutiliza draw_court /
court_to_px / meters_to_px de visualize.py (cancha y conversión de
coordenadas), pero el resto del dibujo es propio: 5 jugadores en vez
de 1, sin defensor, con pases en vez de tiros desde un solo punto.
No modifica visualize.py.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sys
import time
import pygame
from stable_baselines3 import PPO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fastbreakEnv import FastbreakEnv, N_PLAYERS, N_TEAMMATES, REWARD_TWO, REWARD_THREE

from visualize import (
    court_to_px, meters_to_px, draw_court,
    COURT_PX_W, COURT_PX_H, LEGEND_H,
    C_PLAYER, C_TEXT_MAIN, C_TEXT_MUTED, C_PANEL_BG, C_LEGEND_BG,
    C_SHOT_MISS, C_SHOT_MAKE, C_REWARD_POS, C_REWARD_NEG,
)

PANEL_W = 200
WIN_W = COURT_PX_W + PANEL_W
WIN_H = COURT_PX_H + LEGEND_H
FPS = 1

C_HANDLER = (59, 130, 246)     # azul -- quien tiene la pelota ahora
C_TEAMMATE = (203, 213, 225)   # gris claro -- compañeros sin la pelota
C_PASS_LINE = (250, 204, 21)   # amarillo -- línea de pase (flash)

ACTION_NAMES = {0: "mover arriba", 1: "mover abajo", 2: "mover adelante", 3: "mover atrás", 4: "TIRAR"}
for _rank in range(N_TEAMMATES):
    ACTION_NAMES[5 + _rank] = f"PASAR (rank {_rank})"

def _decision_context(env):
    """Prob. de tiro, zona y EV del handler y del mejor compañero disponible."""
    handler_idx = env.handler_idx
    prob_handler = env._shot_probability(handler_idx)
    zone_handler = "3pts" if env._is_three_point(handler_idx) else "2pts"
    reward_handler = REWARD_THREE if env._is_three_point(handler_idx) else REWARD_TWO
    ev_handler = prob_handler * reward_handler

    teammates = [(i, env._shot_probability(i)) for i in env._teammate_order()]
    best_idx, best_prob = max(teammates, key=lambda t: t[1])
    zone_best = "3pts" if env._is_three_point(best_idx) else "2pts"
    reward_best = REWARD_THREE if env._is_three_point(best_idx) else REWARD_TWO
    ev_best = best_prob * reward_best

    return handler_idx, prob_handler, zone_handler, ev_handler, best_idx, best_prob, zone_best, ev_best

def print_action_distribution(model, obs):
    """Muestra qué tan convencida está la red de cada acción en este estado."""
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    dist = model.policy.get_distribution(obs_tensor)
    probs = dist.distribution.probs.detach().cpu().numpy()[0]
    nombres = ["arriba", "abajo", "adelante", "atrás", "TIRAR",
               "pasar r0", "pasar r1", "pasar r2", "pasar r3"]
    for nombre, p in zip(nombres, probs):
        print(f"    {nombre:<12} {p:.3f}")

def draw_players(surface, positions, handler_idx, pass_line=None):
    if pass_line is not None:
        (x0, y0), (x1, y1) = pass_line[0]
        pygame.draw.line(surface, C_PASS_LINE, (x0, y0), (x1, y1), 2)

    for i, (x, y) in enumerate(positions):
        px, py = court_to_px(x, y)
        if i == handler_idx:
            pygame.draw.circle(surface, C_HANDLER, (px, py), 11)
            pygame.draw.circle(surface, (255, 255, 255), (px, py), 11, 2)
        else:
            pygame.draw.circle(surface, C_TEAMMATE, (px, py), 8)
            pygame.draw.circle(surface, (30, 41, 59), (px, py), 8, 1)


def draw_shot_feedback(surface, px, py, made):
    color = C_SHOT_MAKE if made else C_SHOT_MISS
    pygame.draw.circle(surface, color, (px, py), 16, 3)


def draw_panel(surface, font_big, font_med, font_sm, paso, dist_aro, prob_tiro,
               reward_acc, pases, tiros, anotados):
    x0 = COURT_PX_W
    pygame.draw.rect(surface, C_PANEL_BG, (x0, 0, PANEL_W, COURT_PX_H))

    def label(text, y, font=None, color=C_TEXT_MUTED):
        f = font or font_sm
        surf = f.render(text, True, color)
        surface.blit(surf, (x0 + 18, y))

    label("PASO", 20)
    label(str(paso), 42, font_big, C_TEXT_MAIN)

    label("DIST. AL ARO (con la pelota)", 90)
    label(f"{dist_aro:.1f}m", 112, font_big, C_TEXT_MAIN)

    label("PROB TIRO", 160)
    label(f"{prob_tiro:.2f}", 182, font_big, C_TEXT_MAIN)

    label("REWARD ACUM.", 230)
    color = C_REWARD_POS if reward_acc >= 0 else C_REWARD_NEG
    label(f"{reward_acc:.1f}", 252, font_big, color)

    label("PASES", 300)
    label(str(pases), 322, font_med, C_TEXT_MAIN)

    label("TIROS / ANOTADOS", 360)
    label(f"{tiros} / {anotados}", 382, font_med, C_TEXT_MAIN)


def draw_legend(surface, font_sm):
    y0 = COURT_PX_H
    pygame.draw.rect(surface, C_LEGEND_BG, (0, y0, WIN_W, LEGEND_H))

    def item(cx, cy, color, text, x_text):
        pygame.draw.circle(surface, color, (cx, cy), 7)
        surf = font_sm.render(text, True, C_TEXT_MUTED)
        surface.blit(surf, (x_text, cy - 7))

    item(20, y0 + 20, C_HANDLER, "tiene la pelota", 35)
    item(190, y0 + 20, C_TEAMMATE, "compañero", 205)
    surf = font_sm.render("línea amarilla = pase  ·  SPACE pausa  ·  ESC salir", True, C_TEXT_MUTED)
    surface.blit(surf, (330, y0 + 13))


def run_visualization_fastbreak(model_path="results/models/best_model", n_episodes=5, fps=FPS, log_decisions=True):
    env = FastbreakEnv(render_mode="human")
    model = PPO.load(model_path, env=env, device="cpu")

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Basketball RL — Fastbreak (5 jugadores, sin defensores)")
    clock = pygame.time.Clock()

    font_big = pygame.font.SysFont("Arial", 22, bold=False)
    font_med = pygame.font.SysFont("Arial", 17, bold=False)
    font_sm = pygame.font.SysFont("Arial", 12, bold=False)

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        reward_acc, pases, tiros, anotados = 0.0, 0, 0, 0
        shot_flash = None
        pass_line = None
        paused = False

        if log_decisions:
            print(f"\n{'='*70}\nEPISODIO {ep + 1}\n{'='*70}")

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

            prev_handler_pos = tuple(env.positions[env.handler_idx])

            if log_decisions:
                h_idx, prob_h, zone_h, ev_h, best_idx, prob_best, zone_best, ev_best = _decision_context(env)
                print_action_distribution(model, obs)

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            reward_acc += reward

            if info["pass_taken"]:
                pases += 1
                x0, y0 = court_to_px(*prev_handler_pos)
                x1, y1 = court_to_px(*env.positions[env.handler_idx])
                pass_line = (((x0, y0), (x1, y1)), 2)

            if info["shot_taken"]:
                tiros += 1
                made = terminated
                if made:
                    anotados += 1
                hx, hy = court_to_px(*env.positions[info["shooter_idx"]])
                shot_flash = (hx, hy, made, 6)

            if log_decisions:
                diff_prob = prob_h - prob_best
                diff_ev = ev_h - ev_best
                signo = "MÁS prob" if diff_prob >= 0 else "MENOS prob"
                signo_ev = "MEJOR EV" if diff_ev >= 0 else "PEOR EV"
                linea = (
                    f"  paso {env.steps_taken:>3} | handler={h_idx} [{zone_h}] prob={prob_h:.2f} EV={ev_h:.2f} "
                    f"| mejor_compañero={best_idx} [{zone_best}] prob={prob_best:.2f} EV={ev_best:.2f} "
                    f"({signo}, Δprob={diff_prob:+.2f} | {signo_ev}, ΔEV={diff_ev:+.2f}) "
                    f"-> acción: {ACTION_NAMES[int(action)]:<18} reward={reward:+.2f}"
                )
                if info["shot_taken"]:
                    linea += f"  [TIRO {'ANOTÓ ✓' if terminated else 'falló ✗'}]"
                if info["pass_taken"]:
                    resultado = "TURNOVER ✗" if info.get("turnover") else "ok ✓"
                    linea += f"  [PASE a {info['receiver_idx']} -> {resultado}]"
                print(linea)

            draw_court(screen)
            draw_players(screen, env.positions, env.handler_idx, pass_line)
            if pass_line:
                line, frames = pass_line
                pass_line = (line, frames - 1) if frames > 1 else None

            if shot_flash:
                fx, fy, fmade, frames = shot_flash
                draw_shot_feedback(screen, fx, fy, fmade)
                shot_flash = (fx, fy, fmade, frames - 1) if frames > 1 else None

            dist_aro = env._dist_to_hoop(env.handler_idx)
            prob_tiro = env._shot_probability(env.handler_idx)
            draw_panel(screen, font_big, font_med, font_sm, env.steps_taken,
                       dist_aro, prob_tiro, reward_acc, pases, tiros, anotados)
            draw_legend(screen, font_sm)

            pygame.display.flip()
            clock.tick(fps)

        if log_decisions:
            print(f"  --- fin episodio: reward_acc={reward_acc:.2f} | pases={pases} | tiros={tiros}/{anotados} anotados ---")
        time.sleep(1.5)

    pygame.quit()


if __name__ == "__main__":
    run_visualization_fastbreak(model_path="results/models/best_model", n_episodes=5, fps=FPS)