import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pygame
import sys
import time
import numpy as np

sys.path.append("environments")
from enviroments.basketballEnv import BasketballEnv, COURT_LENGTH, COURT_WIDTH, HOOP_X, HOOP_Y, THREE_POINT_RADIUS

COURT_PX_W = 600
COURT_PX_H = 380
PANEL_W = 160
LEGEND_H = 40
WIN_W = COURT_PX_W + PANEL_W
WIN_H = COURT_PX_H + LEGEND_H
FPS = 3

C_COURT       = (200, 145, 75)   # madera cancha
C_LINES       = (255, 255, 255)   # líneas blancas
C_PANEL_BG    = (15, 23, 42)   # panel oscuro
C_LEGEND_BG   = (10, 15, 28)
C_TEXT_MAIN   = (241, 245, 249)
C_TEXT_MUTED  = (148, 163, 184)
C_PLAYER      = (59, 130, 246)   # azul jugador
C_PLAYER_OUT  = (255, 255, 255)
C_HOOP        = (239, 68, 68)   # rojo aro
C_TRAJ        = (147, 197, 253)   # azul claro trayectoria
C_ZONE3       = (29, 78, 216)   # badge zona 3
C_ZONE2       = (21, 128, 61)   # badge zona 2
C_REWARD_POS  = (74, 222, 128)   # verde reward positivo
C_REWARD_NEG  = (248, 113, 113)   # rojo reward negativo
C_BAR_BG      = (51, 65, 85)
C_BAR_FILL    = (59, 130, 246)
C_SHOT_MISS   = (251, 191, 36)   # amarillo tiro fallido
C_SHOT_MAKE   = (74, 222, 128)   # verde tiro entrado


def court_to_px(x, y):
    """Convierte coordenadas del environment (metros) a píxeles en pantalla."""
    margin = 20
    px = int(margin + (x / COURT_LENGTH) * (COURT_PX_W - 2 * margin))
    py = int(margin + (1 - y / COURT_WIDTH) * (COURT_PX_H - 2 * margin))
    return px, py


def meters_to_px(meters):
    """Convierte una distancia en metros a píxeles (solo escala, no posición)."""
    margin = 20
    return int(meters / COURT_LENGTH * (COURT_PX_W - 2 * margin))

def draw_court(surface):
    """Dibuja la cancha con todas las líneas reglamentarias NBA."""
    surface.fill(C_COURT)
    margin = 20

    # Borde de la cancha
    pygame.draw.rect(surface, C_LINES,
                     (margin, margin, COURT_PX_W - 2*margin, COURT_PX_H - 2*margin), 2)

    # Línea de medio
    mid_x = COURT_PX_W // 2
    pygame.draw.line(surface, C_LINES, (mid_x, margin), (mid_x, COURT_PX_H - margin), 2)

    # Círculo central
    pygame.draw.circle(surface, C_LINES, (mid_x, COURT_PX_H // 2),
                       meters_to_px(1.8), 2)

    # ---- Zona izquierda (donde está el aro) ----
    hoop_px = court_to_px(HOOP_X, HOOP_Y)

    # Pintura (zona restringida)
    paint_w = meters_to_px(4.9)
    paint_h = meters_to_px(5.8)
    paint_x = margin
    paint_y = hoop_px[1] - paint_h // 2
    pygame.draw.rect(surface, C_LINES, (paint_x, paint_y, paint_w, paint_h), 2)

    # Semicírculo de tiro libre
    free_throw_x = margin + meters_to_px(5.8)
    free_throw_r = meters_to_px(1.8)
    pygame.draw.arc(surface, C_LINES,
                    (free_throw_x - free_throw_r, hoop_px[1] - free_throw_r,
                     free_throw_r * 2, free_throw_r * 2),
                    -np.pi/2, np.pi/2, 2)

    # Arco de 3 puntos
    three_r = meters_to_px(THREE_POINT_RADIUS)
    pygame.draw.arc(surface, C_LINES,
                    (hoop_px[0] - three_r, hoop_px[1] - three_r,
                     three_r * 2, three_r * 2),
                    -np.pi/2, np.pi/2, 2)
    # Líneas rectas del arco de 3 (corner 3)
    corner_y_top = hoop_px[1] - meters_to_px(6.6)
    corner_y_bot = hoop_px[1] + meters_to_px(6.6)
    pygame.draw.line(surface, C_LINES, (margin, corner_y_top),
                     (margin + meters_to_px(0.9), corner_y_top), 2)
    pygame.draw.line(surface, C_LINES, (margin, corner_y_bot),
                     (margin + meters_to_px(0.9), corner_y_bot), 2)

    # Aro
    pygame.draw.circle(surface, C_HOOP, hoop_px, 8, 2)
    pygame.draw.line(surface, C_HOOP, (margin, hoop_px[1]), hoop_px, 2)


def draw_trajectory(surface, trajectory):
    """Dibuja la trayectoria del jugador como línea punteada."""
    if len(trajectory) < 2:
        return
    for i in range(1, len(trajectory)):
        if i % 2 == 0:   # punteado: dibujamos uno sí, uno no
            pygame.draw.line(surface, C_TRAJ, trajectory[i-1], trajectory[i], 2)


def draw_player(surface, px, py):
    """Dibuja el círculo del jugador."""
    pygame.draw.circle(surface, C_PLAYER, (px, py), 12)
    pygame.draw.circle(surface, C_PLAYER_OUT, (px, py), 12, 2)


def draw_shot_feedback(surface, px, py, made):
    """Muestra un flash visual cuando el jugador tira."""
    color = C_SHOT_MAKE if made else C_SHOT_MISS
    pygame.draw.circle(surface, color, (px, py), 20, 3)


def draw_panel(surface, font_big, font_med, font_sm, step, dist, is_three,
               shot_prob, reward_acc, tiros, anotados):
    """Dibuja el panel de stats a la derecha de la cancha."""
    panel_x = COURT_PX_W
    pygame.draw.rect(surface, C_PANEL_BG, (panel_x, 0, PANEL_W, COURT_PX_H))

    cx = panel_x + PANEL_W // 2   # centro del panel
    y  = 20

    def label(text, yy):
        txt = font_sm.render(text, True, C_TEXT_MUTED)
        surface.blit(txt, (cx - txt.get_width()//2, yy))

    def value(text, yy, color=C_TEXT_MAIN, fnt=None):
        f = fnt or font_big
        txt = f.render(text, True, color)
        surface.blit(txt, (cx - txt.get_width()//2, yy))

    # Paso
    label("PASO", y);            y += 16
    value(str(step), y);         y += 36

    # Distancia al aro
    label("DIST ARO", y);        y += 16
    value(f"{dist:.1f}m", y, fnt=font_med); y += 30

    # Zona
    label("ZONA", y);            y += 16
    zone_color = C_ZONE3 if is_three else C_ZONE2
    zone_text  = "3 PTS" if is_three else "2 PTS"
    badge_w, badge_h = 64, 20
    pygame.draw.rect(surface, zone_color,
                     (cx - badge_w//2, y, badge_w, badge_h), border_radius=4)
    zt = font_sm.render(zone_text, True, C_TEXT_MAIN)
    surface.blit(zt, (cx - zt.get_width()//2, y + 4))
    y += 30

    # Probabilidad de tiro
    label("PROB TIRO", y);       y += 16
    value(f"{shot_prob:.2f}", y, fnt=font_med); y += 26
    # barra de probabilidad
    bar_w = 90
    pygame.draw.rect(surface, C_BAR_BG,
                     (cx - bar_w//2, y, bar_w, 7), border_radius=3)
    fill_w = int(bar_w * shot_prob)
    if fill_w > 0:
        pygame.draw.rect(surface, C_BAR_FILL,
                         (cx - bar_w//2, y, fill_w, 7), border_radius=3)
    y += 22

    # Reward acumulado
    label("REWARD", y);          y += 16
    r_color = C_REWARD_POS if reward_acc >= 0 else C_REWARD_NEG
    value(f"{reward_acc:.1f}", y, color=r_color, fnt=font_med); y += 30

    # Separador
    pygame.draw.line(surface, (51, 65, 85),
                     (panel_x + 16, y), (panel_x + PANEL_W - 16, y), 1)
    y += 12

    # Tiros / Anotados
    label("TIROS", y);           y += 16
    value(str(tiros), y);        y += 30
    label("ANOTADOS", y);        y += 16
    value(str(anotados), y, color=C_REWARD_POS); y += 30


def draw_legend(surface, font_sm):
    """Dibuja la leyenda en la parte inferior."""
    y_base = COURT_PX_H
    pygame.draw.rect(surface, C_LEGEND_BG, (0, y_base, WIN_W, LEGEND_H))

    items = [
        (C_PLAYER,    "jugador", "circle"),
        (C_HOOP,      "aro",     "circle"),
        (C_TRAJ,      "trayectoria", "line"),
        (C_ZONE3,     "zona 3",  "badge"),
        (C_ZONE2,     "zona 2",  "badge"),
        (None,        "SPACE pausa · ESC salir", "text"),
    ]

    x = 14
    y = y_base + LEGEND_H // 2

    for color, label_text, kind in items:
        if kind == "circle":
            pygame.draw.circle(surface, color, (x + 6, y), 6)
            pygame.draw.circle(surface, C_LINES, (x + 6, y), 6, 1)
            x += 14
        elif kind == "line":
            pygame.draw.line(surface, color, (x, y), (x + 18, y), 2)
            x += 20
        elif kind == "badge":
            pygame.draw.rect(surface, color, (x, y - 8, 36, 16), border_radius=3)
            x += 38
        elif kind == "text":
            x += 10

        txt = font_sm.render(label_text, True, C_TEXT_MUTED)
        surface.blit(txt, (x, y - txt.get_height()//2))
        x += txt.get_width() + 16


def run_visualization(model_path="results/models/best_model", n_episodes=5, fps=FPS):
    from stable_baselines3 import PPO

    # Cargamos el modelo ANTES de abrir la ventana de pygame: hacerlo
    # después genera un conflicto de librerías a bajo nivel (SDL + torch)
    # que termina en segmentation fault.
    env   = BasketballEnv(render_mode="human")
    model = PPO.load(model_path, env=env, device="cpu")

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Basketball RL — PPO Agent")
    clock = pygame.time.Clock()

    font_big = pygame.font.SysFont("Arial", 22, bold=False)
    font_med = pygame.font.SysFont("Arial", 17, bold=False)
    font_sm  = pygame.font.SysFont("Arial", 12, bold=False)

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done   = False

        reward_acc = 0.0
        tiros      = 0
        anotados   = 0
        trajectory = []
        shot_flash = None   # (px, py, made, frames_left)
        paused     = False

        while not done:
            # ---- Eventos ----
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

            # ---- Acción del agente ----
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            reward_acc += reward
            px, py = court_to_px(env.player_x, env.player_y)
            trajectory.append((px, py))

            if info["shot_taken"]:
                tiros += 1
                made = terminated   # solo termina si entró
                if made:
                    anotados += 1
                shot_flash = (px, py, made, 6)   # 6 frames de flash

            # ---- Dibujo ----
            draw_court(screen)
            draw_trajectory(screen, trajectory)

            # Flash de tiro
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
    run_visualization(model_path="results/models/best_model", n_episodes=5, fps=FPS)