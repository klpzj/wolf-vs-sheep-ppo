from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Dict

import numpy as np

from wvs_ppo.config import EnvConfig, RenderConfig


# Fixed reference viewport dimensions — independent of world size.
REF_WORLD_WIDTH = 600
REF_WORLD_HEIGHT = 600
SIDEBAR_WIDTH = 280
WINDOW_WIDTH = REF_WORLD_WIDTH + SIDEBAR_WIDTH
WINDOW_HEIGHT = REF_WORLD_HEIGHT


class PygameViewer:
    def __init__(self, env_config: EnvConfig, render_config: RenderConfig | None = None):
        import pygame

        self.pygame = pygame
        self.env_config = env_config
        self.render_config = render_config or RenderConfig()
        pygame.init()
        pygame.font.init()

        self.world_width = int(env_config.width)
        self.world_height = int(env_config.height)

        # Compute uniform scale so the entire world fits in the game area.
        self.game_area_w = REF_WORLD_WIDTH
        self.game_area_h = REF_WORLD_HEIGHT
        self.scale = min(
            self.game_area_w / max(1, self.world_width),
            self.game_area_h / max(1, self.world_height),
        )
        # Center offset for non-square maps.
        self.offset_x = (self.game_area_w - self.world_width * self.scale) / 2.0
        self.offset_y = (self.game_area_h - self.world_height * self.scale) / 2.0

        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Wolf vs Sheep PPO - Game")
        self.clock = pygame.time.Clock()
        self.title_font = pygame.font.SysFont("Bahnschrift", 20, bold=True)
        self.font = pygame.font.SysFont("Bahnschrift", 15)
        self.small_font = pygame.font.SysFont("Bahnschrift", 13)
        self.tiny_font = pygame.font.SysFont("Bahnschrift", 11)
        self.closed = False
        self.show_help = True
        self.trails: dict[str, list[tuple[float, float]]] = {"wolf": [], "sheep": []}

    def close(self) -> None:
        if not self.closed:
            self.pygame.quit()
            self.closed = True

    def reset_trails(self) -> None:
        self.trails = {"wolf": [], "sheep": []}

    def poll_events(self) -> set[str]:
        commands: set[str] = set()
        for event in self.pygame.event.get():
            if event.type == self.pygame.QUIT:
                self.close()
                commands.add("quit")
            elif event.type == self.pygame.KEYDOWN:
                if event.key == self.pygame.K_ESCAPE:
                    self.close()
                    commands.add("quit")
                elif event.key == self.pygame.K_SPACE:
                    commands.add("toggle_pause")
                elif event.key == self.pygame.K_r:
                    commands.add("reset")
                elif event.key in (self.pygame.K_EQUALS, self.pygame.K_PLUS, self.pygame.K_KP_PLUS):
                    commands.add("fps_up")
                elif event.key in (self.pygame.K_MINUS, self.pygame.K_KP_MINUS):
                    commands.add("fps_down")
                elif event.key == self.pygame.K_h:
                    self.show_help = not self.show_help
                elif event.key == self.pygame.K_t:
                    self.render_config.show_trails = not bool(self.render_config.show_trails)
                    if not self.render_config.show_trails:
                        self.reset_trails()
                elif event.key == self.pygame.K_y:
                    self.render_config.show_rays = not bool(self.render_config.show_rays)
        return commands

    def poll_quit(self) -> bool:
        return "quit" in self.poll_events()

    def action_from_keyboard(self, role: str) -> np.ndarray:
        keys = self.pygame.key.get_pressed()
        if role == "wolf":
            return _keyboard_action(
                keys,
                self.pygame.K_LEFT,
                self.pygame.K_RIGHT,
                self.pygame.K_UP,
                self.pygame.K_DOWN,
            )
        return _keyboard_action(
            keys,
            self.pygame.K_a,
            self.pygame.K_d,
            self.pygame.K_w,
            self.pygame.K_s,
        )

    def set_fps(self, fps: int) -> None:
        self.render_config.fps = max(5, min(240, int(fps)))

    # ------------------------------------------------------------------ helpers

    def _sx(self, x: float) -> int:
        """Map a world x-coordinate to screen x (game area)."""
        return int(self.offset_x + x * self.scale)

    def _sy(self, y: float) -> int:
        """Map a world y-coordinate to screen y (game area)."""
        return int(self.offset_y + y * self.scale)

    def _sr(self, r: float) -> int:
        """Scale a world radius to screen pixels."""
        return max(1, int(r * self.scale))

    # ------------------------------------------------------------------ draw

    def draw(
        self,
        render_state: Dict[str, object],
        info_text: str = "",
        stats: Mapping[str, object] | None = None,
    ) -> None:
        if self.closed:
            return
        pg = self.pygame
        stats = stats or {}

        self._record_trails(render_state)
        self._draw_world_background()
        if bool(self.render_config.show_trails):
            self._draw_trails()
        if bool(self.render_config.show_rays):
            self._draw_rays(render_state)

        for obs in render_state["obstacles"]:
            self._draw_obstacle(obs)

        self._draw_entity(render_state["sheep"], "sheep")
        self._draw_entity(render_state["wolf"], "wolf")
        self._draw_world_border()
        self._draw_hud(info_text, stats)

        pg.display.flip()
        self.clock.tick(int(self.render_config.fps))

    def _draw_world_background(self) -> None:
        pg = self.pygame
        bg = self.render_config.background_color

        # Fill entire screen with background first.
        self.screen.fill(bg)

        # Game area background.
        game_rect = (0, 0, self.game_area_w, self.game_area_h)
        self.screen.fill((240, 239, 234), game_rect)

        # Subtle grid lines.
        grid_step_w = 50
        grid_step_h = 50
        for i in range(0, self.world_width + 1, grid_step_w):
            sx = self._sx(float(i))
            color = (230, 228, 216) if (i // grid_step_w) % 2 == 0 else (218, 216, 203)
            pg.draw.line(self.screen, color, (sx, 0), (sx, self.game_area_h))
        for i in range(0, self.world_height + 1, grid_step_h):
            sy = self._sy(float(i))
            color = (230, 228, 216) if (i // grid_step_h) % 2 == 0 else (218, 216, 203)
            pg.draw.line(self.screen, color, (0, sy), (self.game_area_w, sy))

        # Warm vignette overlay.
        overlay = pg.Surface((self.game_area_w, self.game_area_h), pg.SRCALPHA)
        pg.draw.circle(overlay, (255, 245, 205, 28), (0, 0), 240)
        pg.draw.circle(overlay, (178, 120, 68, 18), (self.game_area_w, self.game_area_h), 260)
        self.screen.blit(overlay, (0, 0))

    def _draw_world_border(self) -> None:
        pg = self.pygame
        x0 = self._sx(0)
        y0 = self._sy(0)
        x1 = self._sx(float(self.world_width))
        y1 = self._sy(float(self.world_height))
        pg.draw.rect(self.screen, (76, 69, 56), (x0, y0, x1 - x0, y1 - y0), width=3)

    def _draw_obstacle(self, obstacle: object) -> None:
        pg = self.pygame
        x, y = self._sx(float(obstacle.pos[0])), self._sy(float(obstacle.pos[1]))
        r = self._sr(float(obstacle.radius))
        pg.draw.circle(self.screen, (88, 83, 78), (x + 2, y + 3), r)
        pg.draw.circle(self.screen, (124, 118, 111), (x, y), r)
        pg.draw.circle(self.screen, (164, 158, 148), (x - r // 3, y - r // 3), max(2, r // 3))

    def _draw_entity(self, entity: object, role: str) -> None:
        pg = self.pygame
        x, y = self._sx(float(entity.pos[0])), self._sy(float(entity.pos[1]))
        radius_raw = float(entity.radius)
        radius = max(self._sr(radius_raw * 2.1), 6 if role == "wolf" else 5)
        body = (224, 68, 57) if role == "wolf" else (80, 195, 116)
        ring = (113, 28, 32) if role == "wolf" else (33, 112, 69)
        glow = (255, 84, 70, 72) if role == "wolf" else (93, 221, 139, 72)

        glow_surface = pg.Surface((radius * 6, radius * 6), pg.SRCALPHA)
        pg.draw.circle(glow_surface, glow, (radius * 3, radius * 3), radius * 3)
        self.screen.blit(glow_surface, (x - radius * 3, y - radius * 3))

        pg.draw.circle(self.screen, (52, 47, 42), (x + 2, y + 3), radius)
        pg.draw.circle(self.screen, body, (x, y), radius)
        pg.draw.circle(self.screen, ring, (x, y), radius, width=2)

        speed = math.hypot(float(entity.vel[0]), float(entity.vel[1]))
        if speed > 0.05:
            end = (int(x + float(entity.vel[0]) * 3.0 * self.scale), int(y + float(entity.vel[1]) * 3.0 * self.scale))
            pg.draw.line(self.screen, ring, (x, y), end, width=3)
            pg.draw.circle(self.screen, ring, end, 3)

        label = "WOLF" if role == "wolf" else "SHEEP"
        surf = self.tiny_font.render(label, True, ring)
        self.screen.blit(surf, (x - surf.get_width() // 2, y - radius - 18))

    def _draw_trails(self) -> None:
        pg = self.pygame
        surface = pg.Surface((self.game_area_w, self.game_area_h), pg.SRCALPHA)
        colors = {"wolf": (217, 63, 54), "sheep": (64, 174, 99)}
        for role, points in self.trails.items():
            if len(points) < 2:
                continue
            color = colors[role]
            for idx, point in enumerate(points):
                alpha = int(25 + 150 * (idx + 1) / len(points))
                r = 2 if role == "sheep" else 3
                sx = self._sx(point[0])
                sy = self._sy(point[1])
                pg.draw.circle(surface, (*color, alpha), (sx, sy), r)
            pts = [(self._sx(x), self._sy(y)) for x, y in points]
            pg.draw.lines(surface, (*color, 80), False, pts, width=2)
        self.screen.blit(surface, (0, 0))

    def _draw_rays(self, render_state: Mapping[str, object]) -> None:
        rays = render_state.get("rays")
        if not isinstance(rays, Mapping):
            return
        pg = self.pygame
        surface = pg.Surface((self.game_area_w, self.game_area_h), pg.SRCALPHA)
        for role, color in (("wolf", (219, 65, 57, 52)), ("sheep", (55, 180, 100, 48))):
            entity = render_state[role]
            ray_info = rays.get(role)
            if not isinstance(ray_info, Mapping):
                continue
            distances = ray_info.get("distances")
            if not isinstance(distances, Iterable):
                continue
            distances = list(distances)
            if not distances:
                continue
            start_wx = float(entity.pos[0])
            start_wy = float(entity.pos[1])
            sx = self._sx(start_wx)
            sy = self._sy(start_wy)
            for idx, distance in enumerate(distances):
                angle = 2.0 * math.pi * idx / len(distances)
                end_wx = start_wx + math.cos(angle) * float(distance)
                end_wy = start_wy + math.sin(angle) * float(distance)
                ex = self._sx(end_wx)
                ey = self._sy(end_wy)
                pg.draw.line(surface, color, (sx, sy), (ex, ey), width=1)
        self.screen.blit(surface, (0, 0))

    def _draw_hud(self, info_text: str, stats: Mapping[str, object]) -> None:
        pg = self.pygame
        x0 = self.game_area_w
        width = SIDEBAR_WIDTH

        panel = pg.Rect(x0, 0, width, self.game_area_h)
        pg.draw.rect(self.screen, (32, 35, 38), panel)
        pg.draw.rect(self.screen, (55, 60, 64), panel, width=1)

        y = 20
        line_height = 24
        y = self._text("Wolf vs Sheep", x0 + 16, y, self.title_font, (255, 239, 197), width - 32)
        y = self._text("PPO Game GUI", x0 + 16, y + 2, self.small_font, (183, 195, 204), width - 32)
        y += 12

        y = self._section("Match", x0, y)
        match_lines = [
            ("Mode", stats.get("mode", "-")),
            ("Episode", stats.get("episode", "-")),
            ("Status", stats.get("status", "running")),
            ("Step", stats.get("step", "-")),
            ("FPS", stats.get("fps", self.render_config.fps)),
        ]
        y = self._key_values(match_lines, x0, y)

        y = self._section("Score", x0, y + 6)
        score_lines = [
            ("Wolf return", _fmt(stats.get("wolf_return", 0.0))),
            ("Sheep return", _fmt(stats.get("sheep_return", 0.0))),
            ("Distance", _fmt(stats.get("distance", 0.0))),
            ("Last result", stats.get("last_result", "-")),
        ]
        y = self._key_values(score_lines, x0, y)

        y = self._section("Actors", x0, y + 6)
        actor_lines = [
            ("Wolf", stats.get("wolf_actor", "-")),
            ("Sheep", stats.get("sheep_actor", "-")),
            ("Wolf action", stats.get("wolf_action", "-")),
            ("Sheep action", stats.get("sheep_action", "-")),
        ]
        y = self._key_values(actor_lines, x0, y)

        if self.show_help:
            y = self._section("Controls", x0, y + 6)
            controls = [
                "Wolf: arrow keys",
                "Sheep: W A S D",
                "Space: pause/resume",
                "R: reset episode",
                "+/-: change FPS",
                "Y: rays, T: trails, H: help",
                "Esc: quit",
            ]
            for line in controls:
                y = self._text(line, x0 + 16, y, self.small_font, (214, 222, 226), width - 32)
        else:
            y = self._text("Press H to show controls", x0 + 16, y + 8, self.small_font, (162, 171, 177), width - 32)

        if info_text:
            self._text(info_text, x0 + 16, self.game_area_h - 36, self.tiny_font, (174, 181, 185), width - 32)

    def _section(self, title: str, x0: int, y: int) -> int:
        pg = self.pygame
        pg.draw.line(self.screen, (78, 87, 92), (x0 + 16, y), (x0 + SIDEBAR_WIDTH - 16, y))
        y += 6
        return self._text(title.upper(), x0 + 16, y, self.small_font, (255, 205, 124), SIDEBAR_WIDTH - 32) + 2

    def _key_values(self, lines: Iterable[tuple[str, object]], x0: int, y: int) -> int:
        for key, value in lines:
            self._text(str(key), x0 + 16, y, self.small_font, (158, 168, 174), 100)
            y = self._text(str(value), x0 + 116, y, self.small_font, (238, 241, 237), SIDEBAR_WIDTH - 132)
        return y

    def _text(self, text: str, x: int, y: int, font: object, color: tuple[int, int, int], max_width: int) -> int:
        for line in _wrap_text(str(text), font, max_width):
            surf = font.render(line, True, color)
            self.screen.blit(surf, (x, y))
            y += surf.get_height() + 2
        return y

    def _record_trails(self, render_state: Mapping[str, object]) -> None:
        if not bool(self.render_config.show_trails):
            return
        max_len = max(2, int(self.render_config.trail_length))
        for role in ("wolf", "sheep"):
            entity = render_state[role]
            point = (float(entity.pos[0]), float(entity.pos[1]))
            trail = self.trails[role]
            if not trail or math.hypot(trail[-1][0] - point[0], trail[-1][1] - point[1]) >= 0.75:
                trail.append(point)
            if len(trail) > max_len:
                del trail[: len(trail) - max_len]

    def set_background_color(self, color: tuple[int, int, int]) -> None:
        self.render_config.background_color = color


def _fmt(value: object) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _keyboard_action(keys: object, left_key: int, right_key: int, up_key: int, down_key: int) -> np.ndarray:
    x = float(keys[right_key]) - float(keys[left_key])
    y = float(keys[down_key]) - float(keys[up_key])
    action = np.array([x, y], dtype=np.float32)
    norm = float(np.linalg.norm(action))
    if norm > 1.0:
        action /= norm
    return action


def _wrap_text(text: str, font: object, max_width: int) -> list[str]:
    if max_width <= 0:
        return [text]
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if font.size(candidate)[0] <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines
