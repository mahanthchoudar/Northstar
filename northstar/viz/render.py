"""pygame renderers for the simulator, the viewer and the dashboard.

Rendering lives outside the training process on purpose: training never touches
pygame, and visualisation is a read-only consumer of checkpoints and metrics.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import pygame

from northstar.sim.geometry import obb_corners
from northstar.sim.mapgen import GameMap
from northstar.sim.world import World

BACKGROUND = (18, 20, 26)
FLOOR = (32, 36, 46)
WALL = (96, 108, 130)
WALL_EDGE = (140, 156, 184)
GOAL = (54, 196, 128)
GOAL_EDGE = (120, 240, 170)
CAR = (86, 160, 246)
CAR_NOSE = (230, 240, 255)
CAR_CRASH = (232, 78, 78)
TEXT = (226, 232, 240)
TEXT_DIM = (148, 163, 184)
ACCENT = (250, 204, 21)
RAY = (70, 210, 220)
GRID = (44, 50, 62)


class Viewport:
    """Maps world coordinates (metres, y up) to a screen rectangle."""

    def __init__(self, rect: pygame.Rect, map_width: float, map_height: float) -> None:
        self.rect = pygame.Rect(rect)
        self.map_width = float(map_width)
        self.map_height = float(map_height)
        self.scale = min(self.rect.width / self.map_width, self.rect.height / self.map_height)
        self.offset_x = self.rect.x + (self.rect.width - self.map_width * self.scale) * 0.5
        self.offset_y = self.rect.y + (self.rect.height - self.map_height * self.scale) * 0.5

    def point(self, x: float, y: float) -> Tuple[int, int]:
        return (
            int(round(self.offset_x + x * self.scale)),
            int(round(self.offset_y + (self.map_height - y) * self.scale)),
        )

    def points(self, points: Sequence[Sequence[float]]) -> List[Tuple[int, int]]:
        return [self.point(float(px), float(py)) for px, py in points]

    def length(self, value: float) -> int:
        return max(1, int(round(value * self.scale)))


class WorldRenderer:
    """Draws one map, car, sensor fan and goal into a rectangle."""

    def __init__(
        self,
        rect: pygame.Rect,
        game_map: GameMap,
        show_rays: bool = True,
        show_trail: bool = True,
        show_grid: bool = False,
    ) -> None:
        self.viewport = Viewport(rect, game_map.width, game_map.height)
        self.map = game_map
        self.show_rays = show_rays
        self.show_trail = show_trail
        self.show_grid = show_grid
        self.font_small = pygame.font.SysFont("menlo,consolas,monospace", 12)
        self.font_label = pygame.font.SysFont("menlo,consolas,monospace", 13, bold=True)
        self.trail: List[Tuple[float, float]] = []

    def reset_trail(self) -> None:
        self.trail = []

    def draw(
        self,
        surface: pygame.Surface,
        world: World,
        sensor_distances: Optional[Sequence[float]] = None,
        title: str = "",
        hud_lines: Sequence[str] = (),
        status: str = "",
        label_color: Tuple[int, int, int] = TEXT,
        crashed: bool = False,
        success: bool = False,
        paused: bool = False,
    ) -> None:
        vp = self.viewport
        pygame.draw.rect(surface, FLOOR, vp.rect)

        if self.show_grid:
            for gx in range(0, int(self.map.width) + 1, 8):
                pygame.draw.line(surface, GRID, vp.point(gx, 0), vp.point(gx, self.map.height))
            for gy in range(0, int(self.map.height) + 1, 8):
                pygame.draw.line(surface, GRID, vp.point(0, gy), vp.point(self.map.width, gy))

        # Walls
        for x0, y0, x1, y1 in self.map.walls:
            top_left = vp.point(x0, y1)
            bottom_right = vp.point(x1, y0)
            rect = pygame.Rect(
                top_left[0],
                top_left[1],
                max(1, bottom_right[0] - top_left[0]),
                max(1, bottom_right[1] - top_left[1]),
            )
            pygame.draw.rect(surface, WALL, rect)
            pygame.draw.rect(surface, WALL_EDGE, rect, 1)

        # Goal
        goal_center = vp.point(*self.map.goal)
        radius = vp.length(self.map.goal_radius)
        pygame.draw.circle(surface, GOAL, goal_center, radius, 0)
        pygame.draw.circle(surface, GOAL_EDGE, goal_center, radius, 2)
        pygame.draw.circle(surface, GOAL_EDGE, goal_center, max(2, radius // 3), 0)

        # Sensor rays
        if self.show_rays and sensor_distances is not None and len(sensor_distances):
            angles = world.sensors.rel_angles + world.state.heading
            origin = vp.point(world.state.x, world.state.y)
            for angle, distance in zip(angles, sensor_distances):
                end = vp.point(
                    world.state.x + math.cos(float(angle)) * float(distance),
                    world.state.y + math.sin(float(angle)) * float(distance),
                )
                pygame.draw.line(surface, RAY, origin, end, 1)

        # Trail
        if self.show_trail:
            position = (world.state.x, world.state.y)
            if not self.trail or math.dist(position, self.trail[-1]) > 0.35:
                self.trail.append(position)
                if len(self.trail) > 600:
                    self.trail.pop(0)
            if len(self.trail) > 1:
                pygame.draw.lines(surface, (60, 76, 110), False, vp.points(self.trail), 2)

        # Car
        corners = obb_corners(
            world.state.x,
            world.state.y,
            world.state.heading,
            world.car_cfg.length,
            world.car_cfg.width,
        )
        color = CAR_CRASH if crashed else (GOAL_EDGE if success else CAR)
        pygame.draw.polygon(surface, color, vp.points(corners))
        nose = [
            world.state.x + math.cos(world.state.heading) * world.car_cfg.length * 0.5,
            world.state.y + math.sin(world.state.heading) * world.car_cfg.length * 0.5,
        ]
        pygame.draw.line(
            surface, CAR_NOSE, vp.point(world.state.x, world.state.y), vp.point(*nose), 2
        )

        # Labels and HUD
        if title:
            text = self.font_label.render(title, True, label_color)
            surface.blit(text, (vp.rect.x + 6, vp.rect.y + 5))
        y = vp.rect.y + 22 if title else vp.rect.y + 6
        for line in hud_lines:
            rendered = self.font_small.render(str(line), True, TEXT_DIM)
            surface.blit(rendered, (vp.rect.x + 6, y))
            y += 14
        if status:
            rendered = self.font_label.render(status, True, ACCENT)
            position = (vp.rect.right - rendered.get_width() - 8, vp.rect.y + 5)
            surface.blit(rendered, position)
        if paused:
            rendered = self.font_label.render("PAUSED", True, ACCENT)
            surface.blit(
                rendered,
                (vp.rect.centerx - rendered.get_width() // 2, vp.rect.y + 5),
            )
        pygame.draw.rect(surface, (58, 66, 82), vp.rect, 1)


def draw_text(
    surface: pygame.Surface,
    text: str,
    position: Tuple[int, int],
    size: int = 14,
    color: Tuple[int, int, int] = TEXT,
    bold: bool = False,
    mono: bool = True,
) -> None:
    family = "menlo,consolas,monospace" if mono else "helvetica,arial"
    font = pygame.font.SysFont(family, size, bold=bold)
    surface.blit(font.render(text, True, color), position)


def draw_panel(
    surface: pygame.Surface, rect: pygame.Rect, title: str = "", border: Tuple[int, int, int] = (58, 66, 82)
) -> None:
    pygame.draw.rect(surface, (26, 30, 38), rect)
    pygame.draw.rect(surface, border, rect, 1)
    if title:
        draw_text(surface, title, (rect.x + 8, rect.y + 6), size=12, color=TEXT_DIM, bold=True)


def draw_sparkline(
    surface: pygame.Surface,
    rect: pygame.Rect,
    values: Sequence[float],
    color: Tuple[int, int, int] = ACCENT,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    fill: bool = True,
) -> None:
    clean = [float(v) for v in values if v is not None and float(v) == float(v)]
    if len(clean) < 2:
        draw_text(surface, "waiting for data", (rect.x + 8, rect.centery), size=11, color=TEXT_DIM)
        return
    low = min(clean) if minimum is None else minimum
    high = max(clean) if maximum is None else maximum
    if high - low < 1e-9:
        high = low + 1.0
    step = rect.width / max(1, len(clean) - 1)
    points = [
        (
            int(rect.x + i * step),
            int(rect.bottom - (value - low) / (high - low) * (rect.height - 4) - 2),
        )
        for i, value in enumerate(clean)
    ]
    if fill and len(points) > 2:
        polygon = points + [(points[-1][0], rect.bottom), (points[0][0], rect.bottom)]
        pygame.draw.polygon(surface, (color[0] // 5, color[1] // 5, color[2] // 5), polygon)
    pygame.draw.lines(surface, color, False, points, 2)
    draw_text(
        surface,
        f"{clean[-1]:.2f}",
        (rect.right - 46, rect.y - 1),
        size=11,
        color=color,
        bold=True,
    )
