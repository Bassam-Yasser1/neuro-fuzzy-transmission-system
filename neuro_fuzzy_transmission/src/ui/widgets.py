"""Mouse-driven widgets: buttons, toggles, sliders, segmented selectors, steppers and a text field.

Widgets are plain objects with ``handle_event(event) -> bool`` (True when the widget consumed
the event / changed) and ``draw(surface)``.  They never touch the simulation.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import pygame

from src.ui import theme as T


class Button:
    def __init__(self, rect: pygame.Rect, label: str, color: T.Color = T.PANEL_LIGHT, text_color: T.Color = T.TEXT,
                 size: int = 20, bold: bool = True, on_click: Optional[Callable[[], None]] = None,
                 enabled: bool = True, radius: int = 8) -> None:
        self.rect = pygame.Rect(rect)
        self.label = label
        self.color = color
        self.text_color = text_color
        self.size = size
        self.bold = bold
        self.on_click = on_click
        self.enabled = enabled
        self.radius = radius
        self.hover = False
        self.pressed = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.enabled:
            return False
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            self.pressed = True
            return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            was = self.pressed
            self.pressed = False
            if was and self.rect.collidepoint(event.pos):
                if self.on_click:
                    self.on_click()
                return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        color = self.color
        if not self.enabled:
            color = T.shade(color, 0.6)
        elif self.pressed:
            color = T.shade(color, 0.8)
        elif self.hover:
            color = T.shade(color, 1.2)
        pygame.draw.rect(surface, color, self.rect, border_radius=self.radius)
        pygame.draw.rect(surface, T.shade(color, 1.4), self.rect, width=1, border_radius=self.radius)
        tc = self.text_color if self.enabled else T.MUTED
        T.draw_text(surface, self.label, self.rect.center, self.size, tc, anchor="center", bold=self.bold)


class Toggle:
    """On/off switch with a label on the left."""

    def __init__(self, rect: pygame.Rect, label: str, value: bool = False,
                 on_change: Optional[Callable[[bool], None]] = None) -> None:
        self.rect = pygame.Rect(rect)
        self.label = label
        self.value = value
        self.on_change = on_change
        self.switch = pygame.Rect(self.rect.right - 64, self.rect.centery - 14, 64, 28)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            self.value = not self.value
            if self.on_change:
                self.on_change(self.value)
            return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        T.draw_text(surface, self.label, (self.rect.x, self.rect.centery), 20, T.TEXT, anchor="midleft")
        back = T.GREEN if self.value else T.PANEL_LIGHT
        pygame.draw.rect(surface, back, self.switch, border_radius=14)
        pygame.draw.rect(surface, T.BORDER, self.switch, width=1, border_radius=14)
        kx = self.switch.right - 14 if self.value else self.switch.x + 14
        pygame.draw.circle(surface, T.WHITE, (kx, self.switch.centery), 11)
        T.draw_text(surface, "ON" if self.value else "OFF", (self.switch.x - 10, self.rect.centery), 16,
                    T.MUTED, anchor="midright")


class Slider:
    """Horizontal slider for a value in [minimum, maximum]; drag anywhere on the track."""

    def __init__(self, rect: pygame.Rect, minimum: float, maximum: float, value: float, label: str = "",
                 on_change: Optional[Callable[[float], None]] = None, fmt: Callable[[float], str] = lambda v: f"{v:.0f}",
                 color: T.Color = T.ACCENT) -> None:
        self.rect = pygame.Rect(rect)
        self.min, self.max = float(minimum), float(maximum)
        self.value = min(self.max, max(self.min, float(value)))
        self.label = label
        self.on_change = on_change
        self.fmt = fmt
        self.color = color
        self.dragging = False

    def _set_from_x(self, x: int) -> None:
        t = (x - self.rect.x) / max(1, self.rect.w)
        new = self.min + (self.max - self.min) * min(1.0, max(0.0, t))
        if new != self.value:
            self.value = new
            if self.on_change:
                self.on_change(self.value)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.inflate(0, 16).collidepoint(event.pos):
            self.dragging = True
            self._set_from_x(event.pos[0])
            return True
        if event.type == pygame.MOUSEMOTION and self.dragging:
            self._set_from_x(event.pos[0])
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self.dragging:
            self.dragging = False
            return True
        return False

    @property
    def fraction(self) -> float:
        return (self.value - self.min) / (self.max - self.min) if self.max > self.min else 0.0

    def draw(self, surface: pygame.Surface) -> None:
        if self.label:
            T.draw_text(surface, self.label, (self.rect.x, self.rect.y - 8), 18, T.TEXT, anchor="bottomleft")
            T.draw_text(surface, self.fmt(self.value), (self.rect.right, self.rect.y - 8), 18, T.MUTED,
                        anchor="bottomright")
        track = pygame.Rect(self.rect.x, self.rect.centery - 4, self.rect.w, 8)
        T.draw_bar(surface, track, self.fraction, self.color)
        kx = self.rect.x + int(self.rect.w * self.fraction)
        pygame.draw.circle(surface, T.WHITE, (kx, self.rect.centery), 10)
        pygame.draw.circle(surface, self.color, (kx, self.rect.centery), 10, width=2)


class Segmented:
    """A row of mutually exclusive options (road, driving mode, speed unit ...)."""

    def __init__(self, rect: pygame.Rect, options: Sequence[Tuple[str, str]], value: str,
                 on_change: Optional[Callable[[str], None]] = None, colors: Optional[dict] = None) -> None:
        self.rect = pygame.Rect(rect)
        self.options = list(options)                 # (key, label)
        self.value = value
        self.on_change = on_change
        self.colors = colors or {}
        n = max(1, len(self.options))
        w = self.rect.w // n
        self.cells = [pygame.Rect(self.rect.x + i * w, self.rect.y, w, self.rect.h) for i in range(n)]

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for (key, _), cell in zip(self.options, self.cells):
                if cell.collidepoint(event.pos):
                    if key != self.value:
                        self.value = key
                        if self.on_change:
                            self.on_change(key)
                    return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, T.PANEL_LIGHT, self.rect, border_radius=8)
        for (key, label), cell in zip(self.options, self.cells):
            if key == self.value:
                color = self.colors.get(key, T.ACCENT)
                pygame.draw.rect(surface, color, cell.inflate(-4, -4), border_radius=6)
                T.draw_text(surface, label, cell.center, 19, T.BLACK, anchor="center", bold=True)
            else:
                T.draw_text(surface, label, cell.center, 19, T.TEXT, anchor="center")
        pygame.draw.rect(surface, T.BORDER, self.rect, width=1, border_radius=8)


class TextInput:
    """Single-line text field: click to focus, type (TEXTINPUT events), Backspace, Enter submits."""

    def __init__(self, rect: pygame.Rect, value: str = "", max_length: int = 20, placeholder: str = "",
                 on_submit: Optional[Callable[[str], None]] = None) -> None:
        self.rect = pygame.Rect(rect)
        self.value = value
        self.max_length = max_length
        self.placeholder = placeholder
        self.on_submit = on_submit
        self.focused = False
        self._blink = 0.0

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.focused = self.rect.collidepoint(event.pos)
            return self.focused
        if not self.focused:
            return False
        if event.type == pygame.TEXTINPUT:
            text = "".join(ch for ch in event.text if ch.isprintable())
            self.value = (self.value + text)[: self.max_length]
            return True
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_BACKSPACE:
                self.value = "" if event.mod & pygame.KMOD_CTRL else self.value[:-1]
                return True
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if self.on_submit:
                    self.on_submit(self.value)
                return True
            if event.key == pygame.K_ESCAPE:
                self.focused = False
                return True
            return event.key not in (pygame.K_F11,)      # swallow typing keys while focused
        return False

    def update(self, dt: float) -> None:
        self._blink = (self._blink + dt) % 1.0

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, T.PANEL_LIGHT, self.rect, border_radius=8)
        pygame.draw.rect(surface, T.ACCENT if self.focused else T.BORDER, self.rect, width=2 if self.focused else 1,
                         border_radius=8)
        pos = (self.rect.x + 14, self.rect.centery)
        if self.value:
            end_x = T.draw_text(surface, self.value, pos, 22, T.TEXT, anchor="midleft").right
        else:
            T.draw_text(surface, self.placeholder, pos, 20, T.MUTED, anchor="midleft")
            end_x = pos[0]
        if self.focused and self._blink < 0.55:
            pygame.draw.line(surface, T.TEXT, (end_x + 2, self.rect.y + 10), (end_x + 2, self.rect.bottom - 10), 2)
        T.draw_text(surface, f"{len(self.value)}/{self.max_length}", (self.rect.right - 12, self.rect.centery), 14,
                    T.MUTED, anchor="midright")


class Stepper:
    """Integer value with -/+ buttons (and larger +/-5 steps)."""

    def __init__(self, rect: pygame.Rect, value: int, minimum: int, maximum: int, suffix: str = "",
                 on_change: Optional[Callable[[int], None]] = None) -> None:
        self.rect = pygame.Rect(rect)
        self.value, self.min, self.max = int(value), int(minimum), int(maximum)
        self.suffix = suffix
        self.on_change = on_change
        h = self.rect.h
        self.buttons: List[Tuple[Button, int]] = []
        specs = [("-5", -5), ("-1", -1), ("+1", +1), ("+5", +5)]
        xs = [self.rect.x, self.rect.x + h + 6, self.rect.right - 2 * h - 6, self.rect.right - h]
        for (label, delta), x in zip(specs, xs):
            self.buttons.append((Button(pygame.Rect(x, self.rect.y, h, h), label, size=18), delta))

    def _apply(self, delta: int) -> None:
        new = min(self.max, max(self.min, self.value + delta))
        if new != self.value:
            self.value = new
            if self.on_change:
                self.on_change(new)

    def handle_event(self, event: pygame.event.Event) -> bool:
        for button, delta in self.buttons:
            before = button.pressed
            if button.handle_event(event) and event.type == pygame.MOUSEBUTTONUP and before:
                self._apply(delta)
                return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        for button, delta in self.buttons:
            button.enabled = self.min <= self.value + delta <= self.max or (
                (delta < 0 and self.value > self.min) or (delta > 0 and self.value < self.max))
            button.draw(surface)
        T.draw_text(surface, f"{self.value}{self.suffix}", self.rect.center, 26, T.TEXT, anchor="center", bold=True)
