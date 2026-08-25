"""
Pygame UI widget toolkit — lightweight controls for settings panels.

Provides: Label, Button, Checkbox, TextInput, Dropdown, Slider, TabPage.
All widgets use the same (screen, x, y, width, height, font) layout contract.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pygame


# ── colour palette ──────────────────────────────────────────────────────────

class Colors:
    BG = (40, 42, 48)
    PANEL = (48, 51, 58)
    PANEL_HOVER = (56, 59, 67)
    TEXT = (220, 222, 228)
    TEXT_DIM = (148, 153, 162)
    TEXT_ACCENT = (255, 205, 124)
    BORDER = (68, 72, 80)
    BORDER_FOCUS = (97, 175, 239)
    INPUT_BG = (35, 37, 42)
    INPUT_TEXT = (230, 232, 238)
    BTN_BG = (55, 60, 68)
    BTN_HOVER = (66, 72, 82)
    BTN_PRIMARY = (44, 106, 193)
    BTN_PRIMARY_HOVER = (55, 122, 214)
    CHECK_ON = (97, 175, 239)
    CHECK_OFF = (68, 72, 80)
    DROPDOWN_BG = (35, 37, 42)
    DROPDOWN_HOVER = (55, 60, 68)
    SLIDER_TRACK = (68, 72, 80)
    SLIDER_KNOB = (97, 175, 239)
    TAB_ACTIVE = (56, 59, 67)
    TAB_INACTIVE = (40, 42, 48)
    TAB_HOVER = (50, 53, 62)
    SCROLL_TRACK = (35, 37, 42)
    SCROLL_KNOB = (68, 72, 80)


# ── base widget ─────────────────────────────────────────────────────────────

class Widget:
    """Base for all UI widgets."""

    def __init__(self, x: int, y: int, width: int, height: int):
        self.rect = pygame.Rect(x, y, width, height)
        self.visible = True
        self.enabled = True

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Return True if the event was consumed."""
        return False

    def draw(self, screen: pygame.Surface) -> None:
        ...

    def contains(self, point: tuple[int, int]) -> bool:
        return self.visible and self.rect.collidepoint(point)


# ── label ───────────────────────────────────────────────────────────────────

class Label(Widget):
    def __init__(
        self,
        x: int, y: int, width: int, height: int,
        text: str = "",
        font: pygame.font.Font | None = None,
        color: tuple[int, int, int] = Colors.TEXT,
        align: str = "left",
    ):
        super().__init__(x, y, width, height)
        self._text = text
        self._font = font or pygame.font.SysFont("Bahnschrift", 14)
        self._color = color
        self._align = align

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        self._text = str(value)

    def draw(self, screen: pygame.Surface) -> None:
        if not self.visible:
            return
        surf = self._font.render(self._text, True, self._color)
        if self._align == "right":
            x = self.rect.right - surf.get_width()
        elif self._align == "center":
            x = self.rect.centerx - surf.get_width() // 2
        else:
            x = self.rect.x
        y = self.rect.centery - surf.get_height() // 2
        screen.blit(surf, (x, y))


# ── button ──────────────────────────────────────────────────────────────────

class Button(Widget):
    def __init__(
        self,
        x: int, y: int, width: int, height: int,
        text: str = "",
        font: pygame.font.Font | None = None,
        primary: bool = False,
        on_click: Callable[[], None] | None = None,
    ):
        super().__init__(x, y, width, height)
        self._text = text
        self._font = font or pygame.font.SysFont("Bahnschrift", 14, bold=True)
        self._primary = primary
        self._on_click = on_click
        self._hovered = False
        self._pressed = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.visible or not self.enabled:
            return False
        if event.type == pygame.MOUSEMOTION:
            self._hovered = self.contains(event.pos)
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.contains(event.pos):
                self._pressed = True
                return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self._pressed and self.contains(event.pos):
                self._pressed = False
                if self._on_click:
                    self._on_click()
                return True
            self._pressed = False
        return False

    def draw(self, screen: pygame.Surface) -> None:
        if not self.visible:
            return
        if self._primary:
            bg = Colors.BTN_PRIMARY_HOVER if self._hovered else Colors.BTN_PRIMARY
        else:
            bg = Colors.BTN_HOVER if self._hovered else Colors.BTN_BG
        if self._pressed:
            bg = tuple(max(0, c - 15) for c in bg)
        pygame.draw.rect(screen, bg, self.rect, border_radius=4)
        surf = self._font.render(self._text, True, Colors.TEXT)
        screen.blit(
            surf,
            (self.rect.centerx - surf.get_width() // 2, self.rect.centery - surf.get_height() // 2),
        )


# ── checkbox ────────────────────────────────────────────────────────────────

class Checkbox(Widget):
    def __init__(
        self,
        x: int, y: int,
        text: str = "",
        font: pygame.font.Font | None = None,
        checked: bool = False,
        on_change: Callable[[bool], None] | None = None,
    ):
        super().__init__(x, y, 20, 20)
        self._text = text
        self._font = font or pygame.font.SysFont("Bahnschrift", 14)
        self._checked = checked
        self._on_change = on_change

    @property
    def checked(self) -> bool:
        return self._checked

    @checked.setter
    def checked(self, value: bool) -> None:
        self._checked = bool(value)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.visible or not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.contains(event.pos):
                self._checked = not self._checked
                if self._on_change:
                    self._on_change(self._checked)
                return True
        return False

    def draw(self, screen: pygame.Surface) -> None:
        if not self.visible:
            return
        color = Colors.CHECK_ON if self._checked else Colors.CHECK_OFF
        pygame.draw.rect(screen, color, self.rect, border_radius=3)
        if self._checked:
            # Checkmark.
            cx, cy = self.rect.centerx, self.rect.centery
            pygame.draw.line(screen, (255, 255, 255), (cx - 5, cy), (cx - 1, cy + 4), width=2)
            pygame.draw.line(screen, (255, 255, 255), (cx - 1, cy + 4), (cx + 5, cy - 3), width=2)
        if self._text:
            label_width = 0
            for word in self._text.split():
                w = self._font.size(word)[0]
                if w > label_width:
                    label_width = w
            text_surf = self._font.render(self._text, True, Colors.TEXT)
            screen.blit(text_surf, (self.rect.right + 8, self.rect.centery - text_surf.get_height() // 2))


# ── text input ──────────────────────────────────────────────────────────────

class TextInput(Widget):
    def __init__(
        self,
        x: int, y: int, width: int, height: int,
        text: str = "",
        font: pygame.font.Font | None = None,
        on_change: Callable[[str], None] | None = None,
        numeric: bool = False,
    ):
        super().__init__(x, y, width, height)
        self._text = str(text)
        self._font = font or pygame.font.SysFont("Bahnschrift", 14)
        self._on_change = on_change
        self._numeric = numeric
        self._focused = False
        self._cursor_visible = True
        self._cursor_timer = 0.0

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        self._text = str(value)

    @property
    def float_value(self) -> float:
        try:
            return float(self._text)
        except (ValueError, TypeError):
            return 0.0

    @float_value.setter
    def float_value(self, value: float) -> None:
        self._text = f"{value}"
        self._on_change and self._on_change(self._text)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.visible or not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._focused = self.contains(event.pos)
            self._cursor_timer = 0.0
            return self._focused
        if event.type == pygame.KEYDOWN and self._focused:
            if event.key == pygame.K_RETURN or event.key == pygame.K_TAB:
                self._focused = False
                return True
            elif event.key == pygame.K_BACKSPACE:
                self._text = self._text[:-1]
                self._on_change and self._on_change(self._text)
                return True
            elif event.key == pygame.K_DELETE:
                self._text = ""
                self._on_change and self._on_change(self._text)
                return True
            else:
                ch = event.unicode
                if ch and (not self._numeric or ch.isdigit() or ch in ".-eE"):
                    self._text += ch
                    self._on_change and self._on_change(self._text)
                return True
        return False

    def draw(self, screen: pygame.Surface) -> None:
        if not self.visible:
            return
        bg = Colors.INPUT_BG
        border = Colors.BORDER_FOCUS if self._focused else Colors.BORDER
        pygame.draw.rect(screen, bg, self.rect, border_radius=3)
        pygame.draw.rect(screen, border, self.rect, width=1, border_radius=3)
        # Draw text with padding.
        pad_x = 6
        display_text = self._text if self._text else " "
        # Trim text if too wide.
        while self._font.size(display_text)[0] > self.rect.width - pad_x * 2 and len(display_text) > 1:
            display_text = display_text[1:]
        text_surf = self._font.render(display_text, True, Colors.INPUT_TEXT)
        screen.blit(text_surf, (self.rect.x + pad_x, self.rect.centery - text_surf.get_height() // 2))
        # Cursor.
        if self._focused:
            self._cursor_timer += 1 / 60.0
            self._cursor_visible = int(self._cursor_timer * 2) % 2 == 0
            if self._cursor_visible:
                cx = self.rect.x + pad_x + self._font.size(display_text)[0]
                pygame.draw.line(
                    screen,
                    Colors.INPUT_TEXT,
                    (cx, self.rect.y + 4),
                    (cx, self.rect.bottom - 4),
                    width=2,
                )


# ── dropdown ────────────────────────────────────────────────────────────────

class Dropdown(Widget):
    def __init__(
        self,
        x: int, y: int, width: int, height: int,
        choices: list[str] | tuple[str, ...] = (),
        selected: str = "",
        font: pygame.font.Font | None = None,
        on_change: Callable[[str], None] | None = None,
    ):
        super().__init__(x, y, width, height)
        self._choices = list(choices)
        self._selected = selected if selected in self._choices else (choices[0] if choices else "")
        self._font = font or pygame.font.SysFont("Bahnschrift", 14)
        self._on_change = on_change
        self._open = False
        self._hovered_idx = -1
        self._item_height = max(height, 22)
        self._max_display = 8

    @property
    def selected(self) -> str:
        return self._selected

    @selected.setter
    def selected(self, value: str) -> None:
        if value in self._choices:
            self._selected = value

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.visible or not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._open:
                # Check if click inside the dropdown list.
                list_rect = pygame.Rect(
                    self.rect.x, self.rect.bottom,
                    self.rect.width,
                    min(len(self._choices), self._max_display) * self._item_height,
                )
                if list_rect.collidepoint(event.pos):
                    idx = (event.pos[1] - self.rect.bottom) // self._item_height
                    if 0 <= idx < len(self._choices):
                        self._selected = self._choices[idx]
                        self._on_change and self._on_change(self._selected)
                self._open = False
                return True
            else:
                if self.contains(event.pos):
                    self._open = True
                    return True
        elif event.type == pygame.MOUSEMOTION and self._open:
            dy = event.pos[1] - self.rect.bottom
            self._hovered_idx = dy // self._item_height if 0 <= dy < min(len(self._choices), self._max_display) * self._item_height else -1
        return False

    def draw(self, screen: pygame.Surface) -> None:
        if not self.visible:
            return
        # Main button.
        bg = Colors.DROPDOWN_HOVER if self._open else Colors.DROPDOWN_BG
        pygame.draw.rect(screen, bg, self.rect, border_radius=3)
        pygame.draw.rect(screen, Colors.BORDER, self.rect, width=1, border_radius=3)
        display_text = self._selected if self._selected else "Select..."
        text_surf = self._font.render(display_text, True, Colors.INPUT_TEXT)
        screen.blit(text_surf, (self.rect.x + 6, self.rect.centery - text_surf.get_height() // 2))
        # Dropdown arrow.
        arrow_cx = self.rect.right - 14
        arrow_cy = self.rect.centery
        pygame.draw.polygon(
            screen, Colors.TEXT_DIM,
            [(arrow_cx - 4, arrow_cy - 2), (arrow_cx + 4, arrow_cy - 2), (arrow_cx, arrow_cy + 3)],
        )
        # Drop-down list.
        if self._open and self._choices:
            count = min(len(self._choices), self._max_display)
            list_rect = pygame.Rect(self.rect.x, self.rect.bottom, self.rect.width, count * self._item_height)
            pygame.draw.rect(screen, Colors.DROPDOWN_BG, list_rect, border_radius=3)
            pygame.draw.rect(screen, Colors.BORDER, list_rect, width=1, border_radius=3)
            for i in range(count):
                item_rect = pygame.Rect(
                    list_rect.x, list_rect.y + i * self._item_height,
                    list_rect.width, self._item_height,
                )
                if i == self._hovered_idx:
                    pygame.draw.rect(screen, Colors.DROPDOWN_HOVER, item_rect)
                item_text = self._choices[i]
                item_surf = self._font.render(item_text, True, Colors.INPUT_TEXT)
                screen.blit(item_surf, (item_rect.x + 6, item_rect.centery - item_surf.get_height() // 2))


# ── slider ──────────────────────────────────────────────────────────────────

class Slider(Widget):
    def __init__(
        self,
        x: int, y: int, width: int, height: int,
        min_val: float = 0.0, max_val: float = 100.0,
        value: float = 0.0,
        font: pygame.font.Font | None = None,
        on_change: Callable[[float], None] | None = None,
    ):
        super().__init__(x, y, width, height)
        self._min = float(min_val)
        self._max = float(max_val)
        self._value = float(value)
        self._font = font or pygame.font.SysFont("Bahnschrift", 12)
        self._on_change = on_change
        self._dragging = False

    @property
    def value(self) -> float:
        return self._value

    @value.setter
    def value(self, v: float) -> None:
        self._value = max(self._min, min(self._max, float(v)))

    def _pos_to_val(self, px: int) -> float:
        ratio = (px - self.rect.x - 8) / max(1, self.rect.width - 16)
        return self._min + ratio * (self._max - self._min)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.visible or not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.contains(event.pos):
                self._dragging = True
                self._value = max(self._min, min(self._max, self._pos_to_val(event.pos[0])))
                self._on_change and self._on_change(self._value)
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._dragging = False
        elif event.type == pygame.MOUSEMOTION and self._dragging:
            self._value = max(self._min, min(self._max, self._pos_to_val(event.pos[0])))
            self._on_change and self._on_change(self._value)
            return True
        return False

    def draw(self, screen: pygame.Surface) -> None:
        if not self.visible:
            return
        # Track.
        track_rect = pygame.Rect(self.rect.x + 8, self.rect.centery - 2, self.rect.width - 16, 4)
        pygame.draw.rect(screen, Colors.SLIDER_TRACK, track_rect, border_radius=2)
        # Knob.
        ratio = (self._value - self._min) / max(1e-6, self._max - self._min)
        knob_x = int(self.rect.x + 8 + ratio * (self.rect.width - 16))
        pygame.draw.circle(screen, Colors.SLIDER_KNOB, (knob_x, self.rect.centery), 6)
        # Value label.
        label = f"{self._value:.1f}"
        surf = self._font.render(label, True, Colors.TEXT)
        screen.blit(surf, (knob_x - surf.get_width() // 2, self.rect.y - surf.get_height() - 2))


# ── tab page ────────────────────────────────────────────────────────────────

class TabPage:
    """A single page for the TabBar container."""

    def __init__(self, title: str, widgets: list[Widget] | None = None):
        self.title = title
        self.widgets: list[Widget] = list(widgets or [])


class TabBar(Widget):
    """Horizontal tab bar with page switching."""

    def __init__(
        self,
        x: int, y: int, width: int, height: int,
        pages: list[TabPage] | None = None,
        font: pygame.font.Font | None = None,
        on_switch: Callable[[int], None] | None = None,
    ):
        super().__init__(x, y, width, height)
        self._pages = pages or []
        self._current = 0
        self._font = font or pygame.font.SysFont("Bahnschrift", 14, bold=True)
        self._on_switch = on_switch
        # Tab heights are computed per-draw.

    @property
    def current_page(self) -> int:
        return self._current

    @current_page.setter
    def current_page(self, idx: int) -> None:
        if 0 <= idx < len(self._pages):
            self._current = idx
            self._on_switch and self._on_switch(idx)

    def add_page(self, page: TabPage) -> None:
        self._pages.append(page)

    @property
    def current_widgets(self) -> list[Widget]:
        if self._pages and 0 <= self._current < len(self._pages):
            return self._pages[self._current].widgets
        return []

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.visible:
            return False
        # First, let current page widgets handle the event.
        for w in self.current_widgets:
            if w.handle_event(event):
                return True
        # Then check tab clicks.
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            tab_w = self.rect.width // max(1, len(self._pages))
            for i, _ in enumerate(self._pages):
                tab_rect = pygame.Rect(self.rect.x + i * tab_w, self.rect.y, tab_w, 30)
                if tab_rect.collidepoint(event.pos):
                    if self._current != i:
                        self._current = i
                        self._on_switch and self._on_switch(i)
                    return True
        return False

    def draw(self, screen: pygame.Surface) -> None:
        if not self.visible:
            return
        tab_w = self.rect.width // max(1, len(self._pages))
        tab_h = 30
        for i, page in enumerate(self._pages):
            tab_rect = pygame.Rect(self.rect.x + i * tab_w, self.rect.y, tab_w, tab_h)
            if i == self._current:
                pygame.draw.rect(screen, Colors.TAB_ACTIVE, tab_rect, border_radius=0)
                # Bottom line erased for active tab.
            else:
                pygame.draw.rect(screen, Colors.TAB_INACTIVE, tab_rect, border_radius=0)
            # Draw tab text.
            surf = self._font.render(page.title, True, Colors.TEXT_ACCENT if i == self._current else Colors.TEXT_DIM)
            screen.blit(surf, (tab_rect.centerx - surf.get_width() // 2, tab_rect.centery - surf.get_height() // 2))
            # Border between tabs.
            if i > 0:
                pygame.draw.line(screen, Colors.BORDER, (tab_rect.x, tab_rect.y + 4), (tab_rect.x, tab_rect.bottom - 4))
        # Bottom line under tabs.
        line_y = self.rect.y + tab_h
        pygame.draw.line(screen, Colors.BORDER, (self.rect.x, line_y), (self.rect.right, line_y))
        # Content area.
        content_rect = pygame.Rect(self.rect.x, line_y + 1, self.rect.width, self.rect.height - tab_h - 1)
        pygame.draw.rect(screen, Colors.PANEL, content_rect)
        for w in self.current_widgets:
            w.draw(screen)


# ── scroll area ─────────────────────────────────────────────────────────────

class ScrollArea:
    """Scrollable container for widgets that exceed the visible area."""

    def __init__(self, x: int, y: int, width: int, height: int):
        self.rect = pygame.Rect(x, y, width, height)
        self.visible = True
        self._scroll_y = 0
        self._content_height = 0
        self._widgets: list[Widget] = []

    @property
    def widgets(self) -> list[Widget]:
        return self._widgets

    @widgets.setter
    def widgets(self, value: list[Widget]) -> None:
        self._widgets = list(value)
        self._update_content_height()
        self._scroll_y = 0

    def _update_content_height(self) -> None:
        max_y = 0
        for w in self._widgets:
            max_y = max(max_y, w.rect.bottom)
        self._content_height = max_y + 20

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.visible:
            return False
        # Scroll wheel.
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 4:  # Scroll up.
                self._scroll_y = max(0, self._scroll_y - 30)
                return True
            elif event.button == 5:  # Scroll down.
                max_scroll = max(0, self._content_height - self.rect.height)
                self._scroll_y = min(max_scroll, self._scroll_y + 30)
                return True
        # Forward events to widgets with offset.
        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP):
            adj_event = self._adjust_event(event)
            if adj_event:
                for w in self._widgets:
                    if w.visible and w.contains((adj_event.pos[0], adj_event.pos[1] + self._scroll_y)):
                        if w.handle_event(adj_event):
                            return True
        return False

    def _adjust_event(self, event: pygame.event.Event) -> pygame.event.Event | None:
        """Adjust mouse events to account for scroll offset."""
        if hasattr(event, "pos"):
            # Create adjusted position dict.
            attrs = dict(event.__dict__)
            attrs["pos"] = (event.pos[0], event.pos[1] + self._scroll_y)
            # Reconstruct using event type.
            try:
                return pygame.event.Event(event.type, attrs)
            except Exception:
                return event
        return event

    def draw(self, screen: pygame.Surface) -> None:
        if not self.visible:
            return
        # Clip to scroll area.
        clip_rect = screen.get_clip()
        screen.set_clip(self.rect)
        screen.fill(Colors.PANEL, self.rect)
        # Draw widgets with offset.
        for w in self._widgets:
            if not w.visible:
                continue
            if w.rect.bottom - self._scroll_y < self.rect.top or w.rect.top - self._scroll_y > self.rect.bottom:
                continue
            # Temporarily offset widget rects for drawing.
            orig_y = w.rect.y
            w.rect.y -= self._scroll_y
            w.draw(screen)
            w.rect.y = orig_y
        screen.set_clip(clip_rect)
        # Scrollbar.
        if self._content_height > self.rect.height:
            scrollbar_w = 8
            visible_ratio = self.rect.height / max(1, self._content_height)
            knob_h = max(20, int(visible_ratio * self.rect.height))
            knob_y = self.rect.y + int((self._scroll_y / max(1, self._content_height - self.rect.height)) * (self.rect.height - knob_h))
            sb_rect = pygame.Rect(self.rect.right - scrollbar_w, self.rect.y, scrollbar_w, self.rect.height)
            pygame.draw.rect(screen, Colors.SCROLL_TRACK, sb_rect)
            knob_rect = pygame.Rect(sb_rect.x, knob_y, scrollbar_w, knob_h)
            pygame.draw.rect(screen, Colors.SCROLL_KNOB, knob_rect, border_radius=4)
