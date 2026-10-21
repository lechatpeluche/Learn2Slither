"""Terminal vision and optional Pygame rendering, without policy logic."""

from __future__ import annotations

from learn2slither.types import (
    BoardSnapshot,
    CellKind,
    Direction,
    Position,
    StepResult,
)
from learn2slither.interpreter import State, VisibleCell


class UserQuit(RuntimeError):
    """Raised when the user closes the visualization window."""


class Display:
    """Render human-visible snapshots and the agent's permitted rays."""

    _MINIMUM_WINDOW_WIDTH = 420
    _FPS = {"slow": 2, "normal": 8, "fast": 30}
    _COLORS = {
        CellKind.EMPTY: (24, 27, 33),
        CellKind.BODY: (92, 196, 112),
        CellKind.GREEN: (44, 220, 80),
        CellKind.RED: (235, 73, 73),
    }

    def __init__(
        self,
        *,
        visual: bool = True,
        terminal: bool = True,
        speed: str = "normal",
        step_by_step: bool = False,
    ) -> None:
        if speed not in self._FPS:
            raise ValueError(f"unknown visual speed: {speed}")
        self._visual = visual
        self._terminal = terminal
        self._pygame = None
        self._speed = speed
        self._step_by_step = step_by_step
        self._cell_size = 36
        self._screen = None
        self._clock = None
        self._font = None
        self._title_font = None
        self._board_offset_x = 0
        self._session_text = ""
        self._learning = False
        if visual:
            import pygame

            self._pygame = pygame
            pygame.init()
            self._clock = pygame.time.Clock()

    def begin(
        self,
        snapshot: BoardSnapshot,
        *,
        session_index: int,
        total_sessions: int,
        learning: bool,
    ) -> None:
        mode = "training" if learning else "evaluation"
        if self._terminal:
            print(
                f"Session {session_index}/{total_sessions} "
                f"({mode}, board {snapshot.board_size}x{snapshot.board_size})"
            )
        if not self._visual:
            return
        pygame = self._pygame
        board_pixels = snapshot.board_size * self._cell_size
        width = max(board_pixels, self._MINIMUM_WINDOW_WIDTH)
        self._board_offset_x = (width - board_pixels) // 2
        self._screen = pygame.display.set_mode((width, board_pixels + 52))
        pygame.display.set_caption("Learn2Slither")
        self._font = pygame.font.Font(None, 25)
        self._title_font = pygame.font.Font(None, 42)
        self._learning = learning
        mode = "train" if learning else "eval"
        self._session_text = (
            f"{mode} {session_index}/{total_sessions}"
        )
        self._draw_lobby(snapshot)
        self._present_interstitial(300)
        self._draw(snapshot, None)

    def decision(
        self,
        snapshot: BoardSnapshot,
        state: State,
        action: Direction,
    ) -> None:
        if self._terminal:
            print(render_decision(state, action))
            print(f"Step: {snapshot.steps}  Length: {snapshot.length}")
        if not self._visual:
            return
        self._draw(snapshot, action)
        if self._step_by_step:
            self._wait_for_step()
        else:
            self._handle_events()
            self._clock.tick(self._FPS[self._speed])

    def transition(self, result: StepResult) -> None:
        if self._visual and result.terminated:
            self._draw(result.after, result.action)

    def end(self, snapshot: BoardSnapshot, *, truncated: bool = False,
            reason: str | None = None) -> None:
        terminal_reason = snapshot.termination_reason
        result = (terminal_reason.value if terminal_reason else
                  reason or ("truncated" if truncated else "stopped"))
        if self._terminal:
            print(
                f"Game over: {result}; steps={snapshot.steps}; "
                f"length={snapshot.length}; max_length={snapshot.max_length}"
            )
        if self._visual:
            self._draw_results(snapshot, result)
            self._present_interstitial(750)

    def close(self) -> None:
        if self._pygame is not None:
            self._pygame.quit()

    def _draw(
        self,
        snapshot: BoardSnapshot,
        action: Direction | None,
    ) -> None:
        if self._screen is None or self._font is None:
            raise RuntimeError("renderer has not begun an episode")
        pygame = self._pygame
        self._screen.fill((15, 17, 21))
        for row in range(snapshot.board_size):
            for column in range(snapshot.board_size):
                kind = snapshot.cell_at(Position(row, column))
                rect = pygame.Rect(
                    self._board_offset_x + column * self._cell_size,
                    row * self._cell_size + 52,
                    self._cell_size,
                    self._cell_size,
                )
                pygame.draw.rect(self._screen, self._COLORS[kind], rect)
                pygame.draw.rect(self._screen, (50, 54, 62), rect, 1)
        if snapshot.head is not None:
            rect = pygame.Rect(
                (
                    self._board_offset_x
                    + snapshot.head.column * self._cell_size
                    + 7
                ),
                snapshot.head.row * self._cell_size + 59,
                self._cell_size - 14,
                self._cell_size - 14,
            )
            pygame.draw.rect(self._screen, (244, 248, 255), rect)
        action_text = action.name if action is not None else "-"
        labels = (
            f"{self._session_text}  step {snapshot.steps}",
            f"len {snapshot.length}  max {snapshot.max_length}  action {action_text}",
        )
        for index, label in enumerate(labels):
            self._screen.blit(
                self._font.render(label, True, (235, 239, 247)),
                (8, 5 + index * 23),
            )
        pygame.display.flip()

    def _draw_lobby(self, snapshot: BoardSnapshot) -> None:
        pygame = self._pygame
        self._screen.fill((15, 17, 21))
        self._draw_centered_title("Learn2Slither", 70)
        mode = "Training" if self._learning else "Frozen evaluation"
        rows = (
            self._session_text,
            f"Mode: {mode}",
            f"Board: {snapshot.board_size}x{snapshot.board_size}",
            f"Speed: {self._speed}",
            (
                "Controls: Space / Right / Enter"
                if self._step_by_step
                else "Playback starts automatically"
            ),
        )
        self._draw_centered_rows(rows, start_y=140)
        pygame.display.flip()

    def _draw_results(self, snapshot: BoardSnapshot, result: str) -> None:
        pygame = self._pygame
        self._screen.fill((15, 17, 21))
        self._draw_centered_title("Session results", 65)
        rows = (
            self._session_text,
            f"Result: {result}",
            f"Steps: {snapshot.steps}",
            f"Final length: {snapshot.length}",
            f"Maximum length: {snapshot.max_length}",
        )
        self._draw_centered_rows(rows, start_y=135)
        pygame.display.flip()

    def _draw_centered_title(self, text: str, y: int) -> None:
        if self._screen is None or self._title_font is None:
            raise RuntimeError("renderer has not begun an episode")
        surface = self._title_font.render(
            text,
            True,
            (92, 220, 124),
        )
        x = (self._screen.get_width() - surface.get_width()) // 2
        self._screen.blit(surface, (x, y))

    def _draw_centered_rows(
        self,
        rows: tuple[str, ...],
        *,
        start_y: int,
    ) -> None:
        if self._screen is None or self._font is None:
            raise RuntimeError("renderer has not begun an episode")
        for index, text in enumerate(rows):
            surface = self._font.render(
                text,
                True,
                (235, 239, 247),
            )
            x = (self._screen.get_width() - surface.get_width()) // 2
            self._screen.blit(surface, (x, start_y + index * 36))

    def _present_interstitial(self, milliseconds: int) -> None:
        if self._step_by_step:
            self._wait_for_step()
            return
        deadline = self._pygame.time.get_ticks() + milliseconds
        while self._pygame.time.get_ticks() < deadline:
            self._handle_events()
            self._clock.tick(60)

    def _handle_events(self) -> None:
        for event in self._pygame.event.get():
            if event.type == self._pygame.QUIT:
                raise UserQuit("visualization closed by user")

    def _wait_for_step(self) -> None:
        pygame = self._pygame
        accepted = {pygame.K_SPACE, pygame.K_RIGHT, pygame.K_RETURN}
        while True:
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                raise UserQuit("visualization closed by user")
            if event.type == pygame.KEYDOWN and event.key in accepted:
                return


_SYMBOLS = {
    VisibleCell.EMPTY: "0",
    VisibleCell.BODY: "S",
    VisibleCell.GREEN: "G",
    VisibleCell.RED: "R",
    VisibleCell.WALL: "W",
}


def render_state(state: State) -> str:
    """Render the four rays as the subject's terminal cross."""

    up = list(reversed(_visible_symbols(state.ray(Direction.UP))))
    left = list(reversed(_visible_symbols(state.ray(Direction.LEFT))))
    down = _visible_symbols(state.ray(Direction.DOWN))
    right = _visible_symbols(state.ray(Direction.RIGHT))
    head_prefix = "  " * len(left)

    lines = [f"{head_prefix}{symbol}" for symbol in up]
    lines.append(" ".join([*left, "H", *right]))
    lines.extend(f"{head_prefix}{symbol}" for symbol in down)
    return "\n".join(lines)


def render_decision(state: State, action: Direction) -> str:
    """Render State followed by the selected absolute action."""

    return f"{render_state(state)}\nAction: {Direction(action).name}"


def _visible_symbols(ray: tuple[VisibleCell, ...]) -> list[str]:
    return [_SYMBOLS[cell] for cell in ray]
