"""Immutable domain values shared by the Snake environment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum


MIN_BOARD_SIZE = 8
MAX_BOARD_SIZE = 15
GREEN_APPLE_COUNT = 2
RED_APPLE_COUNT = 1
INITIAL_SNAKE_LENGTH = 3


@dataclass(frozen=True, slots=True, order=True)
class Position:
    """Zero-based board coordinate."""

    row: int
    column: int

    def moved(self, direction: Direction) -> Position:
        """Return the neighboring position in ``direction``."""

        row_delta, column_delta = direction.delta
        return Position(self.row + row_delta, self.column + column_delta)

    def distance_to(self, other: Position) -> int:
        """Return Manhattan distance to another cell."""

        return abs(self.row - other.row) + abs(self.column - other.column)


class Direction(IntEnum):
    """Absolute actions in the frozen model-output order."""

    UP = 0
    LEFT = 1
    DOWN = 2
    RIGHT = 3

    @property
    def delta(self) -> tuple[int, int]:
        """Return the row/column movement delta."""

        return {
            Direction.UP: (-1, 0),
            Direction.LEFT: (0, -1),
            Direction.DOWN: (1, 0),
            Direction.RIGHT: (0, 1),
        }[self]


class AppleKind(str, Enum):
    """Apple types visible on the board."""

    GREEN = "green"
    RED = "red"


class CellKind(str, Enum):
    """Board cell contents for rendering and interpretation."""

    EMPTY = "empty"
    BODY = "body"
    GREEN = "green"
    RED = "red"


class TerminationReason(str, Enum):
    """All terminal outcomes owned by the Environment."""

    WALL = "wall"
    SELF_COLLISION = "self_collision"
    ZERO_LENGTH = "zero_length"
    BOARD_FULL = "board_full"


@dataclass(frozen=True, slots=True)
class BoardSnapshot:
    """Immutable public view of one complete environment state."""

    board_size: int
    snake: tuple[Position, ...]
    green_apples: frozenset[Position]
    red_apples: frozenset[Position]
    steps: int
    max_length: int
    terminated: bool
    termination_reason: TerminationReason | None

    @property
    def head(self) -> Position | None:
        """Return the head, or ``None`` after zero-length termination."""

        return self.snake[0] if self.snake else None

    @property
    def length(self) -> int:
        """Return the current snake length."""

        return len(self.snake)

    def contains(self, position: Position) -> bool:
        """Return whether a position is inside the board."""

        return (
            0 <= position.row < self.board_size
            and 0 <= position.column < self.board_size
        )

    def cell_at(self, position: Position) -> CellKind:
        """Return the cell contents at an in-bounds position."""

        if not self.contains(position):
            raise ValueError(f"position outside board: {position}")
        if position in self.snake:
            return CellKind.BODY
        if position in self.green_apples:
            return CellKind.GREEN
        if position in self.red_apples:
            return CellKind.RED
        return CellKind.EMPTY


@dataclass(frozen=True, slots=True)
class StepResult:
    """One atomic Environment transition."""

    before: BoardSnapshot
    after: BoardSnapshot
    action: Direction
    reward: float
    eaten: AppleKind | None
    terminated: bool
    termination_reason: TerminationReason | None

    @property
    def length_delta(self) -> int:
        """Return the net length change caused by the transition."""

        return self.after.length - self.before.length


REWARD_VERSION = "event-v1"


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Reward coefficients persisted in every future checkpoint."""

    step: float = -0.01
    green: float = 1.0
    red: float = -1.0
    death: float = -1.0

    @property
    def version(self) -> str:
        """Return the stable reward schema identifier."""

        return REWARD_VERSION

    def calculate(
        self,
        eaten: AppleKind | None,
        reason: TerminationReason | None,
    ) -> float:
        """Combine only observable transition events."""

        reward = self.step
        if eaten is AppleKind.GREEN:
            reward += self.green
        elif eaten is AppleKind.RED:
            reward += self.red
        if reason in {
            TerminationReason.WALL,
            TerminationReason.SELF_COLLISION,
            TerminationReason.ZERO_LENGTH,
        }:
            reward += self.death
        return reward
