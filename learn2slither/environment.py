"""Deterministic owner of the complete Snake board and transition rules."""

from __future__ import annotations

import random
from collections.abc import Iterable

from learn2slither.types import (
    RewardConfig,
    GREEN_APPLE_COUNT,
    INITIAL_SNAKE_LENGTH,
    MAX_BOARD_SIZE,
    MIN_BOARD_SIZE,
    RED_APPLE_COUNT,
    AppleKind,
    BoardSnapshot,
    Direction,
    Position,
    StepResult,
    TerminationReason,
)


class EpisodeTerminatedError(RuntimeError):
    """Raised when an action is applied after a terminal transition."""


class InvalidBoardStateError(ValueError):
    """Raised when a controlled state violates board invariants."""


class Environment:
    """Own the full board while exposing immutable snapshots to consumers."""

    def __init__(
        self,
        board_size: int = 10,
        seed: int | None = None,
        reward_config: RewardConfig | None = None,
    ) -> None:
        self._validate_board_size(board_size)
        self._board_size = board_size
        self._rng = random.Random(seed)
        self._reward_config = reward_config or RewardConfig()
        self._snake: tuple[Position, ...] = ()
        self._green_apples: frozenset[Position] = frozenset()
        self._red_apples: frozenset[Position] = frozenset()
        self._steps = 0
        self._max_length = 0
        self._terminated = False
        self._termination_reason: TerminationReason | None = None
        self.reset()

    @classmethod
    def from_state(
        cls,
        *,
        board_size: int,
        snake: Iterable[Position],
        green_apples: Iterable[Position],
        red_apples: Iterable[Position],
        seed: int | None = None,
        reward_config: RewardConfig | None = None,
    ) -> Environment:
        """Build a validated controlled state for tests and demonstrations."""

        environment = cls.__new__(cls)
        cls._validate_board_size(board_size)
        environment._board_size = board_size
        environment._rng = random.Random(seed)
        environment._reward_config = reward_config or RewardConfig()
        environment._snake = tuple(snake)
        environment._green_apples = frozenset(green_apples)
        environment._red_apples = frozenset(red_apples)
        environment._steps = 0
        environment._max_length = len(environment._snake)
        environment._terminated = False
        environment._termination_reason = None
        environment._validate_live_state()
        return environment

    @property
    def board_size(self) -> int:
        """Return the square board dimension."""

        return self._board_size

    @property
    def reward_config(self) -> RewardConfig:
        """Return the immutable reward coefficients."""

        return self._reward_config

    @property
    def snapshot(self) -> BoardSnapshot:
        """Return a deeply immutable copy-free view of current values."""

        return BoardSnapshot(
            board_size=self._board_size,
            snake=self._snake,
            green_apples=self._green_apples,
            red_apples=self._red_apples,
            steps=self._steps,
            max_length=self._max_length,
            terminated=self._terminated,
            termination_reason=self._termination_reason,
        )

    def get_rng_state(self) -> object:
        """Return the private random stream state for future checkpoints."""

        return self._rng.getstate()

    def set_rng_state(self, state: object) -> None:
        """Restore the private random stream state."""

        self._rng.setstate(state)

    def reset(self, seed: int | None = None) -> BoardSnapshot:
        """Start a new deterministic episode."""

        if seed is not None:
            self._rng.seed(seed)
        placements = self._initial_snake_placements()
        self._snake = self._rng.choice(placements)
        self._green_apples = frozenset()
        self._red_apples = frozenset()
        self._steps = 0
        self._max_length = INITIAL_SNAKE_LENGTH
        self._terminated = False
        self._termination_reason = None
        for _ in range(GREEN_APPLE_COUNT):
            self._spawn_apple(AppleKind.GREEN)
        self._spawn_apple(AppleKind.RED)
        return self.snapshot

    def step(self, action: Direction) -> StepResult:
        """Apply one absolute action using the approved atomic transition order."""

        if self._terminated:
            raise EpisodeTerminatedError(
                "cannot step a terminated episode; call reset first"
            )
        try:
            direction = Direction(action)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid action: {action}") from error

        before = self.snapshot
        head = self._snake[0]
        candidate = head.moved(direction)
        self._steps += 1

        if not self._contains(candidate):
            return self._finish_collision(
                before,
                direction,
                TerminationReason.WALL,
            )

        eaten = self._apple_at(candidate)
        removals = {AppleKind.GREEN: 0, AppleKind.RED: 2, None: 1}[eaten]
        retained = self._snake[:max(0, len(self._snake) - removals)]
        if candidate in retained:
            return self._finish_collision(
                before,
                direction,
                TerminationReason.SELF_COLLISION,
            )

        if eaten is AppleKind.GREEN:
            self._green_apples -= {candidate}
        elif eaten is AppleKind.RED:
            self._red_apples -= {candidate}
        new_length = max(0, len(self._snake) + 1 - removals)
        self._snake = ((candidate,) + self._snake)[:new_length]
        self._max_length = max(self._max_length, len(self._snake))

        reason: TerminationReason | None = None
        if not self._snake:
            reason = TerminationReason.ZERO_LENGTH
        elif eaten is not None:
            spawned = self._spawn_apple(eaten)
            if not spawned:
                reason = TerminationReason.BOARD_FULL

        if reason is not None:
            self._terminated = True
            self._termination_reason = reason

        after = self.snapshot
        return StepResult(
            before=before,
            after=after,
            action=direction,
            reward=self._reward_config.calculate(eaten, reason),
            eaten=eaten,
            terminated=self._terminated,
            termination_reason=reason,
        )

    def _finish_collision(
        self,
        before: BoardSnapshot,
        action: Direction,
        reason: TerminationReason,
    ) -> StepResult:
        self._terminated = True
        self._termination_reason = reason
        after = self.snapshot
        return StepResult(
            before=before,
            after=after,
            action=action,
            reward=self._reward_config.calculate(None, reason),
            eaten=None,
            terminated=True,
            termination_reason=reason,
        )

    def _spawn_apple(self, kind: AppleKind) -> bool:
        free_positions = self._free_positions()
        if not free_positions:
            return False
        position = self._rng.choice(free_positions)
        if kind is AppleKind.GREEN:
            self._green_apples = self._green_apples | {position}
        else:
            self._red_apples = self._red_apples | {position}
        return True

    def _free_positions(self) -> list[Position]:
        occupied = (
            set(self._snake)
            | set(self._green_apples)
            | set(self._red_apples)
        )
        return [
            position
            for row in range(self._board_size)
            for column in range(self._board_size)
            if (position := Position(row, column)) not in occupied
        ]

    def _initial_snake_placements(self) -> list[tuple[Position, ...]]:
        placements: list[tuple[Position, ...]] = []
        length = INITIAL_SNAKE_LENGTH
        for row in range(self._board_size):
            for column in range(self._board_size - length + 1):
                horizontal = tuple(
                    Position(row, column + offset)
                    for offset in range(length)
                )
                placements.extend((horizontal, tuple(reversed(horizontal))))
        for column in range(self._board_size):
            for row in range(self._board_size - length + 1):
                vertical = tuple(
                    Position(row + offset, column)
                    for offset in range(length)
                )
                placements.extend((vertical, tuple(reversed(vertical))))
        return placements

    def _apple_at(self, position: Position) -> AppleKind | None:
        if position in self._green_apples:
            return AppleKind.GREEN
        if position in self._red_apples:
            return AppleKind.RED
        return None

    def _contains(self, position: Position) -> bool:
        return (
            0 <= position.row < self._board_size
            and 0 <= position.column < self._board_size
        )

    @staticmethod
    def _validate_board_size(board_size: int) -> None:
        if not isinstance(board_size, int) or isinstance(board_size, bool):
            raise ValueError("board size must be an integer")
        if not MIN_BOARD_SIZE <= board_size <= MAX_BOARD_SIZE:
            raise ValueError(
                f"board size must be between {MIN_BOARD_SIZE} "
                f"and {MAX_BOARD_SIZE}"
            )

    def _validate_live_state(self) -> None:
        if not self._snake:
            raise InvalidBoardStateError("live snake must not be empty")
        if len(set(self._snake)) != len(self._snake):
            raise InvalidBoardStateError("snake cells must be unique")
        if any(not self._contains(position) for position in self._snake):
            raise InvalidBoardStateError("snake must stay inside the board")
        if any(
            first.distance_to(second) != 1
            for first, second in zip(self._snake, self._snake[1:])
        ):
            raise InvalidBoardStateError("snake cells must be contiguous")
        self._validate_apples()

    def _validate_apples(self) -> None:
        if len(self._green_apples) != GREEN_APPLE_COUNT:
            raise InvalidBoardStateError("board must have two green apples")
        if len(self._red_apples) != RED_APPLE_COUNT:
            raise InvalidBoardStateError("board must have one red apple")
        apples = set(self._green_apples) | set(self._red_apples)
        if len(apples) != len(self._green_apples) + len(self._red_apples):
            raise InvalidBoardStateError("apples must be unique")
        if any(not self._contains(position) for position in apples):
            raise InvalidBoardStateError("apples must stay inside the board")
        if set(self._snake) & apples:
            raise InvalidBoardStateError("apples must not overlap the snake")
