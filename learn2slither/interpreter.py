"""Convert the board into the four rays permitted to the agent."""

from dataclasses import dataclass
from enum import IntEnum

from learn2slither.types import BoardSnapshot, CellKind, Direction, StepResult


STATE_DIRECTIONS = tuple(Direction)
DISTANCE_CAP = 4
StateKey = tuple[str, str, str, str]


class VisibleCell(IntEnum):
    EMPTY = 0
    BODY = 1
    GREEN = 2
    RED = 3
    WALL = 4


_KEY_SYMBOLS = {
    VisibleCell.WALL: "W",
    VisibleCell.GREEN: "G",
    VisibleCell.RED: "R",
    VisibleCell.BODY: "S",
}


@dataclass(frozen=True, slots=True)
class State:
    """Only visible cells; no coordinates, board size or snake length."""

    rays: tuple[tuple[VisibleCell, ...], ...]

    def __post_init__(self):
        if len(self.rays) != 4:
            raise ValueError("State must contain exactly four rays")
        if self.rays == ((),) * 4:
            return
        for ray in self.rays:
            if not ray or ray[-1] is not VisibleCell.WALL:
                raise ValueError("each ray must end at a wall")
            if any(cell is VisibleCell.WALL for cell in ray[:-1]):
                raise ValueError("each ray must contain exactly one wall")
            if any(not isinstance(cell, VisibleCell) for cell in ray):
                raise TypeError("State rays must contain VisibleCell values")

    @classmethod
    def terminal(cls):
        return cls(((),) * 4)

    def ray(self, direction: Direction):
        return self.rays[int(Direction(direction))]


def state_key(state: State) -> StateKey:
    """Keep the first object on each full ray, with one-based distance capped at 4."""

    if not isinstance(state, State):
        raise TypeError("state_key accepts only State")
    if not state.rays[0]:
        raise ValueError("terminal State has no action key")
    tokens = []
    for ray in state.rays:
        distance, first = next((distance, cell)
                               for distance, cell in enumerate(ray, start=1)
                               if cell is not VisibleCell.EMPTY)
        tokens.append(f"{min(distance, DISTANCE_CAP)}{_KEY_SYMBOLS[first]}")
    return tuple(tokens)


class Interpreter:
    _CELLS = {
        CellKind.EMPTY: VisibleCell.EMPTY,
        CellKind.BODY: VisibleCell.BODY,
        CellKind.GREEN: VisibleCell.GREEN,
        CellKind.RED: VisibleCell.RED,
    }

    def encode(self, snapshot: BoardSnapshot) -> State:
        if snapshot.head is None:
            return State.terminal()
        rays = []
        for direction in STATE_DIRECTIONS:
            position = snapshot.head.moved(direction)
            cells = []
            while snapshot.contains(position):
                cells.append(self._CELLS[snapshot.cell_at(position)])
                position = position.moved(direction)
            rays.append(tuple(cells) + (VisibleCell.WALL,))
        return State(tuple(rays))

    def interpret(self, result: StepResult) -> tuple[State, float, bool]:
        return self.encode(result.after), result.reward, result.terminated
