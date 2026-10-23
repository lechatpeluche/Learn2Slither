"""Public CLI and the shared training/playback loop."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from learn2slither.agent import (
    DEFAULT_MODEL_PATH, TabularQAgent, load_checkpoint, save_checkpoint,
)
from learn2slither.display import Display, UserQuit
from learn2slither.environment import Environment
from learn2slither.interpreter import Interpreter
from learn2slither.types import AppleKind, Direction


class HelpOnErrorParser(argparse.ArgumentParser):
    """Show the full CLI reference when arguments are missing or invalid."""

    def error(self, message):
        self.print_help(file=sys.stderr)
        self.exit(2, f"{self.prog}: error: {message}\n")


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def parse_args(argv=None):
    parser = HelpOnErrorParser(
        prog="python -m learn2slither.main",
        description="Train or play a tabular Q-learning snake.",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="help")
    parser.add_argument(
        "-session", "-sessions", dest="sessions", type=positive_int, required=True,
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "-save", type=Path,
    )
    parser.add_argument(
        "-load", type=Path,
        help="default: models/start.json",
    )
    parser.add_argument(
        "-dontlearn", action="store_true",
        help="default: False",
    )
    parser.add_argument(
        "-visual", choices=("on", "off"), default="on",
        help="default: %(default)s",
    )
    parser.add_argument(
        "-terminal", choices=("on", "off"), default="off",
        help="default: %(default)s",
    )
    parser.add_argument(
        "-step-by-step", action="store_true",
        help="default: False",
    )
    parser.add_argument(
        "-speed", choices=("slow", "normal", "fast"), default="normal",
        help="default: %(default)s",
    )
    parser.add_argument(
        "-board-size", type=int, choices=range(8, 16), default=10,
        help="default: %(default)s",
    )
    parser.add_argument(
        "-seed", type=int,
        help="default: random",
    )
    args = parser.parse_args(argv)
    if args.dontlearn and args.load is None:
        parser.error("-dontlearn requires -load PATH")
    if args.dontlearn and args.save is not None:
        parser.error("-dontlearn cannot be combined with -save")
    if args.step_by_step and args.visual == "off":
        parser.error("-step-by-step requires -visual on")
    if args.load is None:
        args.load = DEFAULT_MODEL_PATH
    return args


def run_episode(
    agent: TabularQAgent,
    *,
    seed: int,
    board_size: int = 10,
    training: bool,
    display: Display | None = None,
    max_steps: int | None = None,
    session_index: int = 1,
    total_sessions: int = 1,
) -> dict:
    """Run one episode, detecting frozen-policy cycles without a step limit."""
    environment = Environment(
        board_size=board_size, seed=seed, reward_config=agent.reward_config
    )
    interpreter = Interpreter()
    snapshot = environment.snapshot
    state = interpreter.encode(snapshot)
    apples = {AppleKind.GREEN: 0, AppleKind.RED: 0}
    actions = [0] * len(Direction)
    unknown = 0
    total_reward = 0.0
    cycle_checkpoint = snapshot.snake
    cycle_window = 1
    cycle_steps = 0
    cycle_detected = False
    if display is not None:
        display.begin(
            snapshot, session_index=session_index,
            total_sessions=total_sessions, learning=training,
        )
    while not snapshot.terminated and (
        max_steps is None or snapshot.steps < max_steps
    ):
        unknown += not agent.has_state(state)
        action = agent.select_action(state, training=training)
        actions[int(action)] += 1
        if display is not None:
            display.decision(snapshot, state, action)
        result = environment.step(action)
        next_state, reward, terminated = interpreter.interpret(result)
        if training:
            agent.learn(
                state=state, action=action, reward=reward,
                next_state=next_state, terminated=terminated,
            )
        if result.eaten is not None:
            apples[result.eaten] += 1
            cycle_checkpoint = result.after.snake
            cycle_window = 1
            cycle_steps = 0
        total_reward += reward
        if display is not None:
            display.transition(result)
        snapshot = result.after
        state = next_state
        if not training and not snapshot.terminated and result.eaten is None:
            # Brent's detector: compare the full ordered body between apples.
            cycle_steps += 1
            if snapshot.snake == cycle_checkpoint:
                cycle_detected = True
                break
            if cycle_steps == cycle_window:
                cycle_checkpoint = snapshot.snake
                cycle_window *= 2
                cycle_steps = 0
    truncated = not snapshot.terminated
    if training and not truncated:
        agent.finish_episode()
    reason = snapshot.termination_reason
    stop_reason = reason.value if reason else "cycle" if cycle_detected else None
    if display is not None:
        display.end(snapshot, truncated=truncated, reason=stop_reason)
    return {
        "seed": seed, "board_size": board_size, "duration": snapshot.steps,
        "max_length": snapshot.max_length, "final_length": snapshot.length,
        "total_reward": total_reward,
        "termination_reason": stop_reason,
        "truncated": truncated,
        "green_apples": apples[AppleKind.GREEN],
        "red_apples": apples[AppleKind.RED],
        "unknown_keys": unknown, "action_counts": actions,
    }


def run(args) -> int:
    agent = load_checkpoint(args.load, seed=args.seed)
    evaluation_rng = random.Random(args.seed)
    display = Display(
        visual=args.visual == "on", terminal=args.terminal == "on",
        speed=args.speed, step_by_step=args.step_by_step,
    )
    best = 0
    try:
        for index in range(1, args.sessions + 1):
            seed = (
                evaluation_rng.getrandbits(63) if args.dontlearn
                else agent.next_episode_seed()
            )
            row = run_episode(
                agent, seed=seed, board_size=args.board_size,
                training=not args.dontlearn, display=display,
                session_index=index, total_sessions=args.sessions,
            )
            best = max(best, row["max_length"])
            print(
                f"Game over: final_length={row['final_length']}, "
                f"max_length={row['max_length']}, duration={row['duration']}, "
                f"reason={row['termination_reason']}"
            )
        if args.save is not None:
            saved_path = save_checkpoint(agent, args.save)
            print(f"Saved learning state: {saved_path}")
    finally:
        display.close()
    mode = "Evaluation" if args.dontlearn else "Training"
    print(f"{mode} complete: sessions={args.sessions}, best_max_length={best}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except UserQuit:
        print("Stopped by user.", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError) as error:
        print(f"Learn2Slither: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
