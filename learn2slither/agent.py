"""Tabular Q-learning and complete, versioned JSON checkpoints."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

from learn2slither.interpreter import KEY_VERSION, STATE_VERSION, State, state_key
from learn2slither.types import Direction, RewardConfig


CHECKPOINT_VERSION = 2
AGENT_STATE_VERSION = 2
ACTION_COUNT = len(Direction)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return 0.0 if result == 0 else result


def _integer(value, name, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _fields(value, names, name):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"{name} fields are incompatible")
    return value


@dataclass(frozen=True, slots=True)
class QTableConfig:
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 150_000

    def __post_init__(self):
        for name in ("alpha", "gamma", "epsilon_start", "epsilon_end"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must satisfy 0 < alpha <= 1")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be between zero and one")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("epsilon must satisfy 0 <= end <= start <= 1")
        _integer(self.epsilon_decay_steps, "epsilon_decay_steps", minimum=1)

    def epsilon_at(self, transition_count: int) -> float:
        fraction = min(max(transition_count, 0) / self.epsilon_decay_steps, 1)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        return cls(**_fields(values, cls.__dataclass_fields__, "Q-table config"))


@dataclass(frozen=True, slots=True)
class QUpdate:
    key: tuple[int, ...]
    action: Direction
    old_value: float
    target: float
    new_value: float


class TabularQAgent:
    def __init__(self, config=None, *, seed=0, reward_config=None):
        self.config = config if config is not None else QTableConfig()
        self.reward_config = (reward_config if reward_config is not None
                              else RewardConfig())
        if not isinstance(self.config, QTableConfig):
            raise TypeError("config must be QTableConfig")
        if not isinstance(self.reward_config, RewardConfig):
            raise TypeError("reward_config must be RewardConfig")
        for name, value in asdict(self.reward_config).items():
            _number(value, f"reward_config.{name}")
        self.master_seed = _integer(seed, "agent seed")
        seed_source = random.Random(seed)
        self._policy_rng = random.Random(seed_source.getrandbits(63))
        self._training_rng = random.Random(seed_source.getrandbits(63))
        self._q_table = {}
        self.transition_count = 0
        self.update_count = 0
        self.completed_episodes = 0
        self.checkpoint_metadata = {}

    @property
    def epsilon(self):
        return self.config.epsilon_at(self.transition_count)

    @property
    def table_entry_count(self):
        return len(self._q_table)

    def has_state(self, state: State) -> bool:
        return state_key(state) in self._q_table

    def q_values(self, state: State) -> tuple[float, float, float, float]:
        values = self._q_table.get(state_key(state), (0.0,) * ACTION_COUNT)
        return tuple(float(value) if value else 0.0 for value in values)

    def select_action(self, state: State, *, training: bool) -> Direction:
        if not isinstance(training, bool):
            raise TypeError("training must be a boolean")
        values = self.q_values(state)
        epsilon = self.epsilon if training else 0.0
        if epsilon > 0 and self._policy_rng.random() < epsilon:
            return Direction(self._policy_rng.randrange(ACTION_COUNT))
        return Direction(values.index(max(values)))

    def learn(self, *, state: State, action: Direction, reward: float,
              next_state: State, terminated: bool) -> QUpdate:
        action = Direction(action)
        reward = _number(reward, "reward")
        if not isinstance(terminated, bool):
            raise TypeError("terminated must be a boolean")
        key = state_key(state)
        values = self._q_table.get(key, (0.0,) * ACTION_COUNT)
        old_value = values[int(action)]
        target = reward if terminated else reward + self.config.gamma * max(
            self.q_values(next_state))
        target = _number(target, "Bellman target")
        new_value = _number(old_value + self.config.alpha * (target - old_value),
                            "Bellman value")
        self._q_table.setdefault(key, [0.0] * ACTION_COUNT)[int(action)] = new_value
        self.transition_count += 1
        self.update_count += 1
        return QUpdate(key, action, old_value, target, new_value)

    def next_episode_seed(self):
        return self._training_rng.getrandbits(63)

    def finish_episode(self):
        self.completed_episodes += 1

    def state_dict(self):
        return {
            "version": AGENT_STATE_VERSION,
            "config": self.config.to_dict(),
            "reward_config": {name: _number(value, f"reward_config.{name}")
                              for name, value in asdict(self.reward_config).items()},
            "master_seed": self.master_seed,
            "policy_rng_state": _json_value(self._policy_rng.getstate()),
            "training_rng_state": _json_value(self._training_rng.getstate()),
            "counters": {"transitions": self.transition_count,
                         "updates": self.update_count,
                         "completed_episodes": self.completed_episodes},
            "entries": [{"key": list(_parse_key(list(key))),
                         "values": _parse_values(values)}
                        for key, values in sorted(self._q_table.items())],
        }

    @classmethod
    def from_state_dict(cls, state):
        names = ("version", "config", "reward_config", "master_seed",
                 "policy_rng_state", "training_rng_state", "counters", "entries")
        _fields(state, names, "agent state")
        if _integer(state["version"], "agent version") != AGENT_STATE_VERSION:
            raise ValueError("unsupported agent state version")
        rewards = _fields(state["reward_config"], RewardConfig.__dataclass_fields__,
                          "reward config")
        agent = cls(QTableConfig.from_dict(state["config"]), seed=state["master_seed"],
                    reward_config=RewardConfig(**rewards))
        counters = _fields(state["counters"],
                           ("transitions", "updates", "completed_episodes"), "counter")
        counters = {name: _integer(value, name, minimum=0)
                    for name, value in counters.items()}
        if counters["transitions"] != counters["updates"]:
            raise ValueError("transition and update counters must match")
        agent.transition_count = counters["transitions"]
        agent.update_count = counters["updates"]
        agent.completed_episodes = counters["completed_episodes"]
        agent._q_table = _parse_entries(state["entries"])
        try:
            agent._policy_rng.setstate(
                _tuple_tree(_json_value(state["policy_rng_state"])))
            agent._training_rng.setstate(
                _tuple_tree(_json_value(state["training_rng_state"])))
        except (TypeError, ValueError, IndexError, OverflowError) as error:
            raise ValueError("checkpoint contains an invalid RNG state") from error
        return agent


def _parse_key(values):
    if not isinstance(values, list) or len(values) != 12:
        raise ValueError("Q-table key must contain twelve integers")
    key = tuple(_integer(value, "key value", minimum=0) for value in values)
    if any(value > 3 for value in key[:4]):
        raise ValueError("obstacle distance must be between zero and three")
    if any(value not in (0, 1) for value in key[4:]):
        raise ValueError("apple flag must be zero or one")
    if any(key[4 + index] + key[8 + index] > 1 for index in range(4)):
        raise ValueError("both apple colors cannot be visible on one ray")
    if any(key[index] == 0 and (key[4 + index] or key[8 + index])
           for index in range(4)):
        raise ValueError("an adjacent obstacle cannot have a visible apple")
    return key


def _parse_values(values):
    if not isinstance(values, (list, tuple)) or len(values) != ACTION_COUNT:
        raise ValueError("each Q-table row must contain four Q-values")
    return [_number(value, "Q-value") for value in values]


def _parse_entries(entries):
    if not isinstance(entries, list):
        raise TypeError("entries must be a list")
    table = {}
    previous = None
    for entry in entries:
        _fields(entry, ("key", "values"), "entry")
        key = _parse_key(entry["key"])
        if key in table:
            raise ValueError("checkpoint contains a duplicate Q-table key")
        if previous is not None and key < previous:
            raise ValueError("Q-table entries must be sorted")
        table[key] = _parse_values(entry["values"])
        previous = key
    return table


def _json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return _number(value, "JSON value")
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _json_value(item) for key, item in value.items()}
    raise TypeError("checkpoint contains a non-JSON value")


def _tuple_tree(value):
    if isinstance(value, list):
        return tuple(_tuple_tree(item) for item in value)
    return value


def _canonical_bytes(value):
    return (json.dumps(_json_value(value), ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON number: {value}")


def save_checkpoint(agent: TabularQAgent, path, metadata=None):
    metadata = agent.checkpoint_metadata if metadata is None else metadata
    if not isinstance(metadata, dict):
        raise TypeError("metadata must be a mapping")
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "state_version": STATE_VERSION,
        "key_version": KEY_VERSION,
        "reward_version": agent.reward_config.version,
        "action_order": [direction.name for direction in Direction],
        "agent": agent.state_dict(),
        "metadata": metadata,
    }
    content = _canonical_bytes(payload)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp",
                                        dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, target)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass  # fdopen already closed it; preserve the original save error.
        Path(name).unlink(missing_ok=True)
        raise
    directory = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def load_checkpoint(path) -> TabularQAgent:
    content = Path(path).read_bytes()
    try:
        payload = json.loads(content.decode("utf-8"), object_pairs_hook=_unique_object,
                             parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError("checkpoint is not valid canonical UTF-8 JSON") from error
    versions = {"key_version": KEY_VERSION, "state_version": STATE_VERSION,
                "checkpoint_version": CHECKPOINT_VERSION,
                "reward_version": RewardConfig().version}
    _fields(payload, (*versions, "action_order", "agent", "metadata"), "root")
    for field, expected in versions.items():
        if type(payload[field]) is not type(expected) or payload[field] != expected:
            name = ("State version" if field == "state_version"
                    else field.replace("_", " "))
            raise ValueError(f"checkpoint {name} is incompatible")
    if payload["action_order"] != [direction.name for direction in Direction]:
        raise ValueError("checkpoint action order is incompatible")
    if not isinstance(payload["metadata"], dict):
        raise TypeError("checkpoint metadata must be a mapping")
    agent = TabularQAgent.from_state_dict(payload["agent"])
    agent.checkpoint_metadata = _json_value(payload["metadata"])
    payload["agent"] = agent.state_dict()
    if content != _canonical_bytes(payload):
        raise ValueError("checkpoint JSON is not in canonical form")
    return agent


def learning_state_fingerprint(agent: TabularQAgent):
    return hashlib.sha256(_canonical_bytes(agent.state_dict())).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
