#!/usr/bin/env bash
set -euo pipefail

# Edit these settings before launching. Empty SAVE disables model saving;
# empty SEED starts fresh random streams.
# Example: SAVE="models/trained.json" enables model saving.
LOAD="models/1m-8x8.json"
SAVE="models/1500k-8x8.json"
SESSIONS=400000
BOARD_SIZE=8
SEED=""

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON=".venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON="python3"
fi

ARGS=(-visual off -load "$LOAD" -sessions "$SESSIONS" -board-size "$BOARD_SIZE")
if [[ -n "$SAVE" ]]; then
    ARGS+=(-save "$SAVE")
fi
if [[ -n "$SEED" ]]; then
    ARGS+=(-seed "$SEED")
fi
ARGS+=("$@")

# Keep the summary consistent with command-line overrides.
LEARNING=1
for ((i=0; i<${#ARGS[@]}; i++)); do
    case "${ARGS[i]}" in
        -load) LOAD="${ARGS[i+1]}" ;;
        -seed) SEED="${ARGS[i+1]}" ;;
        -board-size) BOARD_SIZE="${ARGS[i+1]}" ;;
        -dontlearn) LEARNING=0 ;;
    esac
done

STARTED=$(jq -n 'now')
COUNTERS=$(jq -c '.counters // {completed_episodes: 0, transitions: 0}' "$LOAD")

"$PYTHON" -u -m learn2slither.main "${ARGS[@]}" |
jq -RnMr --unbuffered --argjson started "$STARTED" --argjson counters "$COUNTERS" \
    --arg input "$LOAD" --argjson seed "${SEED:-null}" \
    --argjson board_size "$BOARD_SIZE" --argjson learning "$LEARNING" '
    foreach (inputs, null) as $line (
        {iterations: 0, steps: 0, output: null, complete: false};
        if $line == null then .
        elif $line | startswith("Game over: ") then
            .iterations += 1 |
            .steps += ($line | capture("duration=(?<steps>[0-9]+),").steps | tonumber)
        elif $line | startswith("Saved learning state: ") then
            .output = ($line | ltrimstr("Saved learning state: "))
        elif $line | test("^(Training|Evaluation) complete:") then .complete = true
        else . end;
        if $line != null then $line
        elif .complete then
            (now - $started) as $elapsed |
            {
                elapsed_seconds: $elapsed,
                elapsed_time: "\($elapsed / 3600 | floor) h \($elapsed | gmtime | strftime("%M min %S s"))",
                iterations: .iterations,
                steps: .steps,
                total_iterations: ($counters.completed_episodes + .iterations * $learning),
                total_steps: ($counters.transitions + .steps * $learning),
                input: $input,
                output: .output,
                seed: $seed,
                board_size: $board_size
            }
        else empty end
    )'
