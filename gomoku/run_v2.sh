#!/bin/sh
# Final experiment with upgraded alpha-beta (6a6e3d3) and the completed MCTS (890f595).
# Usage: ./run_v2.sh <size>. 60-game passes; finished passes are skipped, so it can be resumed.
# Totals per board: 240 alpha-beta vs MCTS games at each of 0.2, 1, 2 and 5 s, plus baselines at 0.2 s.
size=$1
out=results/final_v2
run() {  # name, time limit, seed suffix, agents...
    name=$1; limit=$2; suffix=$3; shift 3
    [ -f "$out/b${size}_$name/games.csv" ] && return
    python3 run_sweep.py --sizes "$size" --seed "${size}$suffix" --out "$out/b${size}_$name" \
        --agents "$@" --times "$limit" --games 60 --moves
}
run t5a 5 600000 alphabeta mcts
run t1a 1 300000 alphabeta mcts
run t2a 2 400000 alphabeta mcts
run t0.2a 0.2 100000 alphabeta mcts
run baselines 0.2 200000 alphabeta mcts greedy random
run t0.2b 0.2 1500000 alphabeta mcts
run t0.2c 0.2 1600000 alphabeta mcts
run t1b 1 1000000 alphabeta mcts
run t2b 2 500000 alphabeta mcts
run t5b 5 700000 alphabeta mcts
run t1c 1 1100000 alphabeta mcts
run t2c 2 1200000 alphabeta mcts
run t5c 5 800000 alphabeta mcts
run t1d 1 1400000 alphabeta mcts
run t2d 2 1300000 alphabeta mcts
run t5d 5 900000 alphabeta mcts
