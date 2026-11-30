#!/bin/sh
# The final experiment for one board size. Run one per board, side by side:
#     ./run_final.sh 9      ./run_final.sh 11      ./run_final.sh 15
# Results go to results/final/. Cheap settings come first, and the long ones
# are split into passes of 60 games (30 openings x both colors), because a
# sweep only saves when a setting is finished.
size=$1
cd "$(dirname "$0")" || exit 1
out=results/final
sweep() {  # name, seed, then run_sweep.py options
    name=$1; seed=$2; shift 2
    python3 run_sweep.py --sizes $size --seed ${size}${seed} --out $out/b${size}_$name "$@"
}
sweep t0.2      100000 --agents alphabeta mcts --times 0.2 --games 180 --moves
sweep baselines 200000 --agents alphabeta mcts greedy random --times 0.2 --games 60
sweep t1        300000 --agents alphabeta mcts --times 1 --games 120 --moves
sweep t2a       400000 --agents alphabeta mcts --times 2 --games 60 --moves
sweep t2b       500000 --agents alphabeta mcts --times 2 --games 60 --moves
sweep t5a       600000 --agents alphabeta mcts --times 5 --games 60 --moves
sweep t5b       700000 --agents alphabeta mcts --times 5 --games 60 --moves
echo "ALL DONE board $size $(date)"
