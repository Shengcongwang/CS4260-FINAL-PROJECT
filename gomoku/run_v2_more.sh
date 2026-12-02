#!/bin/sh
# Extra rounds after run_v2.sh, until a deadline. Usage: ./run_v2_more.sh <size> <round_minutes>
# Each round is one 60-game pass at 5, 2, 1 and 0.2 s. A round starts only if it should finish by the deadline.
size=$1; round_minutes=$2
out=results/final_v2
deadline=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-02 10:45" +%s)
while pgrep -f "run_v2.sh $size\$" >/dev/null; do sleep 30; done
run() {  # name, time limit, seed suffix
    [ -f "$out/b${size}_$1/games.csv" ] && return
    python3 run_sweep.py --sizes "$size" --seed "${size}$3" --out "$out/b${size}_$1" \
        --agents alphabeta mcts --times "$2" --games 60 --moves
}
k=1
while [ $k -le 8 ]; do
    [ $(( $(date +%s) + round_minutes * 60 )) -gt "$deadline" ] && break
    base=$(( 20 + k * 4 ))
    run "t5x$k" 5 "$(( base ))00000"
    run "t2x$k" 2 "$(( base + 1 ))00000"
    run "t1x$k" 1 "$(( base + 2 ))00000"
    run "t0.2x$k" 0.2 "$(( base + 3 ))00000"
    k=$(( k + 1 ))
done
echo "extra rounds done at $(date)"
