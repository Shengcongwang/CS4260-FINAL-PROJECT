#!/bin/sh
# Extra passes on top of run_final.sh, saved as new folders next to the old
# ones (new seeds, nothing is overwritten):   ./run_extra.sh 9
# Doubles the 5 s setting to 240 games; 9x9 also gets 120 more at 1 s and 2 s,
# where its scores were too close to call. One pass = 60 games.
size=$1
cd "$(dirname "$0")" || exit 1
out=results/final
# start only after the main run for this board is finished
while pgrep -f "run_final.sh $size" > /dev/null; do sleep 30; done
sweep() {  # name, seed, time limit
    python3 run_sweep.py --sizes $size --seed ${size}$2 --out $out/b${size}_$1 \
        --agents alphabeta mcts --times $3 --games 60 --moves
}
sweep t5c 800000 5
sweep t5d 900000 5
if [ "$size" = 9 ]; then
    sweep t1b 1000000 1
    sweep t1c 1100000 1
    sweep t2c 1200000 2
    sweep t2d 1300000 2
fi
echo "EXTRA DONE board $size $(date)"
