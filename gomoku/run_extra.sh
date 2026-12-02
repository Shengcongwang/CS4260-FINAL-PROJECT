#!/bin/sh
# Extra passes on top of run_final.sh, saved as new folders next to the old
# ones (new seeds, nothing is overwritten):   ./run_extra.sh 9
# Brings the 1 s, 2 s and 5 s settings to 240 games each. One pass = 60 games.
# A pass whose folder already exists is skipped, so it is safe to run again.
# Optional second argument: a process id to wait for before starting.
size=$1
cd "$(dirname "$0")" || exit 1
out=results/final
# start only after the main run for this board is finished
while pgrep -f "run_final.sh $size" > /dev/null; do sleep 30; done
if [ -n "$2" ]; then
    while kill -0 "$2" 2> /dev/null; do sleep 30; done
fi
sweep() {  # name, seed, time limit
    [ -e $out/b${size}_$1 ] && return
    python3 run_sweep.py --sizes $size --seed ${size}$2 --out $out/b${size}_$1 \
        --agents alphabeta mcts --times $3 --games 60 --moves
}
sweep t5c 800000 5
sweep t5d 900000 5
sweep t1b 1000000 1
sweep t1c 1100000 1
sweep t2c 1200000 2
sweep t2d 1300000 2
echo "EXTRA DONE board $size $(date)"
