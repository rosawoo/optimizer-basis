#!/bin/bash
# Runs the exploratory parts of protocol v4 after the final continuation runs finish.
cd "$(dirname "$0")/.."
while pgrep -f "run_continuation.py final" > /dev/null; do sleep 30; done
python scripts/run_direction.py early 4 > results/direction_early_log.txt 2>&1
python scripts/run_direction.py late 4 > results/direction_late_log.txt 2>&1
python scripts/run_untied.py run 4 > results/untied_log.txt 2>&1
python scripts/run_long80.py 2 > results/long80_log.txt 2>&1
echo QUEUE_V4_DONE >> results/untied_log.txt
