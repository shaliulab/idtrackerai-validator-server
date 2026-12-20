#!/bin/bash
# run_pipeline.sh FLYHOSTEL_SRC EXPERIMENT FOLDER [extra make-identogram args...]: the two commands of Prepare scenes, timed
SRC=$1; EXP=$2; FOLDER=$3; shift 3
export FLYHOSTEL_VIDEOS=$HOME/scratch/prepare_review/videos PYTHONPATH=$SRC:/home/vibflysleep/orca/workspaces/idtrackerai-validator-server/merfolk PYTHONDONTWRITEBYTECODE=1
BIN=$HOME/mambaforge/envs/rapids-23.04/bin
mkdir -p $FOLDER/logs; cd $FOLDER
$BIN/python -c "import flyhostel; print(flyhostel.__file__)"
s=$(date +%s.%N)
/usr/bin/time -f "make-identogram wall=%e s user=%U sys=%S maxrss=%M kB" $BIN/make-identogram --experiment $EXP --folder $FOLDER --time-window-length 0.002 --cache --n-jobs 10 "$@" > make_identogram.log 2>&1
m=$(date +%s.%N)
/usr/bin/time -f "auto-annotate-qc wall=%e s user=%U sys=%S maxrss=%M kB" $BIN/auto-annotate-qc --experiment $EXP --folder $FOLDER --n-jobs 10 > auto_annotate_qc.log 2>&1
e=$(date +%s.%N)
tail -1 make_identogram.log; tail -1 auto_annotate_qc.log
echo "total $(echo "$e - $s" | bc) s"
