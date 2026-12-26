#!/bin/bash
# Slurm job of one bot (submitted by start_bots.sh).   $1 = bot name
P=/ugproj/visl-prj10637; W=/tmp/visl_bots_$USER
echo "=== $1 job $SLURM_JOB_ID on $(hostname), $(date)"; mkdir -p "$W" && cd "$W" || exit 1
bash "$P/bots/unpack_stage.sh"; date
( exec 9>"$W/lock"; flock 9; "$W/miniforge3/bin/python" "$P/bots/copy_frames.py" "$W" )   # only what is missing
export TORCH_HOME="$W" PATH="$W/miniforge3/bin:$PATH"
"$W/miniforge3/bin/python" "$P/bots/check_frames.py" "$W" || { echo "frames incomplete, not starting"; exit 1; }
exec "$W/miniforge3/bin/python" -u "$P/bots/code_v3/bot.py" "$1" --queue-dir "$P/bots" --out "$P/runs/bots_602020" --work "$W"
