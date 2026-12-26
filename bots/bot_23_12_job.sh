#!/bin/bash
# Slurm job of one bot_23_12 queue (submitted by bots/bot_23_12.py start).   $1 = queue name
# Like bot_job.sh, but with the 75-frame split and the frozen code of bots/bot_23_12/code.
P=/ugproj/visl-prj10637; W=/tmp/visl_bots_$USER
export BOT_FRAMES=data/rose_frames_602020_75f BOT_SPLITS=data/rose_splits_602020_75f
echo "=== $1 job $SLURM_JOB_ID on $(hostname), $(date)"; mkdir -p "$W" && cd "$W" || exit 1
bash "$P/bots/unpack_stage.sh"; date
( exec 9>"$W/lock"; flock 9; "$W/miniforge3/bin/python" "$P/bots/copy_frames.py" "$W" )   # only what is missing
export TORCH_HOME="$W" PATH="$W/miniforge3/bin:$PATH"
"$W/miniforge3/bin/python" "$P/bots/check_frames.py" "$W" || { echo "frames incomplete, not starting"; exit 1; }
exec "$W/miniforge3/bin/python" -u "$P/bots/bot_23_12/code/bot.py" "$1" --queue-dir "$P/bots/bot_23_12" \
     --out "$P/runs/bot_23_12" --work "$W" --hours 2000
