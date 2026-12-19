#!/bin/bash
# Start (or restart) the bots on the cluster. Usage: bots/start_bots.sh [Maors_bot] [Matans_bot]
cd /ugproj/visl-prj10637 || exit 1
for b in ${@:-Maors_bot Matans_bot}; do
  [ -f "bots/$b.queue" ] || { echo "no queue bots/$b.queue"; continue; }
  if [ -n "$(squeue -h -u "$USER" -n "$b")" ]; then echo "$b is already running"; continue; fi
  sbatch -J "$b" -p part-ugproj --qos=qos-ugproj -A acct-ugproj -w ece-ugproj1 --gres=gpu:1 -c 10 --mem=40G \
         -t 22:00:00 --requeue --open-mode=append -o "bots/logs/$b.log" bots/bot_job.sh "$b"
done
