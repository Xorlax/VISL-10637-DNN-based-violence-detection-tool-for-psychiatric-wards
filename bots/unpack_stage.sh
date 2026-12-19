#!/bin/bash
# Unpack bots/stage/*.tar to the local disk of the cluster machine. Each archive only once;
# a lock lets two bots on the same machine share the folder.
P=/ugproj/visl-prj10637; W=/tmp/visl_bots_$USER
[ -d "$W" ] || exit 0          # not on the cluster machine
exec 9>"$W/lock"; flock 9
for t in "$P"/bots/stage/*.tar; do
  m="$W/done_$(basename "$t")"
  [ -e "$m" ] || { tar -xf "$t" -C "$W" && touch "$m" && echo "unpacked $(basename "$t")" || echo "FAILED to unpack $t"; } &
done; wait
