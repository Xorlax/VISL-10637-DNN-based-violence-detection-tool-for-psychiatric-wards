#!/bin/bash
# Pack the environment and pretrained weights for the cluster machine (run on the login machine).
# The split and its frames are copied by copy_frames.py. Frames it can't read: copy its
# unreadable_frames.txt to bots/stage/unreadable_frames_602020.txt first, then they are packed too.
set -u
cd /ugproj/visl-prj10637; S=bots/stage
pack(){ out=$1; shift; tar -cf "$S/$out.part" "$@" && mv "$S/$out.part" "$S/$out" && echo "$(date +%T) packed $out $(du -h $S/$out | cut -f1)" || echo "FAILED $out"; }
pack env.tar --exclude=miniforge3/pkgs miniforge3 &
[ -s $S/unreadable_frames_602020.txt ] && pack missing_602020.tar -h -C data/rose_frames_602020 --transform='s,^,data/rose_frames_602020/,' -T "$PWD/$S/unreadable_frames_602020.txt" &
pack small.tar -C "$HOME/.cache/torch" hub/checkpoints &
wait; echo PACK_DONE
