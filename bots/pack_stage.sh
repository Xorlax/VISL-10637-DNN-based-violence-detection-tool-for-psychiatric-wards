#!/bin/bash
# Pack the environment, frames, splits and pretrained weights for the cluster machine (run on the login machine).
set -u
cd /ugproj/visl-prj10637; S=bots/stage
pack(){ out=$1; shift; tar -cf "$S/$out.part" "$@" && mv "$S/$out.part" "$S/$out" && echo "$(date +%T) packed $out $(du -h $S/$out | cut -f1)" || echo "FAILED $out"; }
pack env.tar --exclude=miniforge3/pkgs miniforge3 &
for s in train val; do for c in Fight NonFight; do pack frames_${s}_$c.tar data/rose_frames/$s/$c & done; done
pack small.tar data/rose_splits/train.csv data/rose_splits/val.csv -C "$HOME/.cache/torch" hub/checkpoints &
wait; echo PACK_DONE
