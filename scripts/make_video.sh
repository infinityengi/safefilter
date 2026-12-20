#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
output=${1:-"$root/docs/assets/demo.mp4"}
cd "$root"

ffmpeg -nostdin -hide_banner -loglevel error -n \
    -f lavfi -i 'color=c=0x142238:s=960x540:r=25:d=4' \
    -ignore_loop 1 -i docs/assets/smoke_replay.gif \
    -ignore_loop 1 -i docs/assets/hero_spielberg.gif \
    -ignore_loop 1 -i docs/assets/gazebo_replay.gif \
    -filter_complex_threads 1 -filter_complex "
      [0:v]drawtext=text='SafeFilter':fontsize=64:fontcolor=white:x=(w-tw)/2:y=205,
        drawtext=text='Predictive command filtering | Simulation only':fontsize=26:
          fontcolor=white:x=(w-tw)/2:y=300,setsar=1[title];
      [1:v]fps=25,scale=-2:448,pad=960:540:(ow-iw)/2:0:color=0x142238,
        drawtext=text='Synthetic smoke replay | Paired proposed and filtered paths':
          fontsize=24:fontcolor=white:x=(w-tw)/2:y=478,setsar=1[smoke];
      [2:v]fps=25,scale=-2:448,pad=960:540:(ow-iw)/2:0:color=0x142238,
        drawtext=text='Spielberg | Historical simulation, provenance not reverified':
          fontsize=24:fontcolor=white:x=(w-tw)/2:y=478,setsar=1[racing];
      [3:v]fps=25,scale=-2:448,pad=960:540:(ow-iw)/2:0:color=0x142238,
        drawtext=text='Local Gazebo | Filtered replay, no observed collision contrast':
          fontsize=24:fontcolor=white:x=(w-tw)/2:y=478,setsar=1[gazebo];
      [title][smoke][racing][gazebo]concat=n=4:v=1:a=0[v]
    " -map '[v]' -c:v libx264 -threads 2 -crf 20 -pix_fmt yuv420p -movflags +faststart "$output"
