# Golden run scripts

Scripts that launch and watch the v4 golden run on a rented node. The run state lives on R2 (`r2:p3achygo/v4`), so a new node continues from the newest model.

| script | runs on | purpose |
|---|---|---|
| `local/deploy.sh PORT HOST` | your machine | set up a new node and launch the run (about 40 min) |
| `local/worker.sh DIR BUILD VAL_DS` | your machine | add this machine's GPU as a self-play worker |
| `local/watch.py OUT_DIR PORT HOST` | your machine | poll every 5 min, exit with a message on a problem or a rising val loss |
| `local/match.sh GEN OUT_DIR` | your machine | 96 games vs KataGo s5095 |
| `node/setup.sh` | node | downloads, build, 3-min throughput test, state checks, launch |
| `node/resume.sh` | node | (re)start the run in tmux from the state on disk, also after a reboot |
| `node/{loop,shuffle,push_loop,prune_goldens_loop,bridge,telemetry}.sh` | node | the tmux windows |
| `node/status.py` | node | one JSON line of health numbers and losses, used by `watch.py` |

Notes:
- `push_loop.sh` writes to `r2:p3achygo/v4` every 10 minutes. It never deletes. `prune_goldens_loop.sh` deletes local golden chunks only after a size check against R2.
- `deploy.sh` copies your `rclone.conf` (R2 credentials) to the node.
- A gen needs `games_per_gen` new games after the shuffler starts. Games from before a crash stay in the window but do not count.
- If a host crashes at full load, put for example `0,1,2` in `/root/scratch/golden/GPUS_OVERRIDE` and restart the run.
