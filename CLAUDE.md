## Commands

- run: `./run.sh out "potion=red potion flask"` (GPU; `./run.sh --help` for options)
- test: `scripts/test.sh` (makes venv/ from requirements.txt when a fresh clone or worktree has none, then runs pytest)
- nightly: `scripts/nightly.sh`
- test-changed: `scripts/test_changed.sh`
- lint: n/a: dropped (kuhy, 2026-11-27)
- coverage: n/a: dropped (kuhy, 2026-11-27)
- coverage-gaps: n/a: dropped (kuhy, 2026-11-27)
- deploy: `git -C ~/src/artgate-gen pull --ff-only && test "$(git -C ~/src/artgate-gen rev-parse HEAD)" = "$(git -C ~/src/artgate-gen rev-parse origin/main)" && cd ~/src/artgate-gen && venv/bin/python -c 'import artgate_gen.server, artgate_gen.pipeline, artgate_gen.sd_cli' && ./run.sh --help | grep -q flux`
