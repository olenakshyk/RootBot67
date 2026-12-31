#!/usr/bin/env bash
# move_warrior.py з worktree PR #112; кожен рух руки й гріппера чекає Enter (step.py).
#   bash mw.sh --from 7 --to 6 --dry-run
# Шлях до worktree з кирилицею, тому команда загорнута у скрипт з ASCII-шляхом.
WORKTREE="${WORKTREE:-$HOME/Десктоп/robot_project/RootBot67-pr112}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$WORKTREE" || exit 1
PYTHONPATH="$PWD/src" exec /home/olena/miniconda3/envs/rootbot314/bin/python \
  "$HERE/step.py" scripts/move_warrior.py "$@"
