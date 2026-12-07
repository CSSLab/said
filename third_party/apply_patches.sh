#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}
VERL_SRC=${VERL_SRC:-$HERE/verl}
BRANCH=said

INSTALL=0
for arg in "$@"; do
    case "$arg" in
        --install) INSTALL=1 ;;
        *) echo "usage: $0 [--install]" >&2; exit 2 ;;
    esac
done

log() { echo "[apply_patches] $*"; }
die() { echo "[apply_patches] error: $*" >&2; exit 1; }

command -v git >/dev/null || die "git not found on PATH"

VERL_COMMIT=$(head -1 "$HERE/VERL_BASE_COMMIT.txt" | tr -d '[:space:]')
[ -n "$VERL_COMMIT" ] || die "VERL_BASE_COMMIT.txt is empty"

if [ ! -e "$VERL_SRC" ]; then
    tmp="$VERL_SRC.incoming.$$"
    rm -rf "$tmp"
    log "cloning https://github.com/volcengine/verl.git into $VERL_SRC"
    if ! git clone --filter=blob:none https://github.com/volcengine/verl.git "$tmp" 2>/dev/null; then
        rm -rf "$tmp"
        git clone https://github.com/volcengine/verl.git "$tmp" || { rm -rf "$tmp"; die "clone failed"; }
    fi
    mv "$tmp" "$VERL_SRC"
fi
[ -d "$VERL_SRC/.git" ] || die "$VERL_SRC exists and is not a git checkout"
git -C "$VERL_SRC" cat-file -e "${VERL_COMMIT}^{commit}" 2>/dev/null \
    || die "$VERL_SRC does not contain commit $VERL_COMMIT"

PATCH="$HERE/verl-said.patch"
[ -f "$PATCH" ] || die "patch file missing: $PATCH"

if git -C "$VERL_SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
    log "verl: patch already applied"
else
    if [ -n "$(git -C "$VERL_SRC" status --porcelain)" ]; then
        die "verl: working tree at $VERL_SRC has local changes"
    fi
    log "verl: checking out $VERL_COMMIT on branch $BRANCH"
    git -C "$VERL_SRC" checkout -B "$BRANCH" "$VERL_COMMIT" >/dev/null 2>&1 \
        || die "verl: could not check out $VERL_COMMIT"
    git -C "$VERL_SRC" apply --check "$PATCH" \
        || die "verl: $(basename "$PATCH") does not apply cleanly at $VERL_COMMIT"
    git -C "$VERL_SRC" apply "$PATCH"
    git -C "$VERL_SRC" add -A
    git -C "$VERL_SRC" -c user.name="said" -c user.email="said@localhost" \
        commit -q -m "Apply SAID patch"
    log "verl: patch applied on $BRANCH"
fi

if [ "$INSTALL" = "0" ]; then
    log "done. Run with --install or pip install -e $VERL_SRC --no-deps."
    exit 0
fi

command -v "$PYTHON" >/dev/null || die "PYTHON=$PYTHON not found"
log "installing verl from $VERL_SRC"
"$PYTHON" -m pip install -e "$VERL_SRC" --no-deps || die "verl install failed"

"$PYTHON" - <<'PY' || die "verl SAID estimator check failed"
from verl.trainer.ppo.core_algos import get_adv_estimator_fn
fn = get_adv_estimator_fn("grpo_said")
assert fn is not None
print("[apply_patches] verl SAID hook OK")
PY
log "done"
