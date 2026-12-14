#!/usr/bin/env bash
# publish.sh -- publish validated showcase bundles to the showcase branch.
#
#   tools/showcase/publish.sh --bundle DIR [--bundle DIR ...]
#                             [--branch showcase] [--remote origin]
#                             [--allow-dirty]
#
# Each bundle is validated again before anything is pushed. A bundle whose
# manifest says build.dirty is refused unless --allow-dirty is given: a dirty
# record is not reproducible from its source commit. The branch is replaced
# with one commit holding <backend>/ for every bundle, a top-level manifest.json
# naming the backends, and a README.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

BRANCH="showcase"
REMOTE="origin"
ALLOW_DIRTY=0
BUNDLES=()
DIRTY_BACKENDS=()

usage() {
  echo "usage: publish.sh --bundle DIR [--bundle DIR ...]" \
       "[--branch showcase] [--remote origin] [--allow-dirty]" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle) BUNDLES+=("$2"); shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --remote) REMOTE="$2"; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    -h|--help) usage ;;
    *) echo "publish.sh: unknown option $1" >&2; usage ;;
  esac
done
[[ ${#BUNDLES[@]} -gt 0 ]] || usage
# Resolve before the script changes into its temporary tree.
for i in "${!BUNDLES[@]}"; do
  BUNDLES[$i]="$(cd "${BUNDLES[$i]}" && pwd)"
done
case "$BRANCH" in
  main|master) echo "publish.sh: refusing to replace $BRANCH" >&2; exit 2 ;;
esac

for bundle in "${BUNDLES[@]}"; do
  python3 "$HERE/bundle.py" validate --bundle "$bundle" || {
    echo "publish.sh: $bundle did not validate; nothing was published" >&2
    exit 1
  }
done

DIRTY=()
for bundle in "${BUNDLES[@]}"; do
  if [[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["build"]["dirty"])' \
        "$bundle/manifest.json")" == "True" ]]; then
    DIRTY+=("$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["backend"])' \
      "$bundle/manifest.json")")
  fi
done
if [[ ${#DIRTY[@]} -gt 0 && "$ALLOW_DIRTY" != "1" ]]; then
  echo "publish.sh: refusing to publish a dirty bundle: ${DIRTY[*]}" >&2
  echo "publish.sh: build.dirty is true, so the record is not reproducible from its source commit." >&2
  echo "publish.sh: make the tracked tree clean, run the SHOWCASE GATE again, and publish the new bundle:" >&2
  echo "publish.sh:   git status --porcelain --untracked-files=no   # must print nothing" >&2
  echo "publish.sh:   bash ci/run_real.sh --only showcase" >&2
  echo "publish.sh:   bash tools/showcase/publish.sh --bundle build-real/showcase/simx/bundle" >&2
  echo "publish.sh: --allow-dirty is for a private test branch only." >&2
  exit 1
fi

REMOTE_URL="$(git -C "$ROOT" remote get-url "$REMOTE")"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cd "$TMP"
git init -q -b "$BRANCH"
BACKENDS=()
for bundle in "${BUNDLES[@]}"; do
  backend="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["backend"])' \
    "$bundle/manifest.json")"
  mkdir -p "$TMP/$backend"
  cp -a "$bundle"/. "$TMP/$backend/"
  BACKENDS+=("$backend")
  dirty="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["build"]["dirty"])' \
    "$bundle/manifest.json")"
  if [[ "$dirty" == "True" ]]; then
    DIRTY_BACKENDS+=("$backend")
    echo "publish.sh: WARNING: the $backend bundle is dirty; the branch README" \
         "will say it is not reproducible" >&2
  fi
done

python3 - "$TMP" "${BACKENDS[@]}" <<'PY'
import datetime, hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
backends = sys.argv[2:]
doc = {
    "schema": 1,
    "created_at": datetime.datetime.now(datetime.timezone.utc)
                          .strftime("%Y-%m-%dT%H:%M:%SZ"),
    "backends": {},
}
for backend in backends:
    path = root / backend / "manifest.json"
    doc["backends"][backend] = {
        "manifest": f"{backend}/manifest.json",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
(root / "manifest.json").write_text(json.dumps(doc, indent=2) + "\n")
PY

{
  echo "# showcase"
  echo
  echo "Written by \`tools/showcase/publish.sh\` and force-pushed on every"
  echo "passing SHOWCASE GATE: the recorded workload, one directory per backend,"
  echo "each with a \`manifest.json\` of the build SHA, tool versions and file"
  echo "digests. A bundle that does not validate is never published. A dirty"
  echo "bundle is refused unless --allow-dirty is given."
  echo
  echo "Backends: ${BACKENDS[*]}."
  echo
  echo "Source commit: $(git -C "$ROOT" rev-parse HEAD)."
  if [[ ${#DIRTY_BACKENDS[@]} -gt 0 ]]; then
    echo
    echo "**Warning:** ${DIRTY_BACKENDS[*]} was recorded from a dirty tree. It is"
    echo "not reproducible from the source commit. Do not treat its cycles as a"
    echo "reproduction of that commit."
  fi
} > README.md

git add -A
git -c user.name="showcase" -c user.email="showcase@gridworkz.com" \
  commit -q -m "Showcase bundle for $(git -C "$ROOT" rev-parse --short HEAD)"
# Carry the checkout's auth header (GitHub Actions) into the temporary repo,
# so a workflow can push without putting a token in the command line.
while IFS= read -r header; do
  [[ -n "$header" ]] && git config --add http.https://github.com/.extraheader "$header"
done < <(git -C "$ROOT" config --get-all http.https://github.com/.extraheader 2>/dev/null || true)
git push -q --force "$REMOTE_URL" "$BRANCH"
echo "publish.sh: published ${BACKENDS[*]} to $BRANCH"
