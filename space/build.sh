#!/bin/bash
# Fill a Hugging Face Space checkout with the UI from this repo.
#
#   git clone https://huggingface.co/spaces/ORG/NAME /path/to/space
#   bash space/build.sh /path/to/space
#   cd /path/to/space && git add -A && git commit -m "Update UI" && git push
#
# app.py is api/ui.py unchanged: it reads API_URL and API_TOKEN from the
# Space's secrets. Run again after changing api/ui.py.
set -euo pipefail
OUT=${1:?usage: build.sh SPACE_CHECKOUT}
[ -d "$OUT/.git" ] || { echo "$OUT is not a git checkout of the Space"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
cp "$HERE/../api/ui.py" "$OUT/app.py"
cp "$HERE/requirements.txt" "$OUT/requirements.txt"
cp "$HERE/card.md" "$OUT/README.md"
echo "updated $OUT: app.py, requirements.txt, README.md"
