#!/bin/sh
# Installs what the scripts need and is not there yet. Safe to run again.
unset PYTHONPATH            # in the Higgsfield sandbox it names a folder that pip may not read
here=$(cd "$(dirname "$0")" && pwd)
need=$(python3 - <<'PY'
import importlib.util as u
print(*[p for m,p in (('numpy','numpy'),('scipy','scipy'),('cv2','opencv-python-headless'),('skimage','scikit-image'),('shapely','shapely'),('numba','numba')) if not u.find_spec(m)])
PY
)
if [ -n "$need" ]; then
  echo "installing: $need"
  get="python3 -m pip install -q --disable-pip-version-check"
  $get $need 2>/dev/null || $get --user $need 2>/dev/null || $get --user --break-system-packages $need || exit 1
fi
command -v ffmpeg >/dev/null || echo "ffmpeg is missing: play.py can write pages but no films"
cd "$here" && python3 -B draw.py --help >/dev/null && echo "ready"
