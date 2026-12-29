#!/bin/bash
# Run a command with a virtual display and record it: bash screen.sh <output folder> <command ...>   (RViz without a monitor)
# Needs .pkgs/xvfb/root: the Ubuntu packages xvfb, x11-xkb-utils, libxfont2, libfontenc1, libxkbfile1 unpacked there.
OUT="$1"; shift; ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; X="$ROOT/.pkgs/xvfb/root"; FB="$(mktemp -d)"; D=":$((RANDOM % 400 + 100))"
export APPTAINER_BIND="$X/usr/bin/xkbcomp:/usr/bin/xkbcomp"
bash "$ROOT/ros_env.sh" bash -c '
export LD_LIBRARY_PATH="$1/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"; "$1/usr/bin/Xvfb" "$2" -screen 0 1600x900x24 -fbdir "$3" -nolisten tcp & X=$!; sleep 3
python "$GS_ROOT/scripts/grab_screen.py" "$3/Xvfb_screen0" "$4" .5 & G=$!
export DISPLAY="$2" LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe QT_X11_NO_MITSHM=1; shift 4; "$@"; code=$?
kill $G; wait $G; kill $X; exit $code' _ "$X" "$D" "$FB" "$OUT" "$@"
