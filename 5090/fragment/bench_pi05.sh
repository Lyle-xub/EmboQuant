#!/usr/bin/env bash
set -euo pipefail

root=${1:?Xubo comparison parent}
out=${2:?fresh sibling output directory}
mode=${3:-joined}
case "$mode" in historical|joined) ;; *) printf 'Expected historical or joined\n' >&2; exit 2 ;; esac
root=$(cd -- "$root" && pwd -P)
[[ $(cd -- "$(dirname -- "$out")" && pwd -P) == "$root" ]] || {
    printf 'Output must be a new child of the Xubo comparison parent\n' >&2
    exit 2
}
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
anchor="$root/20261129-pi05-d2-historical-fragment-v1"
old="$anchor/source/pi05"
source "$HOME/Code/docs/operations/paths.sh"
west="$VLA_CURRENT_ROOT/west-a16-matched-side-20261128"
export QMQ_FRAGMENT_LIBRARY=${QMQ_FRAGMENT_LIBRARY:-"$west/runtime/FlashRT/flash_rt/libflashrt_fragment_sm120.so"}
export QMQ_FRAGMENT_ROUTE=${QMQ_FRAGMENT_ROUTE:-locked}
case "$QMQ_FRAGMENT_ROUTE" in locked|live) ;; *) printf 'Expected locked or live routing\n' >&2; exit 2 ;; esac

mkdir -- "$out"
mkdir -p "$out/inputs" "$out/provenance" "$out/qmq" "$out/source/pi05"
if [[ ${QMQ_PI05_PAI:-0} == 1 ]]; then
    export QMQ_PI05_PAI_LIBRARY="$out/qmq/libqmq_pi05_pai.so"
    bash "$here/build_pi05_pai.sh" "$QMQ_PI05_PAI_LIBRARY"
    sha256sum "$here/pi05_pai_consumer.cu" "$QMQ_PI05_PAI_LIBRARY" > "$out/provenance/pi05-pai-sha256.txt"
fi
cp -L "$anchor/inputs/"{manifest.json,requests.npz} "$out/inputs/"
cp -L "$anchor/provenance/"{source-protocol.sha256,reference-bank-audit.json,README.md,comparison.md} "$out/provenance/"
cp -L "$old/"{pi05_direct_a16.py,pi05_reuse_campaign.py,run_pair.sh} "$out/qmq/"
cp "$here/"{pi05_qmq_fragment.py,qmq_fragment.py,patch_pi05.py} "$out/qmq/"

python3 - "$out/qmq" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
(root / "pi05_historical_fragment.py").write_text("from pi05_qmq_fragment import QMQFragmentBank as HistoricalFragmentBank\n")
runner = root / "run_pair.sh"
source = runner.read_text()
needle = 'for file in "$anchor/build/"*.so; do'
if source.count(needle) != 1:
    raise ValueError("The Xubo timed runner changed around the runtime assembly hook")
source = source.replace(needle, '''cp "$patches/"{qmq_fragment.py,pi05_qmq_fragment.py} "$snapshot/"
"$python" "$patches/patch_pi05.py" campaign "$snapshot/pi05_reuse_campaign.py"
"$python" "$patches/patch_pi05.py" pai "$snapshot/pi05_dynamic_router.py"
'''+needle)
runner.write_text(source)
PY

exec bash "$out/qmq/run_pair.sh" "$out" "qmq-$mode-$QMQ_FRAGMENT_ROUTE" "$mode" "$out/qmq"
