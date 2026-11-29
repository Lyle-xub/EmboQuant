"""Make the minimal reuse hooks in the isolated two-band anchor snapshot."""

import sys
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"The two-band anchor changed around {old!r}")
    return source.replace(old, new)


source = Path(sys.argv[1]).read_text()
replacements = (
    ('builds = args.run/"build"', 'builds = args.run/"build/pi05"'),
    ('calibration_archive=args.run/"calibration/calibration.npz"',
     'calibration_archive=Path(__file__).parent/"calibration.npz"'),
    ('args.run/"source/mlp-weights.npz"', 'Path(__file__).parent/"mlp-weights.npz"'),
    ('        self.bank.active = stage, layer, width\n',
     '        residuals = getattr(self, "action_residuals", None)\n'
     '        if residuals is not None and stage == "action":\n'
     '            call = residuals.wrap(layer, call)\n'
     '            if residuals.skips(layer):\n'
     '                return call()\n'
     '        self.bank.active = stage, layer, width\n'),
    ('                if audit:\n                    graph.stop_branch(slot,bits)\n',
     '                residuals = getattr(self, "action_residuals", None)\n'
     '                if residuals is not None and stage == "action":\n'
     '                    graph.stop_branch(slot,residuals.marker(layer,bits))\n'
     '                elif audit:\n'
     '                    graph.stop_branch(slot,bits)\n'),
    ('                if len(record) != expected or any(v[2] != bits for v in record):\n',
     '                if residuals is not None and stage == "action" and residuals.skips(layer):\n'
     '                    expected = 0\n'
     '                if len(record) != expected or any(v[2] != bits for v in record):\n'),
    ('                    run_locked_campaign(args,router,data,manifest,ids,identity,band_arms,"band_arm",details)\n',
     '                    from pi05_reuse_campaign import run_reuse_campaign\n'
     '                    run_reuse_campaign(args,router,data,manifest,ids,identity,details)\n'),
)
for old, new in replacements:
    source = replace_once(source, old, new)
compile(source, sys.argv[2], "exec")
Path(sys.argv[2]).write_text(source)
