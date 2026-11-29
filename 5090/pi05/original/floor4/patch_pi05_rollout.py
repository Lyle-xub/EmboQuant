"""Adapt the isolated two-band snapshot for a single real LIBERO task prompt."""

from pathlib import Path
import re
import sys


def edit(path, changes):
    code = path.read_text()
    for old, new in changes:
        if code.count(old) != 1:
            raise ValueError(f"{path.name}: unexpected anchor around {old!r}")
        code = code.replace(old, new)
    compile(code, str(path), "exec")
    path.write_text(code)


root = Path(sys.argv[1])
edit(root / "pi05_dynamic_router.py", (
    ('archive = args.run/"inputs/requests.npz"', 'archive = args.run/"inputs/requests.npz"'),
    ('model,bounds,ids,checkpoint = load_model(args.model_root,data)',
     'from pi05_task_rollout import task_prompt\n'
     '    model_input = {**data, "instruction": [task_prompt()]}\n'
     '    model,bounds,ids,checkpoint = load_model(args.model_root,model_input)'),
    ('            bank.install_groups(physical)',
     '            bank.install_groups([(name, layer, step, bits, pipe.encoder_seq_len if name.startswith("encoder_") else rows)\n'
     '                                 for name, layer, step, bits, rows in physical])'),
    ('        calibration=router.calibrate(calibration_archive,Path(__file__).parent/"mlp-weights.npz")',
     '        from pi05_task_rollout import load_router_calibration\n'
     '        calibration=load_router_calibration(args,router)'),
    ('                    from pi05_reuse_campaign import run_reuse_campaign\n'
     '                    run_reuse_campaign(args,router,data,manifest,ids,identity,details)',
     '                    from pi05_task_rollout import run_task_rollout\n'
     '                    run_task_rollout(args,router,data,ids,identity,details)'),
    ('                    graph.stop_branch(slot,residuals.marker(layer,bits))',
     '                    graph.stop_branch(slot,residuals.marker(layer,bits))'),
))
edit(root / "pi05_qg128_prefix_opt.py", (
    ('self.pending_down is not None or (rows,hidden)!=(526,16384)',
     'self.pending_down is not None or (rows,hidden)!=(self.pipe.encoder_seq_len,16384)'),
    ('(rows,n,k,pk)!=(526,2048,16384,16384)', '(rows,n,k,pk)!=(self.pipe.encoder_seq_len,2048,16384,16384)'),
))
for name, cls in (("pi05_qg128_gate_epilogue.py", "EpilogueBank"), ("pi05_qg128_gate_band.py", "BandBank")):
    file = root / name
    source = file.read_text()
    prefix, body = source.split(f"class {cls}(", 1)
    body = re.sub(r"\bROWS\b", "self.pipe.encoder_seq_len", body)
    code = prefix + f"class {cls}(" + body
    compile(code, str(file), "exec")
    file.write_text(code)
