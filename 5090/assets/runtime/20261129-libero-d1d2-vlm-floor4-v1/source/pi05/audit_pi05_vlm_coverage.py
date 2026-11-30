"""Check the whole VLM floor scope against the source and full projection archive."""

import hashlib
import json
from pathlib import Path
import sys


def receipt(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


run = Path(sys.argv[1])
attempt = sys.argv[2]
source = run / "source/pi05" / attempt
arms = run / "arms/pi05" / attempt
parent = run.parent
projection_proof = parent / "20261128-pi05-w4a4-residual-norm/arms/pi05/paired-v2/graph-proof.json"
historical = json.loads(projection_proof.read_text())["capture"]["fused-o-down"]["physical_projected_calls"]
vlm = [row for row in historical if row[2] == -1]
fixed = [dict(projection=name, planned_width=bits, rows=rows) for name, layer, _, bits, rows in vlm if layer is None]
fixed_names = ["vision_patch_embedding_w", "encoder_multi_modal_projector_w"]
if [row["projection"] for row in fixed] != fixed_names or [row["planned_width"] for row in fixed] != [4, 4]:
    raise ValueError("The non-routed VLM map differs")
bank = source / "pi05_dynamic_consumer_bank.py"
transcode = source / "pi05_qg128_stream.py"
if 'if self.active is None or layer is None:\n            return 4\n' not in bank.read_text():
    raise ValueError("The fixed W4 projection guard is missing")
if 'widths = WIDTHS if layer is not None' not in transcode.read_text():
    raise ValueError("The fixed projections unexpectedly pack wider or narrower branches")
upstream_path = parent / "20261128-v1/provenance/flashrt-upstream/source-path.txt"
frontend = Path(upstream_path.read_text().strip()) / "flash_rt/frontends/torch/pi05_rtx.py"
if 'embeds_bf16_cuda' not in frontend.read_text():
    raise ValueError("The native BF16 prompt cache changed")
clamp = source / "router_vlm_floor4.cu"
if 'if (slot < 45 && plan == 0) plan = 1;' not in clamp.read_text():
    raise ValueError("The device floor scope differs")
for task in (0, 9):
    cfg = json.loads((arms / f"task{task}/actual-config.json").read_text())
    if cfg['vlm_slots'] != list(range(45)) or cfg['action_slots'] != list(range(45, 55)):
        raise ValueError("The rollout scope differs")
report = dict(status="PASS", physical_ancestor_vlm_projection_count=len(vlm), routed_slots=45,
              non_routed_fixed_projections=fixed, prompt_embedding="native BF16",
              source=[receipt(p) for p in (projection_proof, bank, transcode, frontend, clamp)])
(arms / "vlm-coverage-audit.json").write_text(json.dumps(report, indent=2) + "\n")
