"""Check the exact-v8-to-W4 diff for both routed and non-routed VLM projections."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


VLM = "backbone.model.model."
BLOCK = re.compile(r"^backbone\.model\.model\.(visual\.blocks|language_model\.layers)\.\d+\.")
VLM_SLOTS = ("qwen3vl_vit_forward.", "qwen3vl_llm_forward.")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def floor(name, widths):
    return [4 if width == 2 and name.startswith(VLM) else width for width in widths]


def proof(folder, anchor):
    install_path = folder / "installation.json"
    install = read(install_path)
    old_plan, new_plan = (item["per_projection_plan"] for item in (anchor, install))
    expected_plan = {name: floor(name, widths) for name, widths in old_plan.items()}
    assert new_plan == expected_plan and install["action_step_widths"] == anchor["action_step_widths"]
    promoted = [name for name in old_plan if old_plan[name] != new_plan[name]]
    vlm = {name: widths for name, widths in new_plan.items() if name.startswith(VLM)}
    fixed = [name for name in vlm if BLOCK.match(name) is None]
    assert len(vlm) == 216 and len(fixed) == 8 and len(promoted) == 52
    assert all(2 not in widths for widths in vlm.values())
    assert all(vlm[name] == old_plan[name] == [8] for name in fixed)
    assert all(BLOCK.match(name) for name in promoted)
    raw, final = (item["packed_banks"] for item in (anchor, install))
    assert len(raw) == len(final)
    packed_backends = Counter()
    for before, after in zip(raw, final, strict=True):
        name = before["name"]
        expected = {**before, "widths": sorted(set(floor(name, before["widths"])))}
        assert expected == after
        if name in promoted:
            packed_backends[after["backend"]] += 1
        if name in fixed:
            assert after["backend"] == "PortBank" and after["widths"] == before["widths"] == [4, 8]
    assert packed_backends == {"PortBank": 64}

    routes = read(folder / "vlm-floor-proof.json")
    selected = list(zip(routes["slot_labels"], routes["original_widths"], routes["executed_widths"], strict=True))
    assert len(selected) == 40 and sum(old == 2 for _, old, _ in selected) == 10
    assert all(new == (4 if old == 2 else old) for _, old, new in selected)
    branches = routes["gpu_audit_with_physical_children"]["branches"]
    fallback = [(r["slot"], r["executed_bits"]) for r in branches if r["bits"] == 2 and
                r["slot"].startswith(VLM_SLOTS)]
    assert fallback == [(label, 4) for label, *_ in selected]
    return dict(status="PASS", installation_sha256=sha(install_path), route_receipt_sha256=sha(folder / "vlm-floor-proof.json"),
                vlm_projection_count=len(vlm), logical_routed_promotions=promoted, promoted_packed_bindings=packed_backends,
                dense_boundaries=anchor["dense_boundaries"], fixed_merger_projections={name: vlm[name] for name in fixed},
                routed_vlm_slots=len(selected), mapped_routed_slots=sum(old == 2 for _, old, _ in selected),
                w2_fallback_actual_widths=dict(fallback), action_step_widths=anchor["action_step_widths"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("attempt")
    args = parser.parse_args()
    root = args.run / "arms/groot" / args.attempt
    previous = (args.run.parent / "20261129-router-flashrt-w8/arms/groot/router-exact-v8/QG128-full/installation.json")
    anchor = read(previous)
    results = {key: proof(root / f"task-{key:02d}", anchor) for key in (0, 9)}
    result = dict(status="PASS", exact_v8_anchor_sha256=sha(previous), task_proofs=results)
    with (args.run / "provenance" / f"groot-{args.attempt}-projection-floor.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
