"""Install QMQ Fragment hooks into a copied π0.5 archive source."""

import sys
from pathlib import Path


def replace_one(source, needle, replacement):
    if source.count(needle) != 1:
        raise ValueError(f"Archived π0.5 code changed around {needle!r}")
    return source.replace(needle, replacement)


def patch_campaign(source):
    source = replace_one(source, '    lock = torch.from_numpy(route // 2 - 1).to("cuda")',
                         '    lock = torch.from_numpy(route // 2 - 1).to("cuda")\n'
                         '    live = os.environ.get("QMQ_FRAGMENT_ROUTE", "locked") == "live"')
    source = replace_one(source, '        router.forced.copy_(lock[index])',
                         '        if live:\n            router.forced.fill_(-1)\n'
                         '        else:\n            router.forced.copy_(lock[index])')
    source = replace_one(source, 'or not np.array_equal(widths, route[index])',
                         'or (not live and not np.array_equal(widths, route[index]))')
    source = replace_one(source, '    if not errors["d2_anchor_bit_exact"]:',
                         '    if not live and not errors["d2_anchor_bit_exact"]:')
    return replace_one(source, 'cpu_timing="CPU decoded observations through locked real GPU live graph to normalized CPU actions",',
                       'cpu_timing="CPU decoded observations through CUDA conditional graph to normalized CPU actions",\n'
                       '         route_mode="unforced device MLP" if live else "frozen matched route with device scorer",')


def patch_router(source):
    source = replace_one(source, 'from pi05_qg128_gate_band import BandBank as QG128Bank',
                         'from pi05_qmq_fragment import QMQFragmentBank as QG128Bank')
    source = replace_one(source, '        styles=full.prepare_styles(model,bank)',
                         '        if gate_band:\n'
                         '            bank.direct_a16_scope = os.environ.get("QMQ_PI05_FRAGMENT_MODE", "joined")\n'
                         '            bank.style_fragment = True\n'
                         '        styles=full.prepare_styles(model,bank)')
    source = replace_one(source, '        router=Router(runtime,builds/',
                         '        if gate_band:\n'
                         '            bank.install_direct_consumers()\n'
                         '        router=Router(runtime,builds/')
    source = replace_one(source, 'operand="NVFP4" if bits<=4 else "FP8"',
                         'operand="historical Fragment BF16" if bits<=4 else "FP8"')
    return patch_pai(source)


def patch_pai(source):
    return replace_one(source, '            bank.install_direct_consumers()\n',
                       '            bank.install_direct_consumers()\n'
                       '            if pai_receipt := bank.verify_pai():\n'
                       '                save(args.out/"pai-consumer-check.json", pai_receipt)\n')


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    path = Path(path)
    patch = {"router": patch_router, "campaign": patch_campaign, "pai": patch_pai}[mode]
    modified = patch(path.read_text(encoding="utf-8"))
    compile(modified, str(path), "exec")
    path.write_text(modified, encoding="utf-8")
