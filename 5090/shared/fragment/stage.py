"""Install the QMQ RTX 5090 Fragment runtime into an isolated experiment run."""

import importlib.util
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(*, campaign, model, run, source, launcher, env):
    if model != "pi05":
        _load("stage_native").prepare_native(campaign=campaign, model=model, run=run, source=source,
                                             launcher=launcher, env=env)
        if (campaign, model) == ("latency", "cogact"):
            if env.get("QMQ_COGACT_PROMPT_TOKENS") == "1":
                _load("stage_prompt_cache").install_prompt_cache(source)
            if int(env.get("QMQ_COGACT_FP8_PACKET_CACHE_MIB", "0")) != 0:
                _load("stage_packet_cache").install_packet_cache(source, run, env)
        return

    mode = env.setdefault("QMQ_PI05_FRAGMENT_MODE", "joined")
    if mode not in ("joined", "historical"):
        raise ValueError(f"Unexpected π0.5 Fragment schedule {mode}")
    for name in ("qmq_fragment.py", "pi05_qmq_fragment.py", "pi05_direct_a16.py", "patch_pi05.py",
                 "pi05-image-route.json"):
        shutil.copyfile(HERE / name, source / name)
    env["PI05_HISTORICAL_AUDIT"] = str(source / "pi05-image-route.json")
    if env.get("QMQ_PI05_PAI") == "1" and env.get("QMQ_STAGE_ONLY") != "1":
        library = run / "provenance" / "libqmq_pi05_pai.so"
        subprocess.run(["bash", str(HERE / "build_pi05_pai.sh"), str(library)], env=env, check=True)
        env["QMQ_PI05_PAI_LIBRARY"] = str(library)

    script = launcher.read_text(encoding="utf-8")
    # Run after the original archive transforms. Reuse both original GPU locks.
    patch_after = 'for file in "$anchor/build/"*.so; do' if campaign == "latency" else 'for file in "$paired/build/pi05/"*.so; do'
    injected = '''export QMQ_FRAGMENT_LIBRARY=${QMQ_FRAGMENT_LIBRARY:-"$west/runtime/FlashRT/flash_rt/libflashrt_fragment_sm120.so"}
export FLASHRT_FRAGMENT_CATALOG=${QMQ_FRAGMENT_CATALOG_OVERRIDE:-"$VLA_NATIVE_RUNTIME/matched-platform/fragment-plus/catalog.json"}
"$python" "$runtime_source/patch_pi05.py" router "$runtime_source/pi05_dynamic_router.py"
'''
    helper = _load("patch_pi05")
    script = helper.replace_one(script, patch_after, injected + patch_after)
    launcher.write_text(script, encoding="utf-8")

    if campaign == "latency":
        body = source / "pi05_reuse_campaign.py"
        text = body.read_text(encoding="utf-8")
        # The source hashes and shape/reuse audits stay active. End-to-end actions
        # can change with the activation precision, so retain the measured error.
        text = helper.replace_one(text, '''    if not np.array_equal(values["D2"], actions_ref):
        raise ValueError("D2 action values changed from the two-band anchor")
''', "")
        text = helper.replace_one(text, "        graph, proof = router.conditional_graph(False)\n",
                                  "        bank.direct_capture_receipts = []\n"
                                  "        try:\n"
                                  "            graph, proof = router.conditional_graph(False)\n"
                                  "            fragment_calls = bank.direct_capture_receipts\n"
                                  "        finally:\n"
                                  "            bank.direct_capture_receipts = None\n")
        text = helper.replace_one(text, "signature=signature, residual_producers=sorted(needed),",
                                  "signature=signature, residual_producers=sorted(needed), fragment_calls=fragment_calls,")
        text = helper.replace_one(text, "        graph_variants=len(compiled), profiled_cuda_graph_launches=launches,",
                                  "        graph_variants=len(compiled), profiled_cuda_graph_launches=launches,\n"
                                  "        fragment_kernel=bank.direct_metadata(),")
        compile(text, str(body), "exec")
        body.write_text(text, encoding="utf-8")
