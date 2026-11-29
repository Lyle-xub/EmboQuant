"""Add a paired wall-clock and phase timing experiment to QMQ's staged CogACT runner."""

import importlib.util
from pathlib import Path
import shutil


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one CogACT staging anchor: {old!r}")
    return source.replace(old, new)


def prepare(*, campaign, model, run, source, launcher, env):
    if (campaign, model) != ("latency", "cogact"):
        raise ValueError("Expected the CogACT latency campaign")
    extension = Path(env["QMQ_FRAGMENT_STAGE"])
    spec = importlib.util.spec_from_file_location("qmq_baseline_fragment", extension)
    fragment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fragment)
    fragment.prepare(campaign=campaign, model=model, run=run, source=source, launcher=launcher, env=env)
    runtime = source / "cogact_sbq.py"
    text = runtime.read_text(encoding="utf-8")
    before_profile = "    profile_pair(engine,requests,arms,args.out,receipts)\n"
    text = replace(text, before_profile, "    import qmq_paired_phases\n"
        "    qmq_paired_phases.benchmark(engine, requests, receipts, args.out, ReuseController, verify_rows)\n"
        + before_profile)
    if env.get("QMQ_COGACT_DIAG_CLOCK", "1") == "1":
        unset = "unset QG128_COGACT_MATCHED_STATIC QG128_COGACT_TEST_PARTITIONS QG128_COGACT_PREFIX_EVENTS QG128_PORT_REPEAT_PROBE\n"
        launcher.write_text(replace(launcher.read_text(encoding="utf-8"), unset,
            unset + "export QG128_COGACT_PREFIX_EVENTS=1\n"), encoding="utf-8")
        text = replace(text, 'tuple(torch.cuda.Event(enable_timing=True,external=True) for _ in range(2))',
                       'tuple(torch.cuda.Event(enable_timing=True,external=True) for _ in range(3))')
        text = replace(text, '            self.save_probe(f"step_{step}",x)\n',
                       '            self.save_probe(f"step_{step}",x)\n        self.record_prefix(2)\n')
        text = replace(text, '        begin,end=self.last_prefix_clock\n'
                       '        return dict(gpu_prefix_ms=begin.elapsed_time(end))',
                       '        begin, boundary, end = self.last_prefix_clock\n'
                       '        return dict(gpu_prefix_ms=begin.elapsed_time(boundary),\n'
                       '                    gpu_dit_ms=boundary.elapsed_time(end))')
    compile(text, str(runtime), "exec")
    runtime.write_text(text, encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("qmq_paired_phases.py"), source / "qmq_paired_phases.py")
