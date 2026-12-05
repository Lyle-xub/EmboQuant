"""Compile, enumerate and benchmark the EmboQuant runtime."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .assets import Assets, resolve_assets_path
from .presets import HARDWARE, MODELS, available, canonical_model, resolve


def _list(args):
    from .router import router_names

    modes = {model: [preset.name for preset in presets]
             for model, presets in available(args.platform, args.model).items()}
    report = {"hardware": args.platform, "default_mode": resolve(next(iter(modes)), args.platform).name,
              "models": modes}
    if args.routers:
        report["routers"] = list(router_names())
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{args.platform} (default {report['default_mode']})")
        for model, names in modes.items():
            aliases = MODELS[model].get("aliases", ())
            label = f"{model} ({', '.join(aliases)})" if aliases else model
            print(f"  {label}  {', '.join(names)}")
        if args.routers:
            print("  Routers  " + ", ".join(report["routers"]))
    return 0


def _router_spec(value):
    if value is not None and value.lstrip().startswith("{"):
        return json.loads(value)
    path = Path(value).expanduser() if value is not None else None
    if path and path.suffix == ".json" and path.is_file():
        return json.loads(path.read_text())
    return value


def _launch_run(profile, preset, output, router, config, manifest, paths):
    from .benchmark import write_json
    from .launch import ROOT, launch_python

    scratch = ROOT / "build" / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="run-", dir=scratch) as root:
        staged = Path(root)
        command = ["-m", "emboquant", "run", preset.hardware, preset.config, preset.name,
                   "--output", str(staged), "--requests", str(manifest)]
        for name, path in paths.items():
            if path is not None:
                command.extend((f"--{name}", str(path)))
        if config is not None:
            copy = staged / "model-config.json"
            write_json(copy, config)
            command.extend(("--config", str(copy)))
        if router is not None:
            spec = _router_spec(router)
            command.extend(("--router", json.dumps(spec) if isinstance(spec, dict) else spec))
        code = launch_python(profile, command)
        for name in ("summary.json", "samples.json", "status.json"):
            result = staged / name
            if not result.is_file():
                raise RuntimeError(f"Model environment exited with status {code} before writing {name}")
            write_json(output / name, json.loads(result.read_text()))
        if code == 0:
            shutil.copyfile(staged / "actions.npy", output / "actions.npy")
        return code


def _path(value):
    return Path(value).expanduser().resolve(strict=True) if value is not None else None


def _run(platform, model, mode, *, checkpoint=None, tokenizer=None, processor=None, requests=None,
         output=None, assets=None, router=None, config=None, stage_only=False):
    from .benchmark import write_json
    from .model_config import load_model_config
    from .sdk import _matching_environment, _model_options, _selected_profile

    preset = resolve(model, platform, mode)
    metadata = dict(hardware=preset.hardware, config=preset.config, mode=preset.name, backend=preset.backend)
    output = Path(output or Path("runs") / platform / preset.config / preset.name).expanduser().resolve()
    status_file = output / "status.json"
    summary_file = output / "summary.json"
    samples_file = output / "samples.json"
    actions_file = output / "actions.npy"
    try:
        explicit_assets = assets is not None or bool(os.environ.get("EMBOQUANT_ASSETS", "").strip())
        file = resolve_assets_path(assets, platform, required=False)
        profile = (Assets.load(file, model=preset.config, require_model=explicit_assets)
                   if file is not None else Assets.empty(model=preset.config))
        selected = _selected_profile(profile, preset)
        if preset.backend != "emboquant" and router is not None:
            raise ValueError("--router applies to EmboQuant modes")
        if config is not None:
            config = load_model_config(_path(config) if isinstance(config, (str, Path)) else config, preset.model)
        options = _model_options(config or {}, preset)
        paths = {"checkpoint": _path(checkpoint), "tokenizer": _path(tokenizer), "processor": _path(processor)}
        manifest = _path(requests or options.get("request_manifest")) or selected.path("request_manifest", required=False)
        if manifest is None:
            raise ValueError("Pass --requests /path/to/manifest.json")
        if stage_only:
            if not (paths["checkpoint"] or _path(options.get("checkpoint")) or selected.path("checkpoint", required=False)):
                raise ValueError("Pass --checkpoint /path/to/checkpoint")
            if preset.backend == "emboquant":
                from .router import build_router

                if router is not None:
                    build_router(_router_spec(router))
            elif preset.model != "smolvla" and not any(
                _path(options.get(key)) or selected.path(key, required=False) for key in ("session_loader", "script")
            ):
                raise ValueError("Set script or session_loader in the reference configuration")
            summary, samples = {"queries": 0}, []
        elif preset.model == "smolvla" and preset.backend != "emboquant" and not _matching_environment(selected, preset):
            code = _launch_run(selected, preset, output, router, config, manifest, paths)
            print(f"{preset.config}/{preset.name} {'PASS' if not code else 'ERROR'}  {output}")
            return code
        elif preset.backend != "emboquant":
            from .references import benchmark_reference

            summary, samples = benchmark_reference(preset, profile, manifest, model_config=config,
                                                   actions_path=actions_file, **paths)
        else:
            if not _matching_environment(profile, preset):
                code = _launch_run(profile, preset, output, router, config, manifest, paths)
                print(f"{preset.config}/{preset.name} {'PASS' if not code else 'ERROR'}  {output}")
                return code
            from .benchmark import measure

            scratch = Path(os.environ["TMPDIR"]) if os.environ.get("EMBOQUANT_IN_PROCESS") and os.environ.get("TMPDIR") else None
            summary, samples = measure(preset, profile, manifest, router=_router_spec(router),
                                       model_config=config, work_dir=scratch, actions_path=actions_file, **paths)
        status = "STAGED" if stage_only else "PASS"
        write_json(summary_file, {**metadata, **summary})
        write_json(samples_file, samples)
        write_json(status_file, {**metadata, "status": status})
        print(f"{preset.config}/{preset.name} {status}  {output}")
        return 0
    except Exception as exc:
        write_json(summary_file, metadata)
        write_json(samples_file, [])
        write_json(status_file, {**metadata, "status": "ERROR", "error": str(exc)})
        print(f"EmboQuant {preset.config}/{preset.name}: {exc}", file=sys.stderr)
        return 1


def _bench(args):
    from .benchmark import write_json
    from .launch import ROOT

    selected = tuple(MODELS) if not args.models else tuple(dict.fromkeys(map(canonical_model, args.models)))
    root = Path(args.output or f"runs/{args.platform}/{args.arm}").expanduser().resolve()
    modes = ["D2", "D1", "D1-CL"]
    if args.arm == "E":
        modes = [f"E-{mode}" for mode in modes]
    env = os.environ.copy()
    python_paths = [str(ROOT)]
    if inherited := env.get("PYTHONPATH"):
        python_paths.append(inherited)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    overrides = []
    for name in ("checkpoint", "tokenizer", "processor", "requests", "assets", "router"):
        if (value := getattr(args, name)) is not None:
            overrides.extend((f"--{name}", value))
    status = {}
    for model in selected:
        status[model] = {}
        for mode in modes:
            output = root / model / mode
            command = [sys.executable, "-B", "-u", "-m", "emboquant", "run",
                       args.platform, model, mode, "--output", str(output), *overrides]
            # Give each measurement a fresh CUDA context and allocator.
            code = subprocess.call(command, env=env)
            status[model][mode] = "ERROR" if code else json.loads((output / "status.json").read_text())["status"]
            if code:
                print(f"Benchmark failed for {model}/{mode}", file=sys.stderr)
    success = all(value == "PASS" for results in status.values() for value in results.values())
    write_json(root / "status.json", {"status": "PASS" if success else "ERROR", "models": status})
    return 0 if success else 1


def _add_model_inputs(parser):
    parser.add_argument("--checkpoint", help="model checkpoint path")
    parser.add_argument("--tokenizer", help="tokenizer model or directory")
    parser.add_argument("--processor", help="processor directory")
    parser.add_argument("--requests", help="benchmark request manifest")
    parser.add_argument("--assets", help="optional fallback profile")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list", help="list supported models, modes and routers")
    listing.add_argument("--platform", choices=HARDWARE, default="thor")
    listing.add_argument("--model")
    listing.add_argument("--routers", action="store_true")
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(handler=_list)

    run = commands.add_parser("run", help="benchmark a model in one execution mode")
    run.add_argument("platform", choices=HARDWARE)
    run.add_argument("model")
    run.add_argument("mode", nargs="?", default=None)
    run.add_argument("--output")
    _add_model_inputs(run)
    run.add_argument("--router")
    run.add_argument("--config")
    run.add_argument("--stage-only", action="store_true")
    run.set_defaults(handler=lambda args: _run(
        args.platform, args.model, args.mode, output=args.output, assets=args.assets,
        router=args.router, config=args.config, stage_only=args.stage_only, checkpoint=args.checkpoint,
        tokenizer=args.tokenizer, processor=args.processor, requests=args.requests))

    bench = commands.add_parser("bench", help="benchmark D or E modes across models")
    models = bench.add_mutually_exclusive_group()
    models.add_argument("--all", action="store_true")
    models.add_argument("--models", nargs="+")
    bench.add_argument("--platform", choices=HARDWARE, default="thor")
    bench.add_argument("--arm", choices=("D", "E"), default="D")
    _add_model_inputs(bench)
    bench.add_argument("--router")
    bench.add_argument("--output")
    bench.set_defaults(handler=_bench)

    build_parser = commands.add_parser("build", help="compile the Thor CUDA library")
    build_parser.add_argument("--build-dir", default="build")
    build_parser.add_argument("--assets")
    build_parser.add_argument("--model", default="pi05")
    build_parser.add_argument("--jobs", type=int)

    def build(args):
        from .build import build as compile_library

        if args.jobs is not None and args.jobs < 1:
            raise ValueError("--jobs must be positive")
        return compile_library(args.build_dir, assets=args.assets, model=args.model, jobs=args.jobs)

    build_parser.set_defaults(handler=build)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"EmboQuant: {exc}\n")
