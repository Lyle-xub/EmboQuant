"""Launch the native π0.5 worker in an existing container's prepared environment."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile


SESSION_FILES = (
    "qmq/_worker.py", "qmq/_wire.py", "Thor/reference/native_ab.py", "Thor/reference/flashrt16.py",
    "5090/pi05/native/pi05_native.py", "5090/pi05/native/capture_stages.py",
)


def _mounted(path, host, container):
    local = Path(path)
    if not local.is_absolute():
        return None
    if not local.is_relative_to(host):
        local = local.resolve()
    return str(container / PurePosixPath(local.relative_to(host).as_posix())) if local.is_relative_to(host) else None


def _translate(values, host, container):
    result = []
    for value in values:
        name, equals, payload = value.partition("=")
        if equals and name in ("PYTHONPATH", "LD_LIBRARY_PATH", "PATH"):
            value = name + equals + os.pathsep.join(_mounted(p, host, container) or p for p in payload.split(os.pathsep))
        elif equals:
            value = name + equals + (_mounted(payload, host, container) or payload)
        else:
            value = _mounted(value, host, container) or value
        result.append(value)
    return result


def _stage_session(command, worker, scratch):
    worker_path = Path(command[worker]).resolve(strict=True)
    checkout = worker_path.parents[1]
    spec_path = Path(command[worker + 1]).resolve(strict=True)
    loader = Path(command[worker + 2]).resolve(strict=True)
    if loader != checkout / "Thor/reference/native_ab.py":
        raise ValueError("This mount launcher is for the native Thor π0.5 A/B worker")
    session = json.loads(spec_path.read_bytes())
    if session.get("config") != "pi05" or session.get("arm") not in ("A", "B"):
        raise ValueError("Expected the native π0.5 A/B session")
    for name in SESSION_FILES:
        dest = scratch / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkout / name, dest)
    profile = scratch / "assets.json"
    shutil.copyfile(Path(session["assets"]), profile)
    session["assets"] = str(profile)
    session["work_dir"] = session["run"] = str(scratch)
    stage = scratch / "session.json"
    command[worker:worker + 3] = [str(scratch / "qmq/_worker.py"), str(stage),
                                   str(scratch / "Thor/reference/native_ab.py")]
    return stage, session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--host-root", type=Path, required=True)
    parser.add_argument("--container-root", type=PurePosixPath, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    host = args.host_root.expanduser().resolve(strict=True)
    target = args.container_root
    command = args.command[1:] if args.command[:1] == ["--"] else args.command[:]
    if not host.is_dir() or not target.is_absolute() or not command or command[0] != "env":
        parser.error("Supply the existing bind roots and the env-prefixed QMQ model command")

    scratch = Path(tempfile.mkdtemp(prefix=".qmq-native-", dir=host))
    staged_output = None
    preserve = False
    try:
        worker = next((i for i, value in enumerate(command) if Path(value).name == "_worker.py"), None)
        if worker is not None:
            stage, spec = _stage_session(command, worker, scratch)
            for name in ("checkpoint", "assets", "run", "work_dir"):
                if not (translated := _mounted(spec[name], host, target)):
                    raise ValueError(f"The native π0.5 {name} must be visible through {host}")
                spec[name] = translated
            stage.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        elif "--out" in command:
            index = command.index("--out") + 1
            output = Path(command[index]).expanduser().absolute()
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            if _mounted(output, host, target) is None:
                staged_output = scratch / "results"
                command[index] = str(staged_output)

        result = subprocess.call(["docker", "exec", "-i", "--user", f"{os.getuid()}:{os.getgid()}",
                                  "--workdir", str(target), args.container, *_translate(command, host, target)])
        if staged_output is not None and staged_output.is_dir():
            preserve = True
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"Result location already exists. New output preserved at {staged_output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staged_output), str(output))
            preserve = False
        return result
    finally:
        if not preserve:
            shutil.rmtree(scratch)


if __name__ == "__main__":
    raise SystemExit(main())
