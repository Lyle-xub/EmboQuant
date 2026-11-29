"""Add the no-compile G arm to the exact archived GR00T A/B driver."""

import argparse
import hashlib
from pathlib import Path


BASE_SHA256 = "996ca13101678e51b90787cabecef073567d558eec58339bbf64798fdd830795"


def patch_source(source):
    changes = (
        (
            '    compiled, compile_times = prepare_compile(policy, fullgraph=fullgraph)\n',
            '    compiled, compile_times = ([], []) if arm == "G" else prepare_compile(policy, fullgraph=fullgraph)\n',
        ),
        (
            '        if not compiled:\n',
            '        if arm == "B" and not compiled:\n',
        ),
        (
            '            "compile_backend": "inductor",\n'
            '            "compile_fullgraph": fullgraph,\n'
            '            "compile_scope": "native GR00T DiT forward",\n',
            '            "compile_backend": None if arm == "G" else "inductor",\n'
            '            "compile_fullgraph": None if arm == "G" else fullgraph,\n'
            '            "compile_scope": None if arm == "G" else "native GR00T DiT forward",\n',
        ),
        (
            '    rows = measure(out, payload, lambda i, _: call(i), reps=reps, start_sequence=policy.reset)\n',
            '    before_timed_replays = graph.replays if graph is not None else 0\n'
            '    rows = measure(out, payload, lambda i, _: call(i), reps=reps, start_sequence=policy.reset)\n'
            '    if graph is not None:\n'
            '        config["timed_graph_replays"] = graph.replays - before_timed_replays\n'
            '        if config["timed_graph_replays"] != len(rows):\n'
            '            raise RuntimeError("Each timed request must replay one CUDA Graph")\n',
        ),
        (
            '        config.update(profile(out / "graph-trace.json.gz", lambda: call(0)))\n',
            '        config.update(profile(out / "graph-trace.json.gz", lambda: call(0)))\n'
            '        if arm == "G":\n'
            '            if config["inductor_symbols"] or config["cuda_graph_launches"] != 1:\n'
            '                raise RuntimeError("Graph-only trace contains compiled symbols or an unexpected replay count")\n'
            '            config["torch_compile_calls"] = 0\n',
        ),
        (
            '        "first_compile_and_native_query_wall_s": first_compiled_query,\n',
            '        "first_compile_and_native_query_wall_s": None if arm == "G" else first_compiled_query,\n'
            '        "first_uncompiled_native_query_wall_s": first_compiled_query if arm == "G" else None,\n',
        ),
        (
            '    cli.add_argument("arm", choices=("A", "B", "D"))\n',
            '    cli.add_argument("arm", choices=("A", "B", "G", "D"))\n',
        ),
        (
            '    if NATIVE_GRAPH:\n'
            '        sys.path.append(NATIVE_GRAPH)\n'
            '    main()\n',
            '    if NATIVE_GRAPH:\n'
            '        sys.path.append(NATIVE_GRAPH)\n'
            '    if len(sys.argv) >= 3 and sys.argv[2] == "G":\n'
            '        with patch.object(torch, "compile", side_effect=RuntimeError("torch.compile called in G")):\n'
            '            main()\n'
            '    else:\n'
            '        main()\n',
        ),
    )
    for original, updated in changes:
        if source.count(original) != 1:
            raise ValueError(f"Expected one source anchor: {original!r}")
        source = source.replace(original, updated, 1)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = args.base.read_bytes()
    if hashlib.sha256(base).hexdigest() != BASE_SHA256:
        raise ValueError("GR00T baseline source does not match the archived A/B driver")
    patched = patch_source(base.decode("utf-8"))
    compile(patched, str(args.output), "exec")
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(patched)


if __name__ == "__main__":
    main()
