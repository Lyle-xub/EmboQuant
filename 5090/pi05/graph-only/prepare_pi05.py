"""Create the standalone CUDA Graph arm from the measured OpenPI runner."""

import argparse
from pathlib import Path
import hashlib


PARENT_SHA256 = "4a290be76f4966bd109b1c0fb5cd409e11dce2cce75159537171c3cc1321a009"


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"The pinned runner changed around {old!r}")
    return source.replace(old, new)


def prepare(source):
    original = source.read_bytes()
    if hashlib.sha256(original).hexdigest() != PARENT_SHA256:
        raise ValueError(f"Unexpected measured runner SHA-256 at {source}")
    text = original.decode()
    start = text.index("        from torch._inductor import config as inductor_config\n")
    end = text.index("    def copy_inputs(", start)
    suffix = '''        if not model.pi05:
            raise ValueError("The captured suffix mask is specific to π0.5")
        (out / "captured_suffix.py.txt").write_text(install_capture_rewrites(model, "embed_suffix", {
            "torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)":
                "torch.zeros(len(att_masks), dtype=embs.dtype, device=embs.device)",
            "att_masks = att_masks[None, :].expand(bsize, len(att_masks))":
                "att_masks[:1].fill_(1)\\n    att_masks = att_masks[None, :].expand(bsize, len(att_masks))",
        }))

'''
    text = text[:start] + suffix + text[end:]
    text = replace(text, 'choices=("A", "B")', 'choices=("A", "G")')
    text = replace(text, 'if args.arm == "B" else None', 'if args.arm == "G" else None')
    text = replace(text, ' or not self.compiles:', ':')
    text = replace(text, 'Compiled native warmup failed', 'CUDA Graph warmup failed')
    text = replace(text, 'compile_scope=args.compile_scope if graph_fn else None',
                   'compile_scope=None, torch_compile_calls=0')
    text = replace(text, 'if __name__ == "__main__":\n    main()', '''def reject_compile(*args, **kwargs):
    raise RuntimeError("torch.compile invoked in the CUDA Graph-only experiment")


if __name__ == "__main__":
    with patch.object(torch, "compile", reject_compile):
        main()''')
    compile(text, str(source), "exec")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(prepare(args.baseline))


if __name__ == "__main__":
    main()
