"""Write retained CogACT residuals directly into their captured output slots."""

import argparse
from pathlib import Path


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected CogACT source anchor: {old}")
    return source.replace(old, new)


def patch(source):
    source = replace(
        source,
        '        self.capture_times = []\n',
        '        self.capture_times = []\n'
        '        self.residual_direct = os.environ.get("QMQ_COGACT_RESIDUAL_DIRECT") == "1"\n',
    )
    source = replace(
        source,
        '    def compute(self, names, pixels, tokens, noise, plan, chunk_in, retain):',
        '    def compute(self, names, pixels, tokens, noise, plan, chunk_in, retain, retained_out=None):',
    )
    source = replace(
        source,
        '                previous = h - initial if need_step or step in retain else None\n',
        '                if retained_out is not None and step in retain:\n'
        '                    previous = torch.sub(h, initial, out=retained_out[step])\n'
        '                else:\n'
        '                    previous = h - initial if need_step or step in retain else None\n',
    )
    source = replace(
        source,
        '            return self.device_routed(key,values,names,plan,sources,retain,outer)',
        '            direct = self.residual_direct and bool(retain)\n'
        '            return self.device_routed((*key, direct),values,names,plan,sources,retain,outer)',
    )
    source = replace(
        source,
        '                incoming={step:source.residual.clone() for step,source in sources.items()}\n'
        '                def run():\n'
        '                    actions,residuals=self.compute(names,static[:-2],static[-2],static[-1],plan,incoming,retain)\n',
        '                incoming={step:source.residual.clone() for step,source in sources.items()}\n'
        '                retained_out = None\n'
        '                def run():\n'
        '                    actions,residuals=self.compute(names,static[:-2],static[-2],static[-1],plan,incoming,retain,retained_out)\n',
    )
    source = replace(
        source,
        '                        self.port.active_width=bit\n'
        '                        run()\n'
        '                finally:\n'
        '                    self.port.active_width=None\n'
        '            stream.synchronize()\n',
        '                        self.port.active_width=bit\n'
        '                        warm_output = run()\n'
        '                finally:\n'
        '                    self.port.active_width=None\n'
        '                if key[-1]:\n'
        '                    retained_out = {step: torch.empty_like(residual) for step, residual in zip(retain, warm_output[1], strict=True)}\n'
        '            stream.synchronize()\n',
    )
    source = replace(
        source,
        '                        if output is None:\n'
        '                            output=allocate(raw)\n'
        '                        copy_tensors(output,raw)\n',
        '                        if output is None:\n'
        '                            if retained_out is None:\n'
        '                                output=allocate(raw)\n'
        '                            else:\n'
        '                                output=(allocate(raw[0]), tuple(retained_out[step] for step in retain))\n'
        '                        if retained_out is None:\n'
        '                            copy_tensors(output,raw)\n'
        '                        else:\n'
        '                            copy_tensors(output[0],raw[0])\n',
    )
    compile(source, "<CogACT residual output patch>", "exec")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = patch(args.input.read_text(encoding="utf-8"))
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(result)


if __name__ == "__main__":
    main()
