"""Build an instrumented copy of the historical device MLP switch."""

from pathlib import Path
import sys


def replace(text, changes):
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError(f"The two-band router changed around {old!r}")
        text = text.replace(old, new)
    return text


root = Path(sys.argv[1])
cuda_source = (root / "router.cu").read_text()
cuda_source = replace(cuda_source, (
    ("float* diagnostics, int* forced,\n                                      cudaGraphConditionalHandle handle)",
     "float* diagnostics, int* forced, int* natural, int* before_floor,\n                                      cudaGraphConditionalHandle handle)"),
    ("    int force = *forced;\n    if (force >= 0) plan = force;\n    desired[slot] = 2*(plan+1);",
     "    natural[slot] = 2*(plan+1);\n"
     "    int force = *forced;\n"
     "    if (force >= 0) plan = force;\n"
     "    before_floor[slot] = 2*(plan+1);\n"
     "    if (slot < 45 && plan == 0) plan = 1;\n"
     "    desired[slot] = 2*(plan+1);"),
    ("int slot, int* desired, float* features, int* forced,\n                                        cudaGraph_t* bodies)",
     "int slot, int* desired, float* features, int* forced,\n"
     "                                        int* natural, int* before_floor, cudaGraph_t* bodies)"),
    ("&slot,&desired,&features,&forced,&handle", "&slot,&desired,&features,&forced,&natural,&before_floor,&handle"),
))
(root / "router_vlm_floor4.cu").write_text(cuda_source)

python_path = root / "pi05_dynamic_router.py"
python_source = replace(python_path.read_text(), (
    ('[p,p,ct.c_int,p,p,p,ct.c_int,p,p,p,ct.POINTER(p)]', '[p,p,ct.c_int,p,p,p,ct.c_int,p,p,p,p,p,ct.POINTER(p)]'),
    ('        self.executed = torch.empty_like(self.desired)\n',
     '        self.executed = torch.empty_like(self.desired)\n'
     '        self.natural = torch.empty_like(self.desired)\n'
     '        self.before_floor = torch.empty_like(self.desired)\n'),
    ('self.diagnostic.data_ptr() if audit else None,force_ptr,children)',
     'self.diagnostic.data_ptr() if audit else None,force_ptr,\n'
     '                self.natural.data_ptr(),self.before_floor.data_ptr(),children)'),
    ('                elif audit:\n                    graph.stop_branch(slot,bits)',
     '                elif audit or stage != "action":\n                    graph.stop_branch(slot,bits)'),
    ('router=Router(runtime,builds/"librouter.so")', 'router=Router(runtime,builds/"librouter_floor4.so")'),
))
compile(python_source, str(python_path), "exec")
python_path.write_text(python_source)
