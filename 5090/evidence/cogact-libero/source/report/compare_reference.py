"""Compare the independent reference process to hybrid queries sharing input and noise."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_csv(path, rep_key):
    with path.open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    result={(int(r[rep_key]),int(r["case"])):r for r in rows}
    if len(result)!=len(rows):
        raise ValueError("Duplicate paired input and repetition")
    return result


def main():
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid",type=Path,default=root/"paired/libero-v2")
    parser.add_argument("--control",type=Path,default=root/"controls/libero-reference-v1")
    args=parser.parse_args()
    hybrid=json.loads((args.hybrid/"status.json").read_bytes())
    control=json.loads((args.control/"status.json").read_bytes())
    method=json.loads((args.hybrid/"method.json").read_bytes())
    assert control["status"]==hybrid["status"]=="PASS"
    assert hybrid["checkpoint"]["checkpoint_sha256"]==control["checkpoint"]["checkpoint_sha256"]
    assert method["input_archive_sha256"]==control["frozen_inputs_sha256"]
    first=read_csv(args.hybrid/"timing.csv","repetition")
    second=read_csv(args.control/"timing.csv","rep")
    assert first.keys()==second.keys()
    arms=("native","fixed","D1","D2")
    time_samples={k:[] for k in arms}
    action_diff={k:[] for k in arms[1:]}
    with (np.load(args.hybrid/"actions.npz",allow_pickle=False) as a,
          np.load(args.control/"actions.npz",allow_pickle=False) as b):
        for key in sorted(first):
            row,ref=first[key],second[key]
            assert (row["sequence"],row["query_index"])==(ref["sequence"],ref["query_index"])
            base_key=f"r{key[0]}-c{key[1]}-"
            for k in arms:
                measured=(row if k.startswith("D") else ref)[k.lower()+"_ms"]
                time_samples[k].append(float(measured))
                if k!="native":
                    x=(a if k.startswith("D") else b)[base_key+k]
                    y=b[base_key+"native"]
                    assert x.shape==y.shape==(16,7) and np.isin(x[:,-1],[-1,1]).all()
                    delta=np.abs(x[:8,:6]-y[:8,:6])
                    action_diff[k].append((delta.mean(),delta.max(),int((x[:8,6]!=y[:8,6]).sum())))
    quantiles={k:np.percentile(t,[50,90]) for k,t in time_samples.items()}
    result={"pairs_per_arm":len(first),"checkpoint_sha256":hybrid["checkpoint"]["checkpoint_sha256"],
            "fixture_sha256":control["frozen_inputs_sha256"],
            "measurement":"Native and fixed are interleaved within the control process. D1 and D2 are interleaved within the hybrid process. Comparisons across processes share inputs, noise, and the CPU query boundary.",
            "arms":{}}
    for k,(p50,p90) in quantiles.items():
        result["arms"][k]=dict(p50_ms=p50,p90_ms=p90,native_p50_over_arm=quantiles["native"][0]/p50)
        if k!="native":
            err=np.array(action_diff[k])
            result["arms"][k].update(physical_first8_mae_vs_native=err[:,0].mean(),physical_first8_max_vs_native=err[:,1].max(),
                                    first8_gripper_mismatches_vs_native=int(err[:,2].sum()),first8_gripper_checks=len(first)*8)
    dest=root/"report/matched-reference.json"
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result["arms"],indent=2))


if __name__=="__main__":
    main()
