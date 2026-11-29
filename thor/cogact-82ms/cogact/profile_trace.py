"""Reduce physical CUPTI intervals from an isolated CogACT Chrome trace."""
import gzip
import json
from pathlib import Path
import sys


def reduce(path):
    with gzip.open(path,"rt",encoding="utf-8") as data:
        events=json.load(data)["traceEvents"]
    regions=[e for e in events if e.get("ph")=="X" and e.get("cat")=="user_annotation"
             and e.get("name","").startswith("CogACT full query ")]
    physical=[e for e in events if e.get("ph")=="X" and e.get("cat") in ("kernel","gpu_memcpy","gpu_memset")]
    kernels={}
    clocks=[]
    for region in sorted(regions,key=lambda e:e["ts"]):
        start=region["ts"]
        limit=start+region["dur"]
        sample=sorted((e for e in physical if start<=e["ts"] and e["ts"]+e["dur"]<=limit+1),key=lambda e:e["ts"])
        if not sample: raise ValueError(f"Missing physical CUPTI events for {region['name']}")
        covered=0.
        left=right=sample[0]["ts"]
        for e in sample:
            a,b=e["ts"],e["ts"]+e["dur"]
            if a>right:
                covered+=right-left
                left=a
            right=max(right,b)
            if e["cat"]=="kernel":
                v=kernels.setdefault(e["name"],[0,0.])
                v[0]+=1
                v[1]+=e["dur"]
        total=right-sample[0]["ts"]
        covered+=right-left
        clocks.append(dict(query=region["name"],actual_kernel_launches=sum(e["cat"]=="kernel" for e in sample),
                           physical_events=len(sample),cpu_annotation_ms=region["dur"]/1e3,
                           first_to_last_device_ms=total/1e3,physical_interval_union_ms=covered/1e3,
                           between_physical_intervals_ms=(total-covered)/1e3))
    if len(regions)!=4 or len(kernels)<10:
        raise ValueError(f"Unexpected trace scope: {len(regions)} CPU queries, {len(kernels)} kernels")
    ranks=sorted((dict(kernel=k,launches=n,cumulative_kernel_ms_per_query=dur/(1e3*len(regions)))
                  for k,(n,dur) in kernels.items()),key=lambda v:-v["cumulative_kernel_ms_per_query"])
    return dict(clock_unit="ms",queries=clocks,kernels=ranks)


if __name__=="__main__":
    p,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps(reduce(p),indent=2))
