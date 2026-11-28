"""Lossless microblock reference coding. Only calibration images from the independent anchor episode serve as compression references."""
import base64,hashlib,io,json
from pathlib import Path
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
SHIFTS=((0,0),(-8,0),(8,0),(0,-8),(0,8),(-8,-8),(8,8),(-8,8),(8,-8))
BS=16
def h(a):
 x=np.asarray(a);s=hashlib.sha256();s.update(str(x.shape).encode());s.update(x.dtype.str.encode());s.update(x.tobytes());return s.hexdigest()
def webp(a):
 f=io.BytesIO();Image.fromarray(a).save(f,format='WEBP',lossless=True,method=4);return f.getvalue()
def unwebp(bytes_):
 return np.array(Image.open(io.BytesIO(bytes_)).convert('RGB'),dtype=np.uint8)
def predicted(refs,idx):
    height,width=refs[0].shape[:2];out=np.empty_like(refs[0])
    for n in np.unique(idx):
        ri,si=divmod(int(n),len(SHIFTS));dy,dx=SHIFTS[si];x=np.roll(refs[ri],(dy,dx),(0,1))
        keep=np.repeat(np.repeat(idx==n,BS,axis=0),BS,axis=1)
        out[keep]=x[keep]
    return out
def best_map(x,refs):
    H,W=x.shape[:2];assert H%BS==W%BS==0
    sample=x[::4,::4].astype('int16');best=np.full((H//BS,W//BS),1e9);indices=np.zeros_like(best,dtype='uint16')
    ns=BS//4
    for r,ref in enumerate(refs):
        sample_ref=ref[::4,::4].astype('int16')
        for j,(dy,dx) in enumerate(SHIFTS):
            error=np.abs(np.roll(sample_ref,(dy//4,dx//4),(0,1))-sample)
            sad=error.reshape(H//BS,ns,W//BS,ns,3).sum(axis=(1,3,4))
            better=sad<best;best[better]=sad[better];indices[better]=r*len(SHIFTS)+j
    return indices
def encode(x,refs):
    idx=best_map(x,refs); pred=predicted(refs,idx)
    delta=(x-pred).view('int8').astype('int16');z=(2*np.abs(delta)-(delta<0)).astype('uint8')
    raw,rel=webp(x),webp(z)
    if len(raw)<len(rel)+idx.nbytes:return False,raw,np.empty((0,),dtype='uint16')
    return True,rel,idx
def decode(x,idx,refs,relative):
    z=unwebp(x)
    if not relative:return z
    v=z.astype('int16');delta=(v//2)^( -(v%2) )
    return (predicted(refs,idx).astype('int16')+delta).astype('uint8')
def main():
    manifest=json.loads((D/'split_manifest.json').read_text())['rows'];rows=[];all_hash={}
    anchor=[r['data_file'] for r in manifest if r['episode_id']=='t0-e2']
    anchors={k:[np.load(D/fname)[k] for fname in anchor] for k in ['front','wrist']}
    out=D/'compressed';out.mkdir(exist_ok=True)
    for r in manifest:
        with np.load(D/r['data_file'],allow_pickle=False) as z:all_hash[r['data_file']]={k:h(z[k]) for k in ('instruction','front','wrist','state')}
    for ep in sorted({r['episode_id'] for r in manifest if r['split']=='calibration' and r['episode_id']!='t0-e2'}):
        targets=sorted([r for r in manifest if r['episode_id']==ep],key=lambda r:r['query_id'])
        prev={k:list(v) for k,v in anchors.items()};records=[];packet={}
        for j,r in enumerate(targets):
            with np.load(D/r['data_file'],allow_pickle=False) as z:
                record={'file':r['data_file'],'instruction':str(z['instruction']),'hashes':all_hash[r['data_file']],'relative':{}}
                packet[f'state{j}']=z['state']
                for k in ('front','wrist'):
                    x=z[k];use,b,ids=encode(x,prev[k]);assert np.array_equal(decode(b,ids,prev[k],use),x)
                    packet[f'{k}{j}']=np.frombuffer(b,'uint8');packet[f'{k}map{j}']=ids;record['relative'][k]=use;prev[k].append(x)
                records.append(record)
        f=out/(ep+'.npz');np.savez_compressed(f,**packet,meta=np.frombuffer(json.dumps({'anchor':anchor,'records':records}).encode(),'uint8'))
        rows.append(dict(episode_id=ep,data_file=f.relative_to(D).as_posix(),data_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size,split='calibration',query_id=0))
        print(ep,f.stat().st_size,flush=True)
    (D/'compressed_manifest.json').write_text(json.dumps({'rows':rows},indent=2))
    (D/'semantic_manifest.json').write_text(json.dumps(all_hash,indent=2))
if __name__=='__main__':main()
