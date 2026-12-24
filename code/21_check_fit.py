"""Recheck Q estimates, freeze both full-training logit models before test scoring."""
import csv, runpy
from pathlib import Path
import numpy as np
from scipy.sparse import hstack
root=Path(__file__).resolve().parents[1]
out=root/'output/final_test'
out.mkdir(exist_ok=True)
m=runpy.run_path(str(root/'code/05_logit_m4.py'))
names,blocks=m['load']()
names.append('Distance_sq')
for i,(x,y,r) in enumerate(blocks):
    blocks[i]=(hstack([x,x[:,1].power(2)],format='csr'),y,r)
def read(path):
    with (root/'output'/path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
q=read('logit_q/logit_m4_coefficients.csv')
ref=[t for t in read('tables/logit_distance.csv') if t['model']=='M4Q']
assert names==[t['term'] for t in q]==[t['term'] for t in ref]
for k in ['coefficient','route_cluster_se']:
    np.testing.assert_allclose([float(t[k]) for t in q],[float(t[k]) for t in ref],atol=1e-7)
b,I,a,_,err=m['fit'](blocks,start=np.array([float(t['coefficient']) for t in q]))
print('M4Q score',err,flush=True)
b0,_,_,_,err=m['fit'](blocks,hhi=False,start=b)
print('restricted score',err,flush=True)
freq=sum(np.asarray(x.sum(axis=0)).ravel() for x,y,r in blocks)/6174948
with (out/'weights.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['term','no_hhi','with_hhi','train_mean'])
    w.writerows(zip(names,b0,b,freq))
