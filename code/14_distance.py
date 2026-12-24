"""Distance curvature checks. Run from CourseProject with the M4 dependencies."""
import runpy
from pathlib import Path
import csv
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit, ndtr
m=runpy.run_path(str(Path(__file__).with_name('05_logit_m4.py')))
out=m['OUT']
names,blocks=m['load']()
cut=names.index('Origin_'+next(t[7:] for t in names if t.startswith('Origin_')))
with (out/'logit_m4_coefficients.csv').open(encoding='utf-8-sig') as f:
    orig=list(csv.DictReader(f))
assert [t['term'] for t in orig]==names
start=np.array([float(t['coefficient']) for t in orig])
rows=[]
def estimate(label,data,terms,hhi,initial):
    b,I,a,steps,err=m['fit'](data,hhi,start=initial)
    n=sum(len(y) for x,y,r in data)
    g=1+int(max(r.max() for x,y,r in data))
    k=a.sum()
    S=np.zeros((g,len(b)))
    ll=delta=0
    for x,y,r in data:
        z=x@b
        ll+=(y*z-np.logaddexp(0,z)).sum()
        group=m['csr_matrix']((y-expit(z),(r,np.arange(len(y)))),shape=(g,len(y)))
        S+=(group@x).toarray()
        base=z-b[3]*x[:,3].toarray().ravel()
        delta+=(expit(base+.6*b[3])-expit(base+.5*b[3])).sum()
    U=np.linalg.solve(I[np.ix_(a,a)],S[:,a].T)
    V=U@U.T*g/(g-1)*(n-1)/(n-k)
    se=np.sqrt(V.diagonal())
    for t,c,s in zip(np.array(terms)[a],b[a],se):
        rows.append([label,t,c,s,2*ndtr(-abs(c/s)),n,g,2*k-2*ll,100*delta/n if hhi else ''])
    print(label,[(v[1],round(v[2],6),round(v[4],6)) for v in rows if v[0]==label and v[1] in names[1:4]+['Distance_sq']],2*k-2*ll,100*delta/n,flush=True)
    return b
def squared(x):
    return hstack([x,x[:,1].power(2)],format='csr')
small=[(squared(x[:,:cut]),y,r) for x,y,r in blocks]
terms=names[:cut]+['Distance_sq']
b=estimate('M2Q',small,terms,False,None)
estimate('M3Q',small,terms,True,b)
del small
for i,(x,y,r) in enumerate(blocks):
    blocks[i]=(squared(x),y,r)
estimate('M4Q',blocks,names+['Distance_sq'],True,np.r_[start,0])
with (out/'logit_distance.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow('model term coefficient route_cluster_se p_value flights routes AIC hhi_05_to_06_pp'.split())
    w.writerows(rows)
