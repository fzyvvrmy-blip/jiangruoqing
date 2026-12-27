"""Route and route-month matched samples; fixed effects profiled by script 12."""
import runpy,sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
a=runpy.run_path('code/32_reduced_checks.py')
fit=runpy.run_path('code/12_route_checks.py')['fit']
q=a['q'];out=a['out'];cache=a['cache']
results=[]
for mixed in (False,True):
    tag='type' if mixed else 'main'
    group='o,d,mo' if mixed else 'o,d'
    test=' and min(lcc)<max(lcc)' if mixed else ''
    q(f"""create or replace temp table valid as select {group},(row_number() over(order by {group})-1)::int gi
        from f group by {group} having min(y)<max(y){test}""")
    ref=a['base'] if not mixed else {row['term']:float(row['beta']) for row in a['read'](out/(tag+'.csv'))}
    for absorb in (True,False):
        label=tag+('_within' if absorb else '_matched')
        gl=a['setup'].__globals__
        gl.update(mode=label,extra=[],condition=f'join valid using({group})')
        numerics=['LogOriginTraffic','LogDestTraffic','CarrierRate']
        gl['nums']['LCC']='lcc'
        if mixed:numerics+=['LCC']
        else:numerics+=['HHI','LogMarketSize','RouteRate']
        cats=['dow','hr'] if mixed else ['mo','dow','hr','c']
        if not absorb:
            cats+=['o','d']
            if mixed:cats+=['mo']
            numerics+=['Distance1000','DistanceSq']
            if mixed:numerics+=['HHI','LogMarketSize','RouteRate']
        gl['layers']=[(numerics,cats)]
        names,_,blocks=a['build'](1)
        used=sum(np.asarray(X.getnnz(axis=0)).ravel() for X,_,_ in blocks)>0
        used[0]=not absorb
        # Avoid holding the same design in RAM twice.
        keys=[t for t,u in zip(names,used) if u]
        init=np.zeros(len(keys)) if absorb else np.array([ref[t] for t in keys])
        spec=[]
        for m,(X,y,r) in enumerate(blocks,1):
            mp=np.zeros(6665,dtype=int)
            for j,i in q("select r,gi from routes join valid using(o,d)"+(f" where mo={m}" if mixed else '')).fetchall():mp[j]=i
            if not used.all():
                X=X[:,used]
                for suffix,v in zip('vip',[X.data,X.indices,X.indptr]):np.save(cache/f'{label}0{m}{suffix}.npy',v)
                X=csr_matrix(tuple(np.load(cache/f'{label}0{m}{s}.npy',mmap_mode='r') for s in 'vip'),shape=X.shape)
            spec.append((X,y,r,mp[r]))
        assert sum(len(y) for x,y,r,g in spec)==(2684671 if mixed else 6174494)
        results.extend(fit(label,spec,keys,init,['LCC'] if mixed else ['HHI','LogMarketSize'],absorb))
        # Script 12 scales non-HHILag1 slopes by log(1.1); HHI is already in units of 0.1.
        for row in results:
            if row[0]==label and row[1]=='HHI':row[11]/=np.log(1.1)
        a['write']('matched','spec term n events routes groups beta se p low high pp iterations score ll',results)
        del spec,X,blocks
        for p in cache.glob(label+'[0-9]*.npy'):p.unlink()
