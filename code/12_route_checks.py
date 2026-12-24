"""Additional fixed-effect checks, separate from the report. Run from CourseProject."""
from pathlib import Path
import csv
import runpy
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, ndtr

m4=runpy.run_path(str(Path(__file__).with_name('05_logit_m4.py')))
out=m4['OUT']
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def fit(label,blocks,names,init,targets,absorbed):
    # Profile out independent group intercepts using the Schur complement of
    # the Bernoulli information matrix. No regularization or sampling.
    n=sum(len(y) for X,y,r,q in blocks)
    events=sum(int(y.sum()) for X,y,r,q in blocks)
    G=len(np.unique(np.concatenate([r for X,y,r,q in blocks])))
    k=len(names)
    b=init.copy()
    J=1+max(int(q.max()) for X,y,r,q in blocks) if absorbed else 0
    a=np.zeros(J)
    if absorbed:
        ones=np.zeros(J); totals=np.zeros(J)
        for X,y,r,q in blocks:
            ones+=np.bincount(q,y,minlength=J)
            totals+=np.bincount(q,minlength=J)
        assert np.all((ones>0)&(ones<totals))
        a=np.log(ones/(totals-ones))
    print(label,n,events,G,J,k,flush=True)
    for iteration in range(25):
        H=np.zeros((k,k)); s=np.zeros(k)
        D=np.zeros(J); u=np.zeros(J); B=np.zeros((J,k))
        for X,y,r,q in blocks:
            p=expit(X@b+(a[q] if absorbed else 0))
            w=p*(1-p); e=y-p
            H+=(X.T @ X.multiply(w[:,None]).tocsr()).toarray()
            s+=X.T@e
            if absorbed:
                D+=np.bincount(q,w,minlength=J)
                u+=np.bincount(q,e,minlength=J)
                B+=(csr_matrix((w,(q,np.arange(len(y)))),shape=(J,len(y)))@X).toarray()
        err=max(abs(s).max(),abs(u).max(initial=0))
        if absorbed:
            H-=B.T@(B/D[:,None])
            s-=B.T@(u/D)
        if err<1e-5: break
        step=np.linalg.solve(H,s)
        if absorbed:
            step_a=(u-B@step)/D
            scale=min(1.,3/max(1.,abs(step_a).max()))
            a+=scale*step_a
            b+=scale*step
        else:
            b+=step
    else: raise RuntimeError('Logit did not converge')
    np.linalg.cholesky(H)
    scores=np.zeros((6665,k));changes=dict.fromkeys(targets,0.)
    ll=0.
    for X,y,r,q in blocks:
        z=X@b+(a[q] if absorbed else 0)
        ll+=(y*z-np.logaddexp(0,z)).sum()
        scores+=(csr_matrix((y-expit(z),(r,np.arange(len(y)))),shape=(6665,len(y)))@X).toarray()
        for t in targets:
            j=names.index(t)
            if t=='LCC':
                base=z-X[:,j].toarray().ravel()*b[j]
                changes[t]+=(expit(base+b[j])-expit(base)).sum()
            else:
                # Average local probability slope, scaled to .1 HHI or 10% more flights.
                p=expit(z)
                changes[t]+=(p*(1-p)).sum()*b[j]*(.1 if t=='HHILag1' else np.log(1.1))
    # Intercept scores vanish within each route or route-month. Clusters
    # are whole routes, so their scores are already orthogonalized at the MLE.
    influence=np.linalg.solve(H,scores.T)
    se=np.linalg.norm(influence,axis=1)*np.sqrt(G/(G-1)*(n-1)/(n-k-J))
    rows=[]
    for t in targets:
        j=names.index(t)
        c=float(b[j]); sd=float(se[j])
        row=[label,t,n,events,G,J,c,sd,float(2*ndtr(-abs(c/sd))),c-1.96*sd,c+1.96*sd,
             float(100*changes[t]/n),iteration+1,float(err),float(ll)]
        print(row,flush=True)
        rows.append(row)
    return rows


def main():
    names,blocks=m4['load']()
    flags=[names.index('Marketing_Airline_Network_'+r['Marketing_Airline_Network'])
           for r in read(m4['ROOT']/'data/carrier_types_2024.csv') if r['LCC']=='1']
    results=[]
    def save(rows):
        results.extend(rows)
        with (out/'logit_route_checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow('spec term flights delayed routes absorbed_groups coefficient cluster_se p_value ci_low ci_high probability_pp iterations max_score loglike'.split())
            w.writerows(results)

    for mixed in (False,True):
        # Exclude constant outcomes within FE groups. For type comparisons
        # require both marketing types to be observed in the same route-month.
        totals=np.zeros(6665);ones=np.zeros(6665)
        if not mixed:
            for X,y,r in blocks:
                totals+=np.bincount(r,minlength=6665)
                ones+=np.bincount(r,y,minlength=6665)
            varying=(ones>0)&(ones<totals)
        reduced=[];offset=0
        for X,y,r in blocks:
            if mixed:
                lcc=np.asarray(X[:,flags].sum(axis=1)).ravel()
                N=np.bincount(r,minlength=6665)
                Y=np.bincount(r,y,minlength=6665)
                L=np.bincount(r,lcc,minlength=6665)
                varying=(L>0)&(L<N)&(Y>0)&(Y<N)
            keep=varying[r]
            q=np.cumsum(varying)[r[keep]]-1+offset
            if mixed:offset+=int(varying.sum())
            reduced.append((keep,q,lcc[keep] if mixed else None))
        assert sum(k.sum() for k,q,l in reduced)==(2684671 if mixed else 6174494)
        targets=['LCC'] if mixed else ['HHILag1','LogMarketFlightsLag1']
        original='lcc' if mixed else 'm4'
        ref={r['term']:float(r['coefficient']) for r in read(out/f'logit_{original}_coefficients.csv')}
        for absorbed in (False,True):
            keys=[t for t in names if t in ref and (not absorbed or
                  t.startswith(('DayOfWeek_','ScheduledHour_')) or
                  (not mixed and (t in targets or t.startswith(('Month_','Marketing_Airline_Network_')))))]
            idx=[names.index(t) for t in keys]
            if mixed:keys.append('LCC')
            spec=[]
            for (X,y,r),(keep,q,l) in zip(blocks,reduced):
                A=X[keep][:,idx]
                if mixed:A=hstack([A,csr_matrix(l[:,None])],format='csr')
                spec.append((A,y[keep],r[keep],q))
            used=sum(np.asarray(X.getnnz(axis=0)).ravel() for X,_,_,_ in spec)>0
            if not used.all():
                keys=[t for t,u in zip(keys,used) if u]
                spec=[(X[:,used],y,r,q) for X,y,r,q in spec]
            init=np.zeros(len(keys)) if absorbed else np.array([ref[t] for t in keys])
            label=('LCC_route_month' if mixed else 'M6_route') if absorbed else original+'_matched'
            save(fit(label,spec,keys,init,targets,absorbed))
            del spec

if __name__=='__main__':
    main()

