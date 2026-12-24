"""Supplement: replace M4 brand effects with a single LCC indicator."""
import csv
import runpy
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, ndtr

m4 = runpy.run_path(str(Path(__file__).with_name('05_logit_m4.py')))
OUT = m4['OUT']


def main():
    names, blocks = m4['load']()
    prefix = 'Marketing_Airline_Network_'
    with (m4['ROOT']/'data/carrier_types_2024.csv').open(encoding='utf-8-sig') as f:
        codes = {row['Marketing_Airline_Network']:int(row['LCC']) for row in csv.DictReader(f)}
    assert codes[m4['REF']['Marketing_Airline_Network']] == 0
    low = [names.index(prefix+c) for c,v in codes.items() if v]
    keep = [j for j,name in enumerate(names) if not name.startswith(prefix)]
    names = [names[j] for j in keep]+['LCC']
    for i,(X,y,r) in enumerate(blocks):
        flag = np.asarray(X[:,low].sum(axis=1))
        blocks[i] = hstack([X[:,keep],csr_matrix(flag)],format='csr'),y,r

    b,info,active,steps,error = m4['fit'](blocks)
    assert active.all()
    np.linalg.cholesky(info)
    n = sum(len(y) for _,y,_ in blocks)
    g = 1+int(max(r.max() for _,_,r in blocks))
    k = len(b)
    scores = np.zeros((g,k))
    summary = np.zeros((2,3))
    gradient = np.zeros((2,k))
    observed = np.zeros((2,2))
    for X,y,r in blocks:
        z = X @ b
        groups = csr_matrix((y-expit(z),(r,np.arange(len(y)))),shape=(g,len(y)))
        scores += (groups @ X).toarray()
        f = X[:,-1].toarray().ravel()
        for t in (0,1):
            observed[t] += [(f==t).sum(), y[f==t].sum()]
        # Same pooled flights under either type, also report common route-month support.
        both = np.isin(r,np.intersect1d(r[f==0],r[f==1]))
        p0 = expit(z-f*b[-1])
        p1 = expit(z+(1-f)*b[-1])
        for i,mask in enumerate((np.ones(len(y),bool),both)):
            summary[i] += [mask.sum(),p0[mask].sum(),p1[mask].sum()]
            w0,w1 = mask*p0*(1-p0), mask*p1*(1-p1)
            grad = X.T @ (w1-w0)
            grad[-1] = w1.sum()
            gradient[i] += grad
    assert list(observed[:,0])==[4326768,1848180]
    influence = np.linalg.solve(info,scores.T)
    influence *= np.sqrt(g/(g-1)*(n-1)/(n-k))
    se = np.linalg.norm(influence,axis=1)
    with (OUT/'logit_lcc_coefficients.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w = csv.writer(out)
        w.writerow('term coefficient route_cluster_se p_value ci95_low ci95_high'.split())
        w.writerows(zip(names,b,se,2*ndtr(-abs(b/se)),b-1.96*se,b+1.96*se))
    with (OUT/'logit_lcc_gap.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w = csv.writer(out)
        w.writerow('sample flights network_rate lcc_rate difference_pp se_pp ci95_low_pp ci95_high_pp'.split())
        raw = observed[:,1]/observed[:,0]
        w.writerow(['observed',n,*raw,100*(raw[1]-raw[0]),'','',''])
        for i,label in enumerate(('standardized_all','standardized_shared_route_months')):
            num,a,c = summary[i]
            diff = 100*(c-a)/num
            sd = 100*np.linalg.norm(gradient[i] @ influence)/num
            w.writerow([label,int(num),a/num,c/num,diff,sd,diff-1.96*sd,diff+1.96*sd])
    print(n,g,k,steps,error,np.exp(b[-1]))


if __name__=='__main__':
    main()
