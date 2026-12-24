"""M5 adds one HHI x LCC interaction to M4. Run from the project root."""
import csv
import runpy
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr
from scipy.sparse import hstack, csr_matrix

m4 = runpy.run_path(str(Path(__file__).with_name('05_logit_m4.py')))
OUT = m4['OUT']


def write(name, header, rows):
    with (OUT / f'logit_m5_{name}.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def main():
    names, blocks = m4['load']()
    with (m4['ROOT']/'data/carrier_types_2024.csv').open(encoding='utf-8-sig') as f:
        low = [names.index('Marketing_Airline_Network_'+r['Marketing_Airline_Network'])
               for r in csv.DictReader(f) if r['LCC']=='1']
    # Brand indicators already absorb LCC itself. AA (reference) is Network.
    flags = []
    j = names.index('HHILag1')
    for i,(X,y,r) in enumerate(blocks):
        flag = np.asarray(X[:,low].sum(axis=1)).ravel()
        flags.append(flag.astype(bool))
        interaction = X[:,j].multiply(flag[:,None])
        blocks[i] = hstack([X,interaction],format='csr'),y,r
    names.append('HHILag1_x_LCC')
    b, info, active, steps, error = m4['fit'](blocks)
    assert active.all()
    np.linalg.cholesky(info)
    n = sum(len(y) for X,y,r in blocks)
    g = 1+int(max(r.max() for X,y,r in blocks))
    k = len(b)
    scores = np.zeros((g,k))
    counts = np.zeros((2,5),dtype=int)
    pred = np.zeros((2,2))
    grad = np.zeros((2,k))
    ll = 0.
    # Network slope = beta; broad LCC slope = beta + interaction.
    contrast = np.zeros((2,k))
    contrast[:,j] = 1
    contrast[1,-1] = 1
    for (X,y,r),flag in zip(blocks,flags):
        z = X @ b
        ll += (y*z-np.logaddexp(0,z)).sum()
        grouped = csr_matrix((y-expit(z),(r,np.arange(len(y)))),shape=(g,len(y)))
        scores += (grouped @ X).toarray()
        h = X[:,j].toarray().ravel()
        for t in (0,1):
            keep = flag==t
            counts[t] += [keep.sum(),int(y[keep].sum()),(keep & (abs(h-.5)<.025)).sum(),
                          (keep & (abs(h-.6)<.025)).sum(),int((keep & (h==1)).sum())]
            # Within each group keep all flight characteristics except HHI unchanged.
            for a,target in enumerate((.5,.6)):
                p = expit(z+(target-h)*(contrast[t] @ b))
                pred[t,a] += p[keep].sum()
                w = keep*p*(1-p)
                grad[t] += (2*a-1)*(X.T @ w + (w @ (target-h))*contrast[t])
    assert list(counts[:,0])==[4326768,1848180]
    pred /= counts[:,0,None]
    grad *= 100/counts[:,0,None]
    influence = np.linalg.solve(info,scores.T)
    correction = g/(g-1)*(n-1)/(n-k)

    def test(value,gradient):
        se = np.linalg.norm(gradient @ influence)*np.sqrt(correction)
        return [value,se,2*ndtr(-abs(value/se)),value-1.96*se,value+1.96*se]

    rows = []
    for label,D in [('logit_slope',contrast),('change_pp',grad)]:
        v = contrast @ b if label=='logit_slope' else 100*(pred[:,1]-pred[:,0])
        for t,group in enumerate(('Network','LCC')):
            rows.append([label,group,*test(v[t],D[t])])
        rows.append([label,'LCC_minus_Network',*test(v[1]-v[0],D[1]-D[0])])
    write('effects','metric group estimate route_cluster_se p_value ci95_low ci95_high',rows)
    write('groups','group flights delayed near_05 near_06 monopoly raw_rate p05 p06',
          [[group,*counts[t],counts[t,1]/counts[t,0],*pred[t]] for t,group in enumerate(('Network','LCC'))])
    write('coefficients','term coefficient route_cluster_se',
          zip(names,b,np.linalg.norm(influence,axis=1)*np.sqrt(correction)))
    print(n,g,k,steps,error,ll)


if __name__=='__main__':
    main()
