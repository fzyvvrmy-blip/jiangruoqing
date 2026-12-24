"""Sensitivity checks on M4, M5 and LCC. Run after 05_logit_m4.py."""
import csv
import runpy
from pathlib import Path
import duckdb
import numpy as np
from scipy.special import expit, ndtr
from scipy.sparse import csr_matrix, hstack

HERE = Path(__file__).resolve().parent
m4 = runpy.run_path(str(HERE/'05_logit_m4.py'))
OUT, ROOT = m4['OUT'], m4['ROOT']


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pooled_hhi():
    # Rebuild from all scheduled flights including cancellations. December supplies January.
    data = ROOT/'data'
    dec = data/'bts_2023_12_brand_counts.csv'
    if not dec.exists():
        cleaner = runpy.run_path(str(HERE/'01_clean_flights.py'))
        with duckdb.connect() as db:
            cleaner['load_month'](db,'2023_12',[r['field'] for r in read(data/'bts_fields.csv')])
            db.execute("""COPY (SELECT OriginAirportID, DestAirportID, Marketing_Airline_Network,
                       count(*) n FROM flights GROUP BY ALL ORDER BY 1,2,3) TO ? (HEADER, FORMAT CSV)""",[str(dec)])
    with duckdb.connect() as db:
        db.read_csv(str(dec),all_varchar=True,header=True).create_view('december')
        assert db.execute('select sum(n::int) from december').fetchall()[0][0]==606218
        db.read_parquet([str(data/f'clean/flights_2024_{m:02}.parquet') for m in range(1,11)]).create_view('f')
        a = db.execute("""
        WITH flights AS (
            SELECT 1 AS m, OriginAirportID o, DestAirportID d, Marketing_Airline_Network brand,
                   n::BIGINT n FROM december
            UNION ALL
            SELECT Month+1, OriginAirportID, DestAirportID, Marketing_Airline_Network, count(*)
            FROM f WHERE Month<=9 GROUP BY ALL
        ), brands AS (
            SELECT m,least(o,d) a,greatest(o,d) b,brand,sum(n) n FROM flights GROUP BY ALL
        ), pooled AS (
            SELECT m,a,b,sum(n*n)/sum(n)^2 AS h FROM brands GROUP BY ALL
        ), markets AS (
            SELECT DISTINCT Month m,OriginAirportID o,DestAirportID d, HHILag1 h0
            FROM f WHERE HasArrival AND ArrDel15 IS NOT NULL AND HHILag1 IS NOT NULL
        )
        SELECT markets.m::INT AS month_no, dense_rank() over(order by o,d)-1 AS route, h0,h
        FROM markets JOIN pooled ON markets.m=pooled.m AND least(o,d)=a AND greatest(o,d)=b
        """).fetchnumpy()
    lookup = np.full((10,6665,2),np.nan)
    lookup[a['month_no']-1,a['route']] = np.column_stack((a['h0'],a['h']))
    print('Markets:',len(a['h']), 'fraction gap <.01:',np.mean(abs(a['h']-a['h0'])<.01),flush=True)
    return lookup


def estimate(label,blocks,j,start=None,change=(.5,.6)):
    b,info,active,steps,error = m4['fit'](blocks,start=start)
    assert active[j] and active.all()
    np.linalg.cholesky(info)
    k,n = len(b),sum(len(y) for X,y,r in blocks)
    g = len(np.unique(np.concatenate([r for X,y,r in blocks])))
    scores = np.zeros((6665,k))
    gap = 0.
    for X,y,r in blocks:
        z = X @ b
        groups = csr_matrix((y-expit(z),(r,np.arange(len(y)))),shape=(6665,len(y)))
        scores += (groups@X).toarray()
        if change:
            base = z-b[j]*X[:,j].toarray().ravel()
            gap += (expit(base+change[1]*b[j])-expit(base+change[0]*b[j])).sum()
    infl = np.linalg.solve(info,scores.T)
    se = np.linalg.norm(infl[j])*np.sqrt(g/(g-1)*(n-1)/(n-k))
    c = b[j]
    row = [label,n,g,c,se,2*ndtr(-abs(c/se)),c-1.96*se,c+1.96*se,
           100*gap/n if change else '',steps,error]
    print(label,list(map(str,row[1:])),flush=True)
    return row


def main():
    lookup = pooled_hhi()
    extra = []
    names,blocks = m4['load'](extra)
    base = read(OUT/'logit_m4_coefficients.csv')
    assert [r['term'] for r in base]==names
    start = np.array([float(r['coefficient']) for r in base])
    assert sum(y.sum() for y,c in extra)==468571
    # HHI has a nonzero entry in every row, in column 3.
    orig = []
    for i,(X,y,r) in enumerate(blocks):
        pos = np.flatnonzero(X.indices==3)
        assert len(pos)==len(y)
        np.testing.assert_allclose(X.data[pos],lookup[i,r,0],atol=1e-12,rtol=0)
        orig.append(X.data[pos].copy())
    results = []
    def save(row):
        results.append(row)
        with (OUT/'logit_robustness.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w = csv.writer(f)
            w.writerow('spec flights routes coefficient se p_value ci95_low ci95_high change_pp iterations max_score'.split())
            w.writerows(results)
    for i,(X,y,r) in enumerate(blocks):
        X.data[np.flatnonzero(X.indices==3)] = lookup[i,r,1]
    save(estimate('M4_pooled_HHI',blocks,3,start))
    for i,(X,y,r) in enumerate(blocks):
        X.data[np.flatnonzero(X.indices==3)] = extra[i][1]
    init = start.copy()
    init[3] = 0
    save(estimate('M4_carrier_count',blocks,3,init,(2,3)))
    for i,(X,y,r) in enumerate(blocks):
        X.data[np.flatnonzero(X.indices==3)] = orig[i]
    severe = [(X,extra[i][0],r) for i,(X,y,r) in enumerate(blocks)]
    init = start.copy()
    init[0] -= 1.2
    save(estimate('M4_delay60',severe,3,init))
    del severe
    check_wn(names,blocks,save, start)


def check_wn(names,blocks,save,start):
    # Leave WN out of the outcomes, but measure the actual market, including WN.
    prefix = 'Marketing_Airline_Network_'
    wn = names.index(prefix+'WN')
    low = [names.index(prefix+r['Marketing_Airline_Network'])
           for r in read(ROOT/'data/carrier_types_2024.csv') if r['LCC']=='1']
    for i,(X,y,r) in enumerate(blocks):
        keep = X[:,wn].toarray().ravel()==0
        blocks[i] = X[keep],y[keep],r[keep]
    assert sum(len(y) for X,y,r in blocks)==5000593
    present = sum(np.asarray(X.sum(axis=0)).ravel() for X,y,r in blocks)>0
    for interaction in (False,True):
        keep = present.copy()
        if not interaction:
            keep &= np.array([not t.startswith(prefix) for t in names])
        spec = []
        for X,y,r in blocks:
            flag = np.asarray(X[:,low].sum(axis=1)).ravel()
            term = X[:,3].multiply(flag[:,None]) if interaction else csr_matrix(flag[:,None])
            spec.append((hstack([X[:,keep],term],format='csr'),y,r))
        if interaction:
            save(estimate('M5_interaction_no_WN',spec,-1,np.r_[start[keep],0],None))
        else:
            save(estimate('LCC_no_WN',spec,-1,np.r_[start[keep],0],(0,1)))
        del spec


if __name__=='__main__':
    main()
