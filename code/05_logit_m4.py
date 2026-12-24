"""M4: M3 plus origin, destination and marketing brand indicators.
Run python code/05_logit_m4.py from CourseProject. No November/December data.
"""
import csv
from pathlib import Path
import duckdb
import numpy as np
from scipy.special import expit, ndtr
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/tables'
OUT.mkdir(exist_ok=True, parents=True)
REF = dict(Month='1', DayOfWeek='1', ScheduledHour='6', Origin='ATL',
           Dest='ATL', Marketing_Airline_Network='AA')


def write(name, header, rows):
    with (OUT / ('logit_m4_'+name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def load(extras=None):
    # Encode each category as a column index. Use compact sparse blocks by month.
    names = ['Intercept','Distance_1000mi','LogMarketFlightsLag1','HHILag1']
    blocks = []
    with duckdb.connect(config={'threads':3}) as db:
        db.read_parquet([str(ROOT/f'data/clean/flights_2024_{i:02}.parquet')
                         for i in range(1,11)]).create_view('flights')
        db.execute("""CREATE VIEW f AS SELECT * FROM flights WHERE HasArrival
                      AND ArrDel15 IS NOT NULL AND HHILag1 IS NOT NULL""")
        columns = []
        for col,ref in REF.items():
            code = f'cast({col} as int)' if col in ('Month','DayOfWeek','ScheduledHour') else col
            levels = db.execute(f"""SELECT {code} level_id, count(*), sum(ArrDel15)
                               FROM f GROUP BY 1 ORDER BY 1""").fetchall()
            assert all(v is not None and 0 < y < n for v,n,y in levels)
            offset = len(names)
            names.extend(f'{col}_{v}' for v,n,y in levels if str(v)!=ref)
            # Mark references with -1 so they contribute zero.
            cases = [f"WHEN '{v}' THEN {names.index(f'{col}_{v}')}"
                     for v,n,y in levels if str(v)!=ref]
            columns.append(f"CASE {code} {' '.join(cases)} ELSE -1 END AS c{offset}")
        db.execute("""CREATE TEMP TABLE routes AS SELECT OriginAirportID,DestAirportID,
                   (row_number() over(order by OriginAirportID,DestAirportID)-1)::INT AS route
                   FROM (SELECT DISTINCT OriginAirportID,DestAirportID FROM f)""")
        extra_sql = ", Delay60 AS severe, NumAirlinesLag1 AS carriers" if extras is not None else ""
        for m in range(1,11):
            a = db.execute(f"""SELECT ArrDel15 AS y, route, Distance/1000 AS miles,
                   ln(MarketFlightsLag1) AS size, HHILag1 AS hhi, {','.join(columns)}{extra_sql}
                   FROM f JOIN routes USING(OriginAirportID,DestAirportID) WHERE Month={m}""").fetchnumpy()
            if extras is not None:
                extras.append((a.pop('severe'), a.pop('carriers')))
            n = len(a['y'])
            idx = np.empty((n,10),dtype=np.int32)
            idx[:,:4] = np.arange(4)
            idx[:,4:] = np.column_stack(list(a.values())[5:])
            val = np.ones((n,10))
            val[:,1:4] = np.column_stack([a['miles'],a['size'],a['hhi']])
            val[idx<0] = 0
            idx[idx<0] = 0
            x = csr_matrix((val.ravel(),idx.ravel(),np.arange(0,10*n+1,10,dtype=np.int32)),
                           shape=(n,len(names)))
            x.eliminate_zeros()
            blocks.append((x,a['y'],a['route']))
    assert sum(len(y) for _,y,_ in blocks)==6174948
    assert sum(y.sum() for _,y,_ in blocks)==1306255
    return names, blocks


def fit(blocks, hhi=True, start=None):
    # Ordinary maximum likelihood. Freeze absent levels (e.g. future months) at zero.
    k = blocks[0][0].shape[1]
    b = np.zeros(k)
    b[0] = -1.3
    if start is not None:
        b[:] = start
    if not hhi:
        b[3] = 0
    for step in range(20):
        info = np.zeros((k,k))
        score = np.zeros(k)
        for X,y,r in blocks:
            p = expit(X @ b)
            score += X.T @ (y-p)
            wx = X.multiply((p*(1-p))[:,None]).tocsr()
            info += (X.T @ wx).toarray()
        active = np.diag(info)>0
        active[3] = hhi
        error = np.max(abs(score[active]))
        if error < 1e-5:
            return b, info, active, step+1, error
        b[active] += np.linalg.solve(info[np.ix_(active,active)],score[active])
    raise RuntimeError('No convergence')


def main_fit(names,blocks):
    b,info,active,steps,error = fit(blocks)
    assert active.all()
    np.linalg.cholesky(info)
    n = sum(len(y) for X,y,r in blocks)
    g = 1+int(max(r.max() for X,y,r in blocks))
    k = len(b)
    scores = np.zeros((g,k))
    ll = p5 = p6 = 0.
    for X,y,r in blocks:
        z = X @ b
        ll += (y*z-np.logaddexp(0,z)).sum()
        groups = csr_matrix((y-expit(z),(r,np.arange(len(y)))),shape=(g,len(y)))
        scores += (groups @ X).toarray()
        base = z-b[3]*X[:,3].toarray().ravel()
        p5 += expit(base+.5*b[3]).sum()
        p6 += expit(base+.6*b[3]).sum()
    influence = np.linalg.solve(info,scores.T)
    se = np.sqrt((influence**2).sum(axis=1)*g/(g-1)*(n-1)/(n-k))
    rows = [[t,c,s,2*ndtr(-abs(c/s)),c-1.96*s,c+1.96*s] for t,c,s in zip(names,b,se)]
    write('coefficients','term coefficient route_cluster_se p_value ci95_low ci95_high',rows)
    stats = [n,g,k,ll,2*k-2*ll,p5/n,p6/n,100*(p6-p5)/n,steps,error]
    write('fit','flights routes parameters log_likelihood AIC p05 p06 hhi_05_to_06_pp iterations max_abs_score',[stats])
    print(rows[:4],stats,flush=True)



def validate(names,blocks):
    results = []
    for end in range(5,10):
        train = blocks[:end]
        X,y,_ = blocks[end]
        counts = sum(np.asarray(x.sum(axis=0)).ravel() for x,_,_ in train)
        n = sum(len(v) for _,v,_ in train)
        unseen = [i for i,t in enumerate(names) if t.startswith(('Origin_','Dest_')) and counts[i]==0]
        new_airports = int(np.count_nonzero(X[:,unseen].getnnz(axis=1))) if unseen else 0
        row = [end+1,len(y),new_airports]
        initial = None
        for hhi in (False,True):
            b,_,active,_,_ = fit(train,hhi,start=initial)
            initial = b.copy()
            # As in M2/M3, use training frequency weighted mean logit effects
            # for any unseen month or airport. Reference levels contribute zero.
            for col in REF:
                ids = np.array([i for i,t in enumerate(names) if t.startswith(col+'_')])
                b[ids[~active[ids]]] = b[ids] @ counts[ids] / n
            z = X @ b
            pos = y.sum()
            auc = (rankdata(z)[y==1].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos))
            row.extend([auc,np.mean(np.logaddexp(0,z)-y*z)])
        row.extend([row[5]-row[3],row[6]-row[4]])
        print(list(map(float,row)),flush=True)
        results.append(row)
    write('validation','month flights new_airport_flights auc_no_hhi loss_no_hhi auc_m4 loss_m4 delta_auc delta_loss',results)


if __name__=='__main__':
    names,blocks = load()
    print('Loaded',len(names),'terms',flush=True)
    main_fit(names,blocks)
    validate(names,blocks)
