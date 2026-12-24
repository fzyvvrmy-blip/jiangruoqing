"""Unpenalized flight Logits. Run from project root: python code/04_logit_m23.py"""
import csv
from pathlib import Path

import duckdb
import numpy as np
from scipy.special import expit, ndtr
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/tables'
OUT.mkdir(parents=True, exist_ok=True)


def load():
    paths = [str(ROOT / f'data/clean/flights_2024_{m:02}.parquet') for m in range(1, 11)]
    with duckdb.connect(config={'threads': 3}) as db:
        db.read_parquet(paths).create_view('flights')
        d = db.execute("""
            SELECT ArrDel15 AS y, Distance/1000 AS miles, ln(MarketFlightsLag1) AS size,
                   HHILag1 AS hhi, Month::INT AS m, DayOfWeek::INT AS dow, ScheduledHour AS hr,
                   dense_rank() OVER (ORDER BY OriginAirportID,DestAirportID)-1 AS route
            FROM flights WHERE HasArrival AND ArrDel15 IS NOT NULL AND HHILag1 IS NOT NULL
            ORDER BY m
        """).fetchnumpy()
    assert all(not np.ma.is_masked(x) and np.isfinite(x).all() for x in d.values())
    assert len(d['y']) == 6174948 and d['y'].sum() == 1306255
    return d


def terms(end, hhi):
    return (['Intercept', 'Distance_1000mi', 'LogMarketFlightsLag1']
            + [f'Month_{m}' for m in range(2, end+1)]
            + [f'DayOfWeek_{j}' for j in range(2, 8)]
            + [f'Hour_{h}' for h in range(24) if h != 6]
            + (['HHILag1'] if hhi else []))


def batches(d, end, hhi, future=False):
    # Reference levels: January, Monday, 06:00. Only materialize 50k rows at a time.
    n = np.searchsorted(d['m'], end, side='right')
    start, stop = (n, np.searchsorted(d['m'], end+1, side='right')) if future else (0,n)
    if future:
        # An unseen month gets the training flight-weighted mean month effect on log odds.
        weights = np.bincount(d['m'][:n])[2:] / n
    for i in range(start, stop, 50000):
        s = slice(i, min(i+50000, stop))
        y = d['y'][s]
        X = np.column_stack([np.ones(len(y)), d['miles'][s], d['size'][s]]
            + [d['m'][s] == m for m in range(2,end+1)]
            + [d['dow'][s] == j for j in range(2,8)]
            + [d['hr'][s] == h for h in range(24) if h != 6]
            + ([d['hhi'][s]] if hhi else []))
        if future:
            X[:,3:end+2] = weights
        yield X, y, d['route'][s]


def fit(d, end, hhi, full=True):
    # Newton iterations on the ordinary Bernoulli log likelihood.
    names = terms(end,hhi)
    k = len(names)
    b = np.zeros(k)
    b[0] = -1.3
    for iteration in range(20):
        score, info = np.zeros(k), np.zeros((k,k))
        for X,y,_ in batches(d,end,hhi):
            p = expit(X @ b)
            score += X.T @ (y-p)
            weighted = X * np.sqrt(p*(1-p))[:,None]
            info += weighted.T @ weighted
        if np.max(abs(score)) < 1e-5:
            break
        b += np.linalg.solve(info, score)
    else:
        raise RuntimeError('Logit failed to converge')
    if not full:
        return b

    # Cluster sandwich covariance, CR1 correction, same directed routes as Model 1.
    n = len(d['y'])
    g = int(d['route'].max())+1
    scores = np.zeros((g,k))
    ll = change = 0.
    for X,y,r in batches(d,end,hhi):
        z = X @ b
        ll += (y*z-np.logaddexp(0,z)).sum()
        groups = csr_matrix((y-expit(z), (r,np.arange(len(y)))), shape=(g,len(y)))
        scores += groups @ X
        if hhi:
            base = z-b[-1]*X[:,-1]
            change += (expit(base+.6*b[-1])-expit(base+.5*b[-1])).sum()
    influence = scores @ np.linalg.inv(info)
    se = np.sqrt((influence**2).sum(axis=0)*g/(g-1)*(n-1)/(n-k))
    model = 'M3' if hhi else 'M2'
    rows = [[model,t,c,s,2*ndtr(-abs(c/s)),c-1.96*s,c+1.96*s] for t,c,s in zip(names,b,se)]
    summary = [model,n,g,k,ll,2*k-2*ll,100*change/n if hhi else '',iteration+1,max(abs(score))]
    print(summary,rows[1:3],rows[-1],flush=True)
    return rows,summary


def write(name,header,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)



def validate(d):
    # Train on Jan through end, evaluate on the next month only.
    results = []
    for end in range(5,10):
        row = [end+1]
        for hhi in (False,True):
            b = fit(d,end,hhi,full=False)
            parts = [(X@b,y) for X,y,_ in batches(d,end,hhi,future=True)]
            z,y = [np.concatenate(v) for v in zip(*parts)]
            pos = y.sum()
            auc = (rankdata(z)[y==1].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos))
            loss = np.mean(np.logaddexp(0,z)-y*z)
            if not hhi:
                row.append(len(y))
            row.extend([auc,loss])
        row.extend([row[4]-row[2],row[5]-row[3]])
        print('validation',list(map(float,row)),flush=True)
        results.append(row)
    write('logit_m23_validation.csv','month flights auc_m2 logloss_m2 auc_m3 logloss_m3 delta_auc delta_logloss',results)


if __name__ == '__main__':
    data = load()
    coefs, summaries = [], []
    for add_hhi in (False,True):
        rows,summary = fit(data,10,add_hhi)
        coefs.extend(rows)
        summaries.append(summary)
        write('logit_m23.csv','model term coefficient route_cluster_se p_value ci95_low ci95_high',coefs)
        write('logit_m23_fit.csv','model flights routes parameters log_likelihood AIC hhi_05_to_06_pp iterations max_abs_score',summaries)
    validate(data)
