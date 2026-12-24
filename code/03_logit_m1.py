"""Model 1: flight-level binary Logit, clustered by directed airport pair."""
import csv
import math
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'tables'
OUT.mkdir(parents=True, exist_ok=True)


def sample():
    # Identical predictors within a route-month allow exact binomial aggregation.
    paths = [str(ROOT / 'data/clean' / f'flights_2024_{i:02}.parquet') for i in range(1, 11)]
    with duckdb.connect() as db:
        db.read_parquet(paths).create_view('flights')
        return db.execute("""
            SELECT OriginAirportID, DestAirportID, HHILag1,
                   count(*) AS n, sum(ArrDel15)::BIGINT AS y
            FROM flights
            WHERE HasArrival AND ArrDel15 IS NOT NULL AND HHILag1 IS NOT NULL
            GROUP BY OriginAirportID, DestAirportID, Month, HHILag1
            ORDER BY OriginAirportID, DestAirportID, Month
        """).fetchall()


def prob(z):
    return 1 / (1 + math.exp(-z))


def fit(rows):
    a = b = 0.
    for _ in range(30):
        u = v = w = wx = wxx = 0.
        for _, _, x, n, y in rows:
            p = prob(a + b*x)
            e, h = y - n*p, n*p*(1-p)
            u += e
            v += e*x
            w += h
            wx += h*x
            wxx += h*x*x
        det = w*wxx - wx*wx
        # Inverse observed information for intercept and slope.
        aa, ab, bb = wxx/det, -wx/det, w/det
        if max(abs(u), abs(v)) < 1e-6:
            break
        a += aa*u + ab*v
        b += ab*u + bb*v
    else:
        raise RuntimeError('Logit did not converge')

    scores = {}
    for o, d, x, n, y in rows:
        e = y - n*prob(a+b*x)
        s, t = scores.get((o,d), (0.,0.))
        scores[o,d] = (s+e, t+e*x)
    g = len(scores)
    N = sum(r[3] for r in rows)
    correction = g/(g-1) * (N-1)/(N-2)

    def se(i,j):
        return math.sqrt(correction * sum((i*s+j*t)**2 for s,t in scores.values()))

    return a, b, se(aa,ab), se(ab,bb), g


def write(name, header, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == '__main__':
    rows = sample()
    a, b, sa, sb, groups = fit(rows)
    N = sum(r[3] for r in rows)
    delays = sum(r[4] for r in rows)
    results = []
    for label, beta, se in [('Intercept', a, sa), ('HHILag1', b, sb)]:
        z = beta/se
        results.append([label,beta,se,z,math.erfc(abs(z)/math.sqrt(2)),beta-1.96*se,beta+1.96*se])
    write('logit_m1.csv', ['term','coefficient','route_cluster_se','z','p_two_sided','ci95_low','ci95_high'], results)
    p5, p6 = prob(a+.5*b), prob(a+.6*b)
    summary = dict(flights=N, delayed=delays, delay_rate=delays/N, directed_routes=groups,
                   odds_ratio_per_01=math.exp(.1*b), p_hhi_050=p5, p_hhi_060=p6,
                   change_percentage_points=100*(p6-p5))
    write('logit_m1_summary.csv', summary.keys(), [summary.values()])
    print(results, summary, sep='\n')
