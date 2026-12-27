"""Aggregate impurity decreases of frozen with-HHI models. Stream months to limit RAM."""
import runpy
import numpy as np
import pandas as pd
import duckdb
from ml_common import ROOT, CATS, design
from scipy.sparse import hstack,csr_matrix
clf=runpy.run_path(str(ROOT/'code/19_tree_cv.py'))['classifier']
out=ROOT/'output/importance'
out.mkdir(exist_ok=True)
db=duckdb.connect(config={'threads':1})
def batches(m):
    db.execute("""select Month mo,DayOfWeek dow,ScheduledHour hr,Origin orig,Dest dest,
      Marketing_Airline_Network brand,Distance/1000 miles,(Distance/1000)^2 sq,
      ln(MarketFlightsLag1) size_log,HHILag1 hhi, ArrDel15 y
      from read_parquet(?) where HasArrival and ArrDel15 is not null and HHILag1 is not null""",
      [str(ROOT/f'data/clean/flights_2024_{m:02}.parquet')])
    while len(x:=db.fetch_df_chunk(32)):
        yield x
def encode(x):
    for c in CATS[3:]:
        x[c]=x[c].map({s:int.from_bytes(s.encode('ascii'),'big') for s in x[c].unique()})
    return x
ids=np.random.RandomState(42).choice(6174948,120000,replace=False)
parts=[]
n=0
for m in range(1,11):
    for chunk in batches(m):
        pos=np.flatnonzero((ids>=n)&(ids<n+len(chunk)))
        parts.append(chunk.iloc[ids[pos]-n].copy().set_axis(pos))
        n+=len(chunk)
assert n==6174948
sample=encode(pd.concat(parts).sort_index())
X,_,enc=design(sample,sample.iloc[:1])
groups=np.repeat(['Month','DayOfWeek','ScheduledHour','Origin','Dest','Marketing_Airline_Network',
                  'Distance','MarketFlightsLag1','HHILag1'],[len(c) for c in enc.categories_]+[2,1,1])
table=pd.DataFrame({'feature':groups})
models={}
for name,param in [('rf',20),('gbdt',125)]:
    model=clf(name,param,42).fit(X,sample.y)
    models[name]=model
    table[name+'_pct']=100*model.feature_importances_
    features=np.concatenate([t.tree_.feature for t in np.ravel(model.estimators_)])
    table[name+'_splits']=np.bincount(features[features>=0],minlength=len(groups))
a=table.groupby('feature').sum()
assert np.allclose(a[['rf_pct','gbdt_pct']].sum(),100)
a=a.loc[a[['rf_pct','gbdt_pct']].mean(axis=1).sort_values(ascending=False).index]
print(a,flush=True)
a.to_csv(out/'importance.csv')
for m in [11,12]:
    pred=db.execute("select rf_with_hhi,gbdt_with_hhi from read_parquet(?)",
        [str(ROOT/f'output/final_test/predictions_{m}.parquet')]).fetchnumpy()
    i=0
    for chunk in batches(m):
        d=encode(chunk)
        v=hstack([enc.transform(d[CATS]),csr_matrix(d[['miles','sq','size_log','hhi']].to_numpy(np.float32))],format='csr')
        for name,model in models.items():
            np.testing.assert_allclose(model.predict_proba(v)[:,1],pred[name+'_with_hhi'][i:i+len(d)],atol=1e-12,rtol=0)
        i+=len(d)
    assert i==len(pred['rf_with_hhi'])
    print('Matched',m,i,flush=True)
