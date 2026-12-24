"""Frozen Jan-Oct fits. Evaluate Nov and Dec separately, never update from test labels."""
import runpy
import numpy as np
import pandas as pd
import duckdb
from scipy.special import expit
from ml_common import ROOT, OUT, load, design, evaluate, CATS
tree=runpy.run_path(str(ROOT/'code/19_tree_cv.py'))
dest=ROOT/'output/final_test'
w=pd.read_csv(dest/'weights.csv',index_col='term')
train=load()
assert len(train)==6174948
dev=pd.read_csv(OUT/'summary.csv')
for label,key in zip(dev.model,['m4q','rf','gbdt']):
    a=pd.read_csv(OUT/f'{key}.csv')
    assert list(a.month)==list(range(6,11))
    for r in a.itertuples():
        assert r.train_n==(train.mo<r.month).sum()
        v=train.y[train.mo==r.month]
        assert len(v)==r.flights and v.sum()==r.events
    for metric in ['auc','loss']:
        np.testing.assert_allclose(a['delta_'+metric],a[metric+'_with_hhi']-a[metric+'_no_hhi'],atol=1e-12)
        for col in [metric+'_with_hhi',metric+'_no_hhi','delta_'+metric]:
            assert abs(a[col].mean()-dev.loc[dev.model==label,col].iloc[0])<1e-12
sample=train.sample(n=120000,random_state=42)
X,_,enc=design(sample,sample.iloc[:1])
models={}
for method,value in [('rf',20),('gbdt',125)]:
    tune=pd.read_csv(OUT/f'{method}_tuning.csv')
    assert set(tune.month)=={4,5} and tune.groupby('value').auc.mean().idxmax()==value
    for k,end in [('no_hhi',-1),('with_hhi',None)]:
        models[method,k]=tree['classifier'](method,value,42).fit(X[:,:end],sample.y)
        print('trained',method,k,flush=True)
from scipy.sparse import hstack,csr_matrix
cols=['Month','DayOfWeek','ScheduledHour','Origin','Dest','Marketing_Airline_Network']
refs=['1','1','6','ATL','ATL','AA']
rows=[]
db=duckdb.connect(config={'threads':3})
for month in (11,12):
    path=str(ROOT/f'data/clean/flights_2024_{month}.parquet')
    df=db.execute("""select FlightDate,Flight_Number_Marketing_Airline as flight,CRSDepTime,
        Month::int mo, DayOfWeek::int dow,ScheduledHour::int hr,Origin orig,Dest dest,
        Marketing_Airline_Network brand,Distance/1000 miles,(Distance/1000)^2 sq,
        ln(MarketFlightsLag1) size_log, HHILag1 hhi,ArrDel15::tinyint y
        from read_parquet(?) where HasArrival and ArrDel15 is not null and HHILag1 is not null""",[path]).df()
    assert df.mo.eq(month).all() and not df.isna().any().any()
    result=df[['FlightDate','flight','CRSDepTime','orig','dest','brand','y']].copy()
    for key in ['no_hhi','with_hhi']:
        b=w[key]
        z=b.Intercept+df.miles*b.Distance_1000mi+df.sq*b.Distance_sq+df.size_log*b.LogMarketFlightsLag1+df.hhi*b.HHILag1
        for c,name,ref in zip(CATS,cols,refs):
            vals=b[b.index.str.startswith(name+'_')]
            avg=vals@w.loc[vals.index,'train_mean']
            lookup={t[len(name)+1:]:v for t,v in vals.items()}
            lookup[ref]=0.
            z+=df[c].astype(str).map(lookup).fillna(avg)
        result['m4q_'+key]=expit(z)
    for c in CATS[3:]:
        df[c]=df[c].map({s:int.from_bytes(s.encode('ascii'),'big') for s in df[c].unique()}).astype('int32')
    V=hstack([enc.transform(df[CATS]),csr_matrix(df[['miles','sq','size_log','hhi']].to_numpy(np.float32))],format='csr')
    for (method,key),model in models.items():
        result[method+'_'+key]=model.predict_proba(V[:,:-1] if key=='no_hhi' else V)[:,1]
    for method in ['m4q','rf','gbdt']:
        p={k:result[method+'_'+k].to_numpy() for k in ['no_hhi','with_hhi']}
        row=evaluate(month,len(train),df,p)
        row.update(model=method,fit_n=len(train) if method=='m4q' else len(sample),actual=df.y.mean(),predicted=p['with_hhi'].mean())
        rows.append(row)
    result.head(100).to_csv(dest/f'preview_{month}.csv',index=False)
    db.execute("copy result to ? (format parquet,compression zstd)",[str(dest/f'predictions_{month}.parquet')])
a=pd.DataFrame(rows)
a.to_csv(dest/'monthly.csv',index=False)
a.groupby('model')[['auc_no_hhi','auc_with_hhi','delta_auc','loss_no_hhi','loss_with_hhi','delta_loss']].mean().to_csv(dest/'summary.csv')

