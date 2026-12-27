"""Post-hoc November and December comparisons. No refitting on test labels."""
import runpy,sys
from pathlib import Path
from ml_common import *
from scipy.special import expit
from sklearn.metrics import roc_auc_score,log_loss
from scipy.sparse import csr_matrix,hstack
import csv
out=Path('output/reduced_checks')
db=duckdb.connect(config={'threads':1,'memory_limit':'320MB'})
q=db.execute
q("create view f as from '../tmp/recheck/m*.parquet' where mo<=10")
features=['miles','sq','ot','dtf','cc','sz','route_rate','hhi']
def encode(x):
    for c in CATS[3:]:
        x[c]=x[c].map({s:int.from_bytes(s.encode('ascii'),'big') for s in x[c].unique()})
    return x
def sample_train():
    ind=np.random.RandomState(42).choice(6174948,120000,replace=False)
    parts=[];n=0
    for m in range(1,11):
        p=f"data/clean/flights_2024_{m:02}.parquet"
        n1=q(f"select count(*) from '{p}' where HasArrival and ArrDel15 is not null and HHILag1 is not null").fetchall()[0][0]
        j=np.flatnonzero((ind>=n)&(ind<n+n1))
        ids=pd.DataFrame({'pos':ind[j]-n,'seq':j})
        db.register('ids',ids)
        x=q(f"""with orig as (select FlightDate dt,Origin o,Dest d,CRSDepTime::int dep,
            Marketing_Airline_Network c,Flight_Number_Marketing_Airline flight,
            row_number() over(order by file_row_number)-1 pos
            from read_parquet('{p}',file_row_number=true)
            where HasArrival and ArrDel15 is not null and HHILag1 is not null)
            select seq,mo,dow,hr,o as orig,d as dest,c as brand,miles,miles*miles sq,ot,dtf,cc,sz,route_rate,hhi,y
            from ids join orig using(pos) join '../tmp/recheck/m{m}.parquet' using(dt,o,d,dep,c,flight)""").df()
        assert len(x)==len(j) and x.seq.is_unique,(m,len(x),len(j))
        parts.append(x);n+=n1
    return encode(pd.concat(parts).sort_values('seq').reset_index(drop=True))
def matrix(x):
    return hstack([enc.transform(x[CATS]),csr_matrix(x[features].to_numpy(np.float32))],format='csr')
def trees():
    global enc
    sample=sample_train()
    enc=OneHotEncoder(handle_unknown='ignore',dtype=np.float32).fit(sample[CATS])
    X=matrix(sample)
    clf=runpy.run_path('code/19_tree_cv.py')['classifier']
    models={}
    for key,v in [('rf',20),('gbdt',125)]:
        for tag,stop in [('noHHI',-1),('with',None)]:
            models[key+'_'+tag]=(clf(key,v,42).fit(X[:,:stop],sample.y),stop)
            print('fit',key,tag,flush=True)
    return models
def metrics(y,p):
    return roc_auc_score(y,p),log_loss(y,p),np.mean(p)
do_tree='trees' in sys.argv
models=trees() if do_tree else {}
rates={}
for col,ref in zip(['mo','dow','hr','o','d','c'],['1','1','6','ATL','ATL','AA']):
    rates[col]=(ref,dict(q(f"select {col}::varchar,count(*)/6174948.0 from f group by 1").fetchall()))
def logit(x,b):
    z=np.full(len(x),b['Intercept'])
    for term,col,scale in zip(['Distance1000','DistanceSq','LogOriginTraffic','LogDestTraffic','CarrierRate','LogMarketSize','RouteRate','HHI'],features,[1,1,1,1,10,1,10,10]):
        z+=x[col].to_numpy()*scale*b.get(term,0)
    for col,c in zip(rates,CATS):
        ref,freq=rates[col]
        vals={v:b.get(col+'_'+v,0.) for v in freq}
        z+=x[c].astype(str).map(vals).fillna(sum(freq[v]*vals[v] for v in vals)).to_numpy()
    return expit(z)
params={}
if not do_tree:
    for row in csv.DictReader(open('output/logit_reduced/coefficients.csv',encoding='utf-8-sig')):
        params.setdefault(row['model'],{})[row['term']]=float(row['beta'])
    params['M4_noHHI']={r['term']:float(r['beta']) for r in csv.DictReader(open(out/'noHHI.csv',encoding='utf-8-sig'))}
tag='trees' if do_tree else 'logit'
rows=[]
for m in (11,12):
    parts=[]
    q(f"""select dt,dep,flight,mo,dow,hr,o as orig,d as dest,c as brand,miles,miles*miles sq,ot,dtf,cc,sz,route_rate,hhi,y
          from '../tmp/recheck/m{m}.parquet' order by dt,dep,orig,dest,brand,flight,y""")
    while len(x:=db.fetch_df_chunk(32)):
        res=x[['dt','dep','flight','orig','dest','brand','y']].copy()
        for name,b in params.items():res[name]=logit(x,b)
        if models:
            V=matrix(encode(x))
            for name,(mdl,stop) in models.items():res[name]=mdl.predict_proba(V[:,:stop])[:,1]
        parts.append(res)
    result=pd.concat(parts,ignore_index=True)
    assert (len(result),result.y.sum())==[(609306,89028),(622775,131563)][m-11]
    for name in list(params)+list(models):
        rows.append([name,m,len(result),result.y.mean(),*metrics(result.y,result[name])])
        print(rows[-1],flush=True)
    q("copy result to ? (format parquet,compression zstd)",[str(out/f'{tag}_{m}.parquet')])
    del result,parts
df=pd.DataFrame(rows,columns='model month n actual auc logloss predicted'.split())
df.to_csv(out/f'{tag}_test.csv',index=False)
df.groupby('model')[['auc','logloss']].mean().to_csv(out/f'{tag}_mean.csv')
