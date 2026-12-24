"""Read-only model audit. Run with project root as working directory."""
import numpy as np, pandas as pd, duckdb
from scipy.sparse import csr_matrix
from scipy.special import expit,ndtr
from pathlib import Path
db=duckdb.connect(config={'threads':3})
folder=Path(__file__).resolve().parents[1]/'output/logit_q'
import os
os.chdir(folder.parents[1])
def get(k):return pd.read_csv(folder/f'logit_{k}.csv',float_precision='round_trip')
results=[]
def batches():
    for i in range(1,11):
        a=db.execute("""select ArrDel15 y, HHILag1 h,ln(MarketFlightsLag1) z,Distance/1000 x,LCC,
        Month::int as Month, ScheduledHour::int as ScheduledHour, DayOfWeek::int as DayOfWeek,Origin,Dest,
        Marketing_Airline_Network,OriginAirportID::bigint*100000+DestAirportID::bigint as rt,dayofyear(FlightDate) as dt
        from read_parquet(?) where HasArrival and HHILag1 is not null""",[f'data/clean/flights_2024_{i:02}.parquet']).df()
        fields=[np.ones(len(a)),a.x,a.z,a.h,a.x**2]
        if model=='m5':fields.append(a.h*a.LCC)
        data=np.column_stack(fields)
        idx=np.tile([names.index(t) for t in names[:4]]+[names.index("Distance_sq")]+([len(names)-1] if model=='m5' else []),(len(a),1))
        cols=[]
        for key,ref in zip(['Month','ScheduledHour','DayOfWeek','Origin','Dest','Marketing_Airline_Network'],[1,6,1,'ATL','ATL','AA']):
            mapping={s:(-1 if s==ref else names.index(f'{key}_{s}')) for s in a[key].unique()}
            cols.append(a[key].map(mapping))
        cat=np.column_stack(cols)
        val=np.column_stack([data,cat>=0])
        ind=np.column_stack([idx,np.maximum(0,cat)]).astype('int32')
        X=csr_matrix((val.ravel(),ind.ravel(),np.arange(0,val.size+1,val.shape[1])),shape=(len(a),len(b)))
        X.eliminate_zeros()
        yield a,X
for model in ['m4','m5']:
    co=get(model+'_coefficients');names=list(co.term);b=co.coefficient.to_numpy()
    H=np.zeros((len(b),len(b)));score=np.zeros(len(b));ll=delta=n=0
    for a,X in batches():
        z=X@b;p=expit(z);w=p*(1-p)
        H+=(X.T@X.multiply(w[:,None])).toarray()
        score+=X.T@(a.y-p);ll+=(a.y*z-np.logaddexp(0,z)).sum()
        n+=len(a)
        if model=='m4':delta+=(expit(z+(.6-a.h)*b[3])-expit(z+(.5-a.h)*b[3])).sum()
    print(model,n,ll,max(abs(score)),100*delta/n,flush=True)
    assert max(abs(score))<.0001
    j=3 if model=='m4' else len(b)-1
    v=np.linalg.solve(H,np.eye(len(b))[j])
    daily=np.zeros(367);route={};both=ng=0
    for a,X in batches():
        e=(a.y.to_numpy()-expit(X@b))*(X@v)
        daily+=np.bincount(a.dt,e,minlength=367)
        for r,x in pd.Series(e).groupby(a.rt).sum().items():route[r]=route.get(r,0)+x
        rd=pd.Series(e).groupby(a.rt*400+a.dt).sum()
        both+=rd@rd;ng+=len(rd)
    def adj(s,g):return s*g/(g-1)*(n-1)/(n-len(b))
    vr=adj(sum(r*r for r in route.values()),len(route))
    vd=adj(daily@daily,np.count_nonzero(daily))
    for kind,var in zip(["route","route_date"],[vr,vr+vd-adj(both,ng)]):
        se=np.sqrt(var);results.append([model,kind,names[j],b[j],se,2*ndtr(-abs(b[j]/se)),b[j]-1.96*se,b[j]+1.96*se]);print(names[j],b[j],se,2*ndtr(-abs(b[j]/se)),len(route),np.count_nonzero(daily),flush=True)
    assert abs(np.sqrt(vr)-co.route_cluster_se[j])<1e-7



pd.DataFrame(results,columns='model cluster term coef se p low high'.split()).to_csv(folder/'two_way.csv',index=False)
