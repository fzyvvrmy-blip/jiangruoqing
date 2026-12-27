"""Four nested Logits. Run after 26_layers_data.py from CourseProject."""
import csv,sys
from pathlib import Path
import numpy as np,duckdb
from scipy.special import expit,ndtr
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
out=Path('output/logit_reduced')
out.mkdir(exist_ok=True)
cache=Path('../tmp/layers')
# lag rates and shares in 10 pp units
nums={'Distance1000':'miles','DistanceSq':'miles*miles','LogOriginTraffic':'ot','LogDestTraffic':'dtf',
      'OriginRate':'10*ao','DestRate':'10*bd','CarrierShare':'10*sh','CarrierRate':'10*cc',
      'HHI':'10*hhi','LogMarketSize':'sz','RouteRate':'10*route_rate'}
refs={'mo':1,'dow':1,'hr':6,'o':'ATL','d':'ATL','c':'AA'}
layers=[(['Distance1000','DistanceSq'],['mo','dow','hr']),
        (['LogOriginTraffic','LogDestTraffic'],['o','d']),(['CarrierRate'],['c']),(list(nums)[8:],[])]
def write(file,header,rows):
    with (out/(file+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
db=duckdb.connect(config={'threads':2,'memory_limit':'300MB'})
q=db.execute
q("create view f as from '../tmp/layers/m*.parquet'")
q("create temp table routes as select o,d,(row_number() over(order by o,d)-1)::int r from (select distinct o,d from f)")
levels={c:[v[0] for v in q(f'select distinct {c} from f order by 1').fetchall() if v[0]!=ref] for c,ref in refs.items()}
def build(l):
    names=['Intercept']
    expressions=[]
    groups={}
    for num,cats in layers[:l]:
        for t in num:
            expressions.append((len(names),nums[t]));names.append(t)
        for c in cats:
            start=len(names)
            cases=[]
            for v in levels[c]:
                cases.append(f"when '{v}' then {len(names)}")
                names.append(f'{c}_{v}')
            groups[c]=np.arange(start,len(names))
            expressions.append((None,f"case {c} {' '.join(cases)} else -1 end"))
    sql=','.join(f'{s} as j{i}' for i,(_,s) in enumerate(expressions))
    blocks=[]
    for m in range(1,11):
        a=q(f"select y,r,{sql} from '../tmp/layers/m{m}.parquet' join routes using(o,d)").fetchnumpy()
        y=a.pop('y');r=a.pop('r')
        n=len(y);w=len(expressions)+1
        ix=np.zeros((n,w),dtype='int32');val=np.ones((n,w))
        for j,((k,_),v) in enumerate(zip(expressions,a.values()),1):
            if k is None: ix[:,j]=v
            else: ix[:,j]=k;val[:,j]=v
        val[ix<0]=0;ix[ix<0]=0
        X=csr_matrix((val.ravel(),ix.ravel(),np.arange(0,n*w+1,w,dtype='int32')),shape=(n,len(names)))
        X.eliminate_zeros()
        assert np.isfinite(X.data).all()
        for key,arr in [('v',X.data),('i',X.indices),('p',X.indptr)]:
            np.save(cache/f'{mode}{m}{key}.npy',arr)
        arrays=[np.load(cache/f'{mode}{m}{key}.npy',mmap_mode='r') for key in 'vip']
        blocks.append((csr_matrix(tuple(arrays),shape=X.shape),y,r))
    return names,groups,blocks
def fit(blocks,b):
    for step in range(25):
        I=np.zeros((len(b),len(b)));s=np.zeros(len(b))
        for x,y,r in blocks:
            p=expit(x@b)
            s+=x.T@(y-p)
            I+=(x.T@csr_matrix((x.data*np.repeat(p*(1-p),np.diff(x.indptr)),x.indices,x.indptr),shape=x.shape)).toarray()
        active=I.diagonal()>0
        err=abs(s).max()
        if err<1e-5:return b,I,active,err
        b[active]+=np.linalg.solve(I[np.ix_(active,active)],s[active])
    raise RuntimeError(err)
def metrics(y,z):
    k=y.sum()
    return (rankdata(z)[y==1].sum()-k*(k+1)/2)/(k*(len(y)-k)),np.mean(np.logaddexp(0,z)-y*z)
mode='reduced'
def baseline(name):
    with (out.parent/'logit_layers'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return [row for row in csv.reader(f) if row[0]=='M1']
rows=baseline('coefficients');summary=baseline('fit');cv=baseline('cv')
for l in range(2,5):
    label='M'+str(l)
    names,groups,blocks=build(l)
    n=sum(len(y) for x,y,r in blocks);k=len(names);g=6665
    assert n==6174948 and sum(y.sum() for x,y,r in blocks)==1306255
    b=np.zeros(k);b[0]=-1.3
    for m in range(5,10):
        b,I,active,err=fit(blocks[:m],b)
        freq=sum(np.asarray(x.sum(axis=0)).ravel() for x,y,r in blocks[:m])/sum(len(y) for x,y,r in blocks[:m])
        x,y,r=blocks[m]
        z=x@b
        for ids in groups.values():
            unknown=ids[~active[ids]]
            if len(unknown):z+=np.asarray(x[:,unknown].sum(axis=1)).ravel()*(b[ids]@freq[ids])
        cv.append([label,m+1,len(y),*metrics(y,z),err])
        print(cv[-1],flush=True)
        write('cv','model month n auc logloss score',cv)

    b,I,active,err=fit(blocks,b)
    assert active.all()

    S=np.zeros((g,k));zs=[];ys=[]
    for x,y,r in blocks:
        z=x@b;zs.append(z);ys.append(y)
        S+=(csr_matrix((y-expit(z),(r,np.arange(len(y)))),shape=(g,len(y)))@x).toarray()
    U=np.linalg.solve(I,S.T)
    se=np.sqrt((U**2).sum(axis=1)*g/(g-1)*(n-1)/(n-k))
    z=np.concatenate(zs);y=np.concatenate(ys)
    auc,loss=metrics(y,z)
    slope=np.mean(expit(z)*expit(-z))
    for t,v,s in zip(names,b,se):
        rows.append([label,t,v,s,2*ndtr(-abs(v/s)),v-1.96*s,v+1.96*s,100*slope*v if t in nums and not t.startswith('Distance') else ''])
    summary.append([label,n,k,auc,loss,2*k+2*n*loss,err])
    print(summary[-1],flush=True)
    write('fit','model n parameters train_auc train_logloss AIC score',summary)
    for file,items in [('coefficients',rows),('key',[t for t in rows if t[1] in nums])]:
        write(file,'model term beta cluster_se p ci_low ci_high local_pp_per_unit',items)
    del blocks,x,z,y,zs,ys
