"""Four nested Logits. Run after 26_layers_data.py from CourseProject."""
import csv,sys
from pathlib import Path
import numpy as np,duckdb
from scipy.special import expit,ndtr
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
out=Path('output/reduced_checks')
out.mkdir(exist_ok=True)
cache=Path('../tmp/recheck')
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
q("create view f as from '../tmp/recheck/m*.parquet' where mo<=10")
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
        a=q(f"select y,r,lcc::tinyint flag,dayofyear(dt)::smallint dayid,severe::tinyint sev,{sql} from '../tmp/recheck/m{m}.parquet' join routes using(o,d) {condition}").fetchnumpy()
        y=a.pop('y');r=a.pop('r')
        extra.append((a.pop('flag'),a.pop('dayid'),a.pop('sev')))
        if mode=='severe':y=extra[-1][2]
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

def read(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
base={t['term']:float(t['beta']) for t in read('output/logit_reduced/coefficients.csv') if t['model']=='M4'}
import copy,gc
original=copy.deepcopy(layers)
def setup(spec):
    global mode,extra,layers,condition
    mode=spec;extra=[];layers=copy.deepcopy(original)
    condition="where c<>'WN'" if spec.endswith('noWN') else ''
    nums.update(Interaction='10*hhi*lcc',LCC='lcc',Pooled='10*both_hhi',Brands='brands')
    if spec.startswith('interaction'):layers[-1][0].append('Interaction')
    if spec.startswith('type'):layers[2]=(['CarrierRate','LCC'],[])
    if spec in ['pooled','brands']:layers[-1][0][0]=spec.title()
    if spec=='noHHI':layers[-1][0].remove('HHI')
    return build(4)
def run(spec):
    names,groups,blocks=setup(spec)
    n=sum(len(y) for x,y,r in blocks)
    assert n==(5000593 if condition else 6174948)
    b=np.array([base.get(t,0.) for t in names])
    if spec=='pooled':b[names.index('Pooled')]=base['HHI']
    if spec=='severe':b[0]-=1.25
    b,I,active,err=fit(blocks,b)
    if not active.all():
        print('Empty dummy columns excluded:',np.array(names)[~active],flush=True)
        assert condition
        I[~active,~active]=1.
        b[~active]=0.
    if spec=='main':assert max(abs(b-np.array(list(base.values()))))<1e-6
    S=np.zeros((6665,len(b)));delta=np.zeros(2);count=np.zeros(2)
    grid=np.arange(2,11);curve=np.zeros((len(grid),2))
    key='Interaction' if 'interaction' in spec else 'HHI'
    tw=spec in ['main','interaction']
    if tw:
        direction=np.linalg.solve(I,np.eye(len(b))[names.index(key)])
        date=np.zeros(367);cross=0;nc=0
    for (x,y,r),(flag,day,sev) in zip(blocks,extra):
        z=x@b;p=expit(z);e=y-p
        S+=(csr_matrix((e,(r,np.arange(len(y)))),shape=(6665,len(y)))@x).toarray()
        if tw:
            sc=e*(x@direction)
            date+=np.bincount(day,sc,minlength=367)
            rd=np.bincount(r*32+day%32,sc)
            cross+=rd@rd;nc+=np.count_nonzero(rd)
        if spec.startswith('type'):
            z-=flag*b[names.index('LCC')]
            delta+=[expit(z).sum(),expit(z+b[names.index('LCC')]).sum()]
            count+=len(y)
        if spec.startswith('interaction'):
            slope=b[names.index('HHI')]+flag*b[-1]
            z-=x[:,names.index('HHI')].toarray().ravel()*slope
            count+=np.bincount(flag,minlength=2)
            for j,h in enumerate(grid):curve[j]+=np.bincount(flag,expit(z+slope*h),minlength=2)
    U=np.linalg.solve(I,S.T)
    g=np.count_nonzero(np.any(S!=0,axis=1))
    def adj(m):return m/(m-1)*(n-1)/(n-active.sum())
    se=np.sqrt((U*U).sum(axis=1)*adj(g))
    rows=[]
    def add(t,v,s):
        rows.append([spec,n,t,v,s,2*ndtr(-abs(v/s)),v-1.96*s,v+1.96*s,err])
    for t,v,s in zip(np.array(names)[active],b[active],se[active]):add(t,v,s)
    if tw:
        v=se[names.index(key)]**2+(date@date)*adj(np.count_nonzero(date))-cross*adj(nc)
        add(key+'_two_way',b[names.index(key)],np.sqrt(v))
    if spec.startswith('interaction'):
        j=names.index('HHI')
        add('LCC_slope',b[j]+b[-1],np.linalg.norm(U[j]+U[-1])*np.sqrt(adj(g)))
        curve/=count
        write(spec+'_curve','HHI Network LCC',[[h/10,*v] for h,v in zip(grid,curve)])
        print(spec,'changes',(curve[4]-curve[3])*100,flush=True)
    if spec.startswith('type'):
        rate=delta/count
        write(spec+'_gap','n Network LCC gap_pp',[[n,*rate,100*(rate[1]-rate[0])]])
        print(spec,rate,flush=True)
    write(spec,'spec n term beta se p low high score',rows)
    for row in rows:
        if row[2] in ['HHI','LCC','LCC_slope','Interaction','Pooled','Brands'] or 'two_way' in row[2]:print(spec,row[2],*map(float,row[3:6]),flush=True)
if __name__=='__main__':
    for spec in sys.argv[1:] or ['interaction','type','main','pooled','brands','severe','interaction_noWN','type_noWN','noHHI']:
        run(spec);gc.collect()
        for pth in cache.glob(spec+'[0-9]*.npy'):pth.unlink()
