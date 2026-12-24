"""Compare quadratic-distance estimates to archived linear-distance estimates."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'output'
def read(folder,name):
    return pd.read_csv(root/folder/('logit_'+name+'.csv'))
def collect(folder):
    def table(name):
        return read(folder,name)
    data={}
    def add(test,term,n,b,se,p,pp):
        data[test]=dict(term=term,n=int(n),coef=b,se=se,p=p,pp=pp)
    b=table('m4_coefficients').set_index('term').loc['HHILag1']
    f=table('m4_fit').iloc[0]
    add('main','HHI',f.flights,b.coefficient,b.route_cluster_se,b.p_value,f.hhi_05_to_06_pp)
    for r in table('m5_effects').itertuples():
        if r.metric=='logit_slope':
            prob=table('m5_effects').query("metric=='change_pp'").set_index('group').loc[r.group,'estimate']
            n=table('m5_groups').set_index('group').flights.get(r.group,f.flights)
            add(r.group,'HHI slope or slope difference',n,r.estimate,r.route_cluster_se,r.p_value,prob)
    r=table('lcc_coefficients').set_index('term').loc['LCC']
    add('LCC pooled','LCC',f.flights,r.coefficient,r.route_cluster_se,r.p_value,table('lcc_gap').iloc[1].difference_pp)
    for r in table('robustness').itertuples():
        add(r.spec,dict(M4_carrier_count='brands',LCC_no_WN='LCC',M5_interaction_no_WN='HHI x LCC').get(r.spec,'HHI'),r.flights,r.coefficient,r.se,r.p_value,r.change_pp)
    for r in table('route_checks').itertuples():
        add(r.spec+' '+r.term,r.term,r.flights,r.coefficient,r.cluster_se,r.p_value,r.probability_pp)
    return pd.DataFrame.from_dict(data,orient='index')
a,b=collect('tables'),collect('logit_q')
assert len(b)==16 and a.n.equals(b.n)
for k in ['M6_route HHILag1','LCC_route_month LCC']:
    assert np.isclose(a.coef[k],b.coef[k],atol=1e-7)
b.join(a[['coef','p','pp']].add_prefix('old_')).to_csv(root/'logit_q/comparison.csv',encoding='utf-8-sig',index_label='test')
print(b.round(6).to_string())
