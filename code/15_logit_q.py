"""Run from repo root. Reuse the team's estimators, writing only output/logit_q/."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
from pathlib import Path
import importlib.util
import sys
import gc
import pandas as pd
import numpy as np
from scipy.sparse import hstack

root=Path(__file__).resolve().parents[1]
old=root/'output/tables'
out=root/'output/logit_q'
out.mkdir(exist_ok=True)
def module(name):
    spec=importlib.util.spec_from_file_location('q_'+name,root/'code'/(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

base=module('05_logit_m4')
def load(extras=None):
    names,blocks=base.load(extras)
    for i,(x,y,r) in enumerate(blocks):
        blocks[i]=(hstack([x,x[:,1].power(2)],format='csr'),y,r)
    return names+['Distance_sq'],blocks

def coefficients(path):
    return pd.read_csv(path,float_precision='round_trip').set_index('term').coefficient
def run(stage):
    print('Running',stage,flush=True)
    if stage=='base':
        ref=pd.read_csv(old/'logit_distance.csv',float_precision='round_trip')
        ref=ref[ref.model=='M4Q'].set_index('term')
        names,blocks=load()
        assert names==list(ref.index)
        base.OUT=out
        base.main_fit(names,blocks)
        np.testing.assert_allclose(coefficients(out/'logit_m4_coefficients.csv'),ref.coefficient,atol=1e-7)
        return
    if stage=='curves':
        plot=module('07_plot_m5')
        plot.tables=out
        plot.fig=out/'M5Q'
        # Reuse the original prediction function with the augmented design matrix.
        import types
        class Loader:
            @staticmethod
            def run_path(path):
                return {'load':load}
        fn=types.FunctionType(plot.predictions.__code__,dict(vars(plot),runpy=Loader))
        plot.render(fn())
        return
    mod=module({'types':'08_logit_lcc','interaction':'06_logit_m5','robust':'09_robustness','routes':'12_route_checks'}[stage])
    mod.OUT=mod.out=out
    mod.m4['load']=load
    if stage in ('types','interaction'):
        def warm_fit(blocks):
            # Initial values only. All coefficients are re-estimated.
            b=coefficients(out/'logit_m4_coefficients.csv')
            if stage=='types':
                b=b[~b.index.str.startswith('Marketing_Airline_Network_')]
            return base.fit(blocks,start=np.r_[b.values,0.])
        mod.m4['fit']=warm_fit
    mod.main()

if __name__=='__main__':
    for stage in (sys.argv[1:] or ['base','interaction','types','robust','routes','curves']):
        run(stage)
        gc.collect()
