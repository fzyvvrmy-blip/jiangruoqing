"""Shared data and evaluation for Weeks 3, 4 and 6. Only development months."""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import OneHotEncoder
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/ml'
OUT.mkdir(parents=True,exist_ok=True)
CATS=['mo','dow','hr','orig','dest','brand']
NUM=['miles','sq','size_log']



def load():
    with duckdb.connect(config={'threads':2,'preserve_insertion_order':True}) as con:
        files=[str(ROOT/f'data/clean/flights_2024_{m:02}.parquet') for m in range(1,11)]
        frames=[]
        for m,path in enumerate(files,1):
            # Read only prescheduled features and the binary outcome. Preserve file row order.
            x=con.execute("""select Month::smallint mo,DayOfWeek::smallint dow,
            ScheduledHour::smallint hr, Origin orig, Dest dest, Marketing_Airline_Network brand,
            Distance/1000 miles, (Distance/1000)^2 sq, ln(MarketFlightsLag1) size_log,
            HHILag1 hhi, ArrDel15::tinyint y from read_parquet(?)
            where HasArrival and ArrDel15 is not null and HHILag1 is not null""",[path]).df()
            assert x.mo.eq(m).all() and not x.isna().any().any()
            # Stable, injective integer identifiers; no global vocabulary from later folds.
            for col in CATS[3:]:
                x[col]=x[col].map({k:int.from_bytes(k.encode('ascii'),'big') for k in x[col].unique()}).astype('int32')
            frames.append(x)
        return pd.concat(frames,ignore_index=True)


def split(df, month):
    # Week 4, slide 42. Expanding training period and one future validation month.
    assert 4 <= month <= 10
    a, b = np.searchsorted(df.mo, [month, month + 1])
    train, valid = df.iloc[:a], df.iloc[a:b]
    assert train.mo.max() == month - 1 and valid.mo.eq(month).all()
    return train, valid


def design(train, valid, dtype=np.float32):
    # Learn the category dictionary only on the rows used for fitting.
    encoder = OneHotEncoder(handle_unknown="ignore", dtype=dtype)
    cat_train = encoder.fit_transform(train[CATS])
    cat_valid = encoder.transform(valid[CATS])
    def combine(cat, frame):
        numeric = csr_matrix(frame[NUM + ["hhi"]].to_numpy(dtype))
        return hstack([cat, numeric], format="csr")
    return combine(cat_train, train), combine(cat_valid, valid), encoder


def evaluate(month, n, valid, predictions):
    row = dict(month=month, train_n=n, flights=len(valid), events=int(valid.y.sum()))
    for key, p in predictions.items():
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
        row["auc_" + key] = roc_auc_score(valid.y, p)
        row["loss_" + key] = log_loss(valid.y, p.astype(float))
    for metric in ["auc", "loss"]:
        row["delta_" + metric] = row[metric + "_with_hhi"] - row[metric + "_no_hhi"]
    print(row, flush=True)
    return row
