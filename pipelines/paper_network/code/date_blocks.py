"""Calendar blocks retain all sites on sampled dates; resample within campaigns.

Fixed nonoverlapping 3-date blocks are the primary working design. Blocks
never join nonconsecutive dates or campaigns. This conditions on observed sites
and campaigns; it does not create independent spatial replicates.
"""
import numpy as np
import pandas as pd

def with_campaign(d):
    d=d.copy().reset_index(drop=True)
    if 'campaign' not in d:
        dates=pd.Series(sorted(d.date.unique()))
        runs=(dates.diff().dt.days.fillna(999)>7).cumsum()
        d['campaign']=d.date.map(dict(zip(dates,runs))).astype(str)
    return d

def blocks_for(d, length=3):
    d=with_campaign(d)
    dates=d[['campaign','date']].drop_duplicates().sort_values(['campaign','date'])
    mapping={}
    for campaign,g in dates.groupby('campaign',sort=True):
        last=None; run=-1; pos=0
        for date in g.date:
            if last is None or (date-last).days != 1:
                run+=1; pos=0
            mapping[(campaign,date)]=f'{campaign}|{run}|{pos//length}'
            pos+=1; last=date
    return np.array([mapping[(c,t)] for c,t in zip(d.campaign,d.date)])

def draw_indices(d,rng,length=3,return_draw_groups=False):
    d=with_campaign(d)
    keys=blocks_for(d,length)
    chunks=[]
    for _,g in d.reset_index(drop=True).groupby('campaign',sort=True):
        unique=np.unique(keys[g.index])
        picked=rng.choice(unique,len(unique),replace=True)
        chunks.extend(np.flatnonzero(keys==b) for b in picked)
    indices = np.concatenate(chunks)
    if return_draw_groups:
        # Repeated draws of the same original block are separate bootstrap units.
        return indices, np.concatenate([np.full(len(ix), j) for j,ix in enumerate(chunks)])
    return indices

def inner_splits(d,n=3,buffer=2):
    """Within each campaign hold a contiguous third; synchronize all sites.

    Buffer uses actual date distance, not row distance. No outer test rows enter.
    """
    d=with_campaign(d)
    parts={c:np.array_split(sorted(g.date.unique()),n) for c,g in d.groupby('campaign')}
    for k in range(n):
        te=np.zeros(len(d),bool); buf=np.zeros(len(d),bool)
        for c,pp in parts.items():
            dates=pp[k]
            if not len(dates):continue
            same=d.campaign.eq(c).to_numpy()
            te |= same & d.date.isin(dates).to_numpy()
            lo=pd.Timestamp(min(dates))-pd.Timedelta(days=buffer)
            hi=pd.Timestamp(max(dates))+pd.Timedelta(days=buffer)
            buf |= same & d.date.between(lo,hi).to_numpy()
        tr=~(te|buf)
        # This comparison targets known sites only, rather than silent FE fallback.
        if tr.sum()>100 and te.sum()>30 and set(d.loc[te,'site_id_std'])<=set(d.loc[tr,'site_id_std']):
            yield np.flatnonzero(tr),np.flatnonzero(te)
