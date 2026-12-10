import pandas as pd, numpy as np, json
h=pd.read_parquet('data/noida_hourly.parquet')
rows=[];flags=[]
for st,g in h.groupby('station'):
    g=g.set_index('Timestamp').sort_index()
    full=pd.date_range(g.index.min(),g.index.max(),freq='h'); g=g.reindex(full)
    pm=g['PM2.5']; n=len(g)
    miss=pm.isna()
    # longest gap
    run=(miss!=miss.shift()).cumsum(); gaps=miss.groupby(run).sum(); longest=int(gaps.max())
    stuck=(pm.diff()==0)&(pm.diff().shift(1)==0)&(pm.diff().shift(2)==0)&pm.notna()  # same value 4h+
    spike=(pm>3*pm.rolling(24,min_periods=12).median())&(pm>150)
    inv=(g['PM2.5']>g['PM10']*1.02)&g['PM10'].notna()
    neg=(g['PM2.5']<=0)
    metmiss=g['WS'].isna()
    r=dict(station=st,start=str(full.min().date()),end=str(full.max().date()),hours=n,
        pm25_complete=round(1-miss.mean(),3),longest_gap_h=longest,stuck_h=int(stuck.sum()),spikes=int(spike.sum()),
        pm25_gt_pm10_h=int(inv.sum()),zero_or_neg=int(neg.sum()),wind_complete=round(1-metmiss.mean(),3))
    # recent 30-day view
    rec=g.loc[g.index>=g.index.max()-pd.Timedelta(days=30)]
    r['last30_pm25_complete']=round(rec['PM2.5'].notna().mean(),3)
    r['last30_wind_complete']=round(rec['WS'].notna().mean(),3)
    rows.append(r)
    for t in g.index[stuck|spike|inv]:
        if t>=pd.Timestamp('2025-10-01'):
            kind='stuck value' if stuck.get(t,False) else ('spike' if spike.get(t,False) else 'PM2.5 > PM10')
            flags.append(dict(station=st,time=str(t),kind=kind,pm25=None if pd.isna(pm[t]) else float(pm[t]),pm10=None if pd.isna(g['PM10'][t]) else float(g['PM10'][t])))
df=pd.DataFrame(rows); print(df.to_string())
json.dump(dict(summary=rows,recent_flags=flags[-400:]),open('data/dq.json','w'))
print(len(flags), pd.DataFrame(flags).kind.value_counts().to_dict() if flags else {})
