# Real forecast for the two days after the latest data (station data only: no weather forecast is used).
import pandas as pd, numpy as np, lightgbm as lgb, json
d=pd.read_parquet('data/daily.parquet')
feats=[f'pm_l{k}' for k in range(1,8)]+['pm_r7','ws_l1','at_l1','rh_l1','u_l1','v_l1','atmin_l1','no2_l1','pm10_l1','doy_s','doy_c','dow','st','city_l1']
last=d.date.max(); D1=last+pd.Timedelta(days=1); D2=last+pd.Timedelta(days=2)
# append the next day for each station so lag features can be computed for it
base=d[['station','date','pm','pm10','no2','ws','at','rh','u','v','atmin']].copy()
nxt=pd.DataFrame([dict(station=s,date=D1) for s in base.station.unique()])
e=pd.concat([base,nxt]).sort_values(['station','date']).reset_index(drop=True)
g=e.groupby('station')
for k in range(1,8): e[f'pm_l{k}']=g.pm.shift(k)
e['pm_r7']=g.pm.transform(lambda s:s.shift(1).rolling(7,min_periods=4).mean())
for c in ['ws','at','rh','u','v','atmin','no2','pm10']: e[c+'_l1']=g[c].shift(1)
e['doy_s']=np.sin(2*np.pi*e.date.dt.dayofyear/365.25); e['doy_c']=np.cos(2*np.pi*e.date.dt.dayofyear/365.25)
e['dow']=e.date.dt.dayofweek; e['st']=e.station.astype('category').cat.codes
cm=e.groupby('date').pm.mean().shift(1).rename('city_l1'); e=e.drop(columns=[c for c in ['city_l1'] if c in e]).merge(cm,left_on='date',right_index=True,how='left')
P=dict(n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,objective='l1',verbose=-1)
out={}
for H,T in [(1,D1),(2,D2)]:
    X=e.copy()
    if H>1:
        for c in feats:
            if c not in ['doy_s','doy_c','dow','st']: X[c]=X.groupby('station')[c].shift(H-1)
    tr=X.dropna(subset=['pm','pm_l1'])
    m=lgb.LGBMRegressor(**P).fit(tr[feats],np.log1p(tr.pm))
    # residuals on the unseen test period (2024 to now), winter months, from the earlier honest test
    t=pd.read_parquet(f'data/test_H{H}.parquet'); t=t[t.date.dt.month.isin([10,11,12,1,2])].dropna(subset=['pm','ai'])
    r=np.log1p(t.pm)-np.log1p(t.ai)
    row=X[X.date==D1].copy()   # features known at the end of the last data day
    if H==2:
        row['doy_s']=np.sin(2*np.pi*T.dayofyear/365.25); row['doy_c']=np.cos(2*np.pi*T.dayofyear/365.25); row['dow']=T.dayofweek
    row=row.dropna(subset=['pm_l1']) if H==1 else row.dropna(subset=['pm_l1'])
    for _,rw in row.iterrows():
        p=float(np.expm1(m.predict(rw[feats].to_frame().T.astype(float))[0]))
        lo,hi=[float(np.expm1(np.log1p(p)+q)) for q in np.quantile(r,[0.1,0.9])]
        sev=float((np.expm1(np.log1p(p)+r)>250).mean()); vp=float((np.expm1(np.log1p(p)+r)>120).mean())
        out.setdefault(rw.station,{})[str(T.date())]=dict(pred=round(p),lo=round(lo),hi=round(hi),p_severe=round(sev,2),p_vpoor=round(vp,2))
lastday={s:(None if pd.isna(v) else round(float(v))) for s,v in d[d.date==last].set_index('station').pm.items()}
recent={s:[[str(x.date()),None if pd.isna(v) else round(float(v))] for x,v in zip(gg.date,gg.pm)] for s,gg in d[d.date>=last-pd.Timedelta(days=20)].groupby('station')}
res=dict(made_from=str(last.date()),days=[str(D1.date()),str(D2.date())],stations=out,last_day=lastday,recent=recent)
json.dump(res,open('data/live_forecast.json','w')); print(json.dumps(res['stations'],indent=0)); print(lastday)
