import pandas as pd, numpy as np, lightgbm as lgb, json
h=pd.read_parquet('data/noida_hourly.parquet')
core=['Sector-1','Sector-116','Sector-125','Sector-62']
h=h[h.station.isin(core)].copy()
# clean: drop impossible values, flag stuck
h.loc[(h['PM2.5']<=0)|(h['PM2.5']>1000),'PM2.5']=np.nan
h['date']=h.Timestamp.dt.floor('D')
# city wind (Sector-62 has none): mean of other stations by hour
w=h.groupby('Timestamp')[['WS','AT','RH']].mean()
h['u']=-h.WS*np.sin(np.radians(h.WD)); h['v']=-h.WS*np.cos(np.radians(h.WD))
uv=h.groupby('Timestamp')[['u','v']].mean()
d=h.groupby(['station','date']).agg(pm=('PM2.5','mean'),cnt=('PM2.5','count'),pm10=('PM10','mean'),no2=('NO2','mean')).reset_index()
d.loc[d.cnt<16,'pm']=np.nan   # CPCB-style 16/24 hour completeness
met=w.join(uv).reset_index(); met['date']=met.Timestamp.dt.floor('D')
met=met.groupby('date').agg(ws=('WS','mean'),at=('AT','mean'),rh=('RH','mean'),u=('u','mean'),v=('v','mean'),atmin=('AT','min')).reset_index()
d=d.merge(met,on='date',how='left').sort_values(['station','date'])
g=d.groupby('station')
for k in range(1,8): d[f'pm_l{k}']=g.pm.shift(k)
d['pm_r7']=g.pm.transform(lambda s:s.shift(1).rolling(7,min_periods=4).mean())
for c in ['ws','at','rh','u','v','atmin','no2','pm10']: d[c+'_l1']=g[c].shift(1)
d['doy_s']=np.sin(2*np.pi*d.date.dt.dayofyear/365.25); d['doy_c']=np.cos(2*np.pi*d.date.dt.dayofyear/365.25)
d['dow']=d.date.dt.dayofweek; d['st']=d.station.astype('category').cat.codes
# city mean yesterday (regional signal)
cm=d.groupby('date').pm.mean().shift(1).rename('city_l1'); d=d.merge(cm,left_on='date',right_index=True,how='left')
feats=[f'pm_l{k}' for k in range(1,8)]+['pm_r7','ws_l1','at_l1','rh_l1','u_l1','v_l1','atmin_l1','no2_l1','pm10_l1','doy_s','doy_c','dow','st','city_l1']
res={}
out=[]
for H in [1,2,3]:   # forecast horizon in days: predict pm at date using info up to date-H
    X=d.copy()
    if H>1:
        sh=H-1
        for c in feats:
            if c not in ['doy_s','doy_c','dow','st']: X[c]=X.groupby('station')[c].shift(sh)
    X=X.dropna(subset=['pm']+['pm_l1'])
    tr=X[X.date<'2024-01-01']; te=X[X.date>='2024-01-01']
    m=lgb.LGBMRegressor(n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,objective='l1',verbose=-1)
    m.fit(tr[feats],np.log1p(tr.pm))
    te=te.copy(); te['pred']=np.expm1(m.predict(te[feats]))
    # quantile bands
    lo=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.03,objective='quantile',alpha=0.1,verbose=-1).fit(tr[feats],tr.pm)
    hi=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.03,objective='quantile',alpha=0.9,verbose=-1).fit(tr[feats],tr.pm)
    te['lo']=lo.predict(te[feats]); te['hi']=hi.predict(te[feats])
    te['persist']=te.pm_l1   # tomorrow = latest observed day
    clim=tr.groupby([tr.station,tr.date.dt.dayofyear]).pm.mean()
    te['clim']=[clim.get((s,doy),np.nan) for s,doy in zip(te.station,te.date.dt.dayofyear)]
    def mae(c): return float((te[c]-te.pm).abs().mean())
    def cls(c,thr=120):
        y=te.pm>thr; p=te[c]>thr
        hit=(y&p).sum()/max(y.sum(),1); far=((~y)&p).sum()/max(p.sum(),1)
        return round(float(hit),3),round(float(far),3)
    res[H]={'n_test':int(len(te)),'mae':{c:round(mae(c),1) for c in ['pred','persist','clim']},
            'very_poor_hit_far':{c:cls(c) for c in ['pred','persist','clim']},
            'band_coverage':round(float(((te.pm>=te.lo)&(te.pm<=te.hi)).mean()),3)}
    te['H']=H; out.append(te[['station','date','H','pm','pred','lo','hi','persist','clim']])
    if H==1:
        imp=pd.Series(m.booster_.feature_importance('gain'),feats).sort_values(ascending=False); res['importance']=(imp/imp.sum()).round(3).head(8).to_dict()
pd.concat(out).to_parquet('data/forecast_test.parquet')
d.to_parquet('data/daily.parquet')
print(json.dumps(res,indent=1,default=str))
