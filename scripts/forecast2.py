import pandas as pd, numpy as np, lightgbm as lgb, json
d=pd.read_parquet('data/daily.parquet')
feats=[f'pm_l{k}' for k in range(1,8)]+['pm_r7','ws_l1','at_l1','rh_l1','u_l1','v_l1','atmin_l1','no2_l1','pm10_l1','doy_s','doy_c','dow','st','city_l1']
wx=['ws','at','rh','u','v','atmin']   # same-day weather = stands in for a weather forecast
res={}
for H in [1,2]:
  X=d.copy()
  if H>1:
    for c in feats:
      if c not in ['doy_s','doy_c','dow','st']: X[c]=X.groupby('station')[c].shift(H-1)
  X=X.dropna(subset=['pm','pm_l1'])
  tr=X[(X.date<'2023-01-01')]; va=X[(X.date>='2023-01-01')&(X.date<'2024-01-01')]; te=X[X.date>='2024-01-01'].copy()
  P=dict(n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,objective='l1',verbose=-1)
  for name,fs in [('ai',feats),('ai_wx',feats+wx)]:
    m=lgb.LGBMRegressor(**P).fit(pd.concat([tr,va])[fs],np.log1p(pd.concat([tr,va]).pm))
    te[name]=np.expm1(m.predict(te[fs]))
    # conformal 80% band from validation residuals of a train-only model
    m2=lgb.LGBMRegressor(**P).fit(tr[fs],np.log1p(tr.pm)); r=np.log1p(va.pm)-m2.predict(va[fs])
    q_lo,q_hi=np.quantile(r,[0.1,0.9]); te[name+'_lo']=np.expm1(np.log1p(te[name])+q_lo); te[name+'_hi']=np.expm1(np.log1p(te[name])+q_hi)
  te['persist']=te.pm_l1 if H==1 else te.pm_l1
  thr=120
  onset=(te.pm>thr)&(te.groupby('station').pm.shift(H).fillna(0)<=thr) if False else (te.pm>thr)&(te.pm_l1<=thr)
  def stats(c):
    y=te.pm>thr; p=te[c]>thr
    return dict(mae=round(float((te[c]-te.pm).abs().mean()),1),hit=round(float((y&p).sum()/y.sum()),3),false_alarm=round(float((~y&p).sum()/max(p.sum(),1)),3),onset_caught=round(float((onset&p).sum()/max(onset.sum(),1)),3))
  res[H]={c:stats(c) for c in ['ai','ai_wx','persist']}; res[H]['n_onsets']=int(onset.sum())
  res[H]['band80_cov']={n:round(float(((te.pm>=te[n+'_lo'])&(te.pm<=te[n+'_hi'])).mean()),3) for n in ['ai','ai_wx']}
  te['H']=H; te.to_parquet(f'data/test_H{H}.parquet')
print(json.dumps(res,indent=1))
