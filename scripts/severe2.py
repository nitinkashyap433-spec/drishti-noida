import pandas as pd, numpy as np, lightgbm as lgb, json
d=pd.read_parquet('data/daily.parquet')
feats=[f'pm_l{k}' for k in range(1,8)]+['pm_r7','ws_l1','at_l1','rh_l1','u_l1','v_l1','atmin_l1','no2_l1','pm10_l1','doy_s','doy_c','dow','st','city_l1']
wx=['ws','at','rh','u','v','atmin']
res={}
P=dict(n_estimators=500,learning_rate=0.03,num_leaves=15,min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
for thr in [200,250]:
 for H in [1,2]:
  X=d.copy()
  if H>1:
    for c in feats:
      if c not in ['doy_s','doy_c','dow','st']: X[c]=X.groupby('station')[c].shift(H-1)
  X=X.dropna(subset=['pm','pm_l1']); X['y']=(X.pm>thr).astype(int)
  tr=X[X.date<'2023-01-01']; va=X[(X.date>='2023-01-01')&(X.date<'2024-01-01')]; te=X[X.date>='2024-01-01'].copy()
  for name,fs in [('ai',feats),('ai_wx',feats+wx)]:
    m=lgb.LGBMClassifier(**P).fit(tr[fs],tr.y); pv=m.predict_proba(va[fs])[:,1]
    # pick cut-off on 2023 validation: smallest false-alarm subject to hit >= persistence hit on validation
    yv=va.y.values.astype(bool); ph=((va.pm_l1>thr).values&yv).sum()/yv.sum()
    best=None
    for c in np.arange(0.05,0.9,0.01):
      a=pv>=c; hit=(a&yv).sum()/yv.sum(); fa=(a&~yv).sum()/max(a.sum(),1)
      if hit>=ph and (best is None or fa<best[2]): best=(c,hit,fa)
    cut=best[0] if best else 0.2
    m2=lgb.LGBMClassifier(**P).fit(pd.concat([tr,va])[fs],pd.concat([tr,va]).y); p=m2.predict_proba(te[fs])[:,1]; te['p_'+name]=p
    y=te.y.values.astype(bool); a=p>=cut
    res[f'{thr}_H{H}_{name}']=dict(cut=round(float(cut),2),hit=round(float((a&y).sum()/y.sum()),3),false_alarm=round(float((a&~y).sum()/max(a.sum(),1)),3),alerts=int(a.sum()))
    hyb=a|(te.pm_l1>thr).values
    res[f'{thr}_H{H}_{name}+persist']=dict(hit=round(float((hyb&y).sum()/y.sum()),3),false_alarm=round(float((hyb&~y).sum()/max(hyb.sum(),1)),3),alerts=int(hyb.sum()))
    te['cut_'+name]=cut
  pers=(te.pm_l1>thr).values; y=te.y.values.astype(bool)
  res[f'{thr}_H{H}_persist']=dict(hit=round(float((pers&y).sum()/y.sum()),3),false_alarm=round(float((pers&~y).sum()/max(pers.sum(),1)),3),alerts=int(pers.sum()),events=int(y.sum()))
  te[['station','date','pm','pm_l1','p_ai','p_ai_wx','cut_ai','cut_ai_wx']].to_parquet(f'data/sev{thr}_H{H}.parquet')
for k,v in res.items(): print(k,v)
json.dump(res,open('data/severe_results.json','w'))
