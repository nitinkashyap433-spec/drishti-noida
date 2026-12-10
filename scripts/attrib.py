import pandas as pd, numpy as np, json
h=pd.read_parquet('data/noida_hourly.parquet')
core=['Sector-1','Sector-116','Sector-125','Sector-62']
h=h[h.station.isin(core)&(h.Timestamp>='2022-01-01')].copy()
h.loc[(h['PM2.5']<=0)|(h['PM2.5']>1000),'PM2.5']=np.nan
# city wind for gap filling / Sector-62
h['u']=-h.WS*np.sin(np.radians(h.WD)); h['v']=-h.WS*np.cos(np.radians(h.WD))
cw=h.groupby('Timestamp')[['u','v']].mean()
h=h.join(cw,on='Timestamp',rsuffix='_c')
h['uu']=h.u.fillna(h.u_c); h['vv']=h.v.fillna(h.v_c)
h['ws']=np.hypot(h.uu,h.vv); h['wd']=(np.degrees(np.arctan2(-h.uu,-h.vv))+360)%360
h['month']=h.Timestamp.dt.month
w=h[h.month.isin([10,11,12,1,2])&(h.ws>=0.5)&h['PM2.5'].notna()].copy()
w['hr']=w.Timestamp.dt.hour
# remove diurnal+daily regional signal: local excess = station - city mean same hour
cm=h.groupby('Timestamp')['PM2.5'].mean().rename('city')
w=w.join(cm,on='Timestamp'); w['excess']=w['PM2.5']-w.city
labels=['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
w['sec']=((w.wd+11.25)%360//22.5).astype(int)
out={}
for st,g in w.groupby('station'):
    thr=g['PM2.5'].quantile(0.75)
    t=g.groupby('sec').agg(n=('PM2.5','size'),cpf=('PM2.5',lambda s:(s>thr).mean()),excess=('excess','mean'),pm=('PM2.5','mean'))
    t=t.reindex(range(16)); t['label']=labels
    t=t[t.n>=40] if True else t
    out[st]=dict(threshold=round(float(thr),1),hours=int(len(g)),rose=[dict(dir=r.label,deg=int(i*22.5),n=int(r.n),cpf=round(float(r.cpf),3),excess=round(float(r.excess),1),pm=round(float(r.pm),1)) for i,r in t.iterrows()])
    top=t.sort_values('excess',ascending=False).head(3)
    print(st,'P75',round(thr),'| top excess dirs:',[(r.label,round(r.excess,1),round(r.cpf,2),int(r.n)) for _,r in top.iterrows()])
json.dump(out,open('data/attrib.json','w'))
