import pandas as pd,numpy as np,json
h=pd.read_parquet('data/noida_hourly.parquet'); core=['Sector-1','Sector-116','Sector-125','Sector-62']
h=h[h.station.isin(core)].copy(); h.loc[(h['PM2.5']<=0)|(h['PM2.5']>1000),'PM2.5']=np.nan
A,B=pd.Timestamp('2026-10-28'),pd.Timestamp('2026-12-13')
w=h[(h.Timestamp>=A)&(h.Timestamp<B)].copy()
h['u']=-h.WS*np.sin(np.radians(h.WD)); h['v']=-h.WS*np.cos(np.radians(h.WD))
cw=h.groupby('Timestamp')[['u','v']].mean(); cw['ws']=np.hypot(cw.u,cw.v); cw['wd']=(np.degrees(np.arctan2(-cw.u,-cw.v))+360)%360
cm=w.groupby('Timestamp')['PM2.5'].mean().rename('city')
w=w.join(cm,on='Timestamp').join(cw[['ws','wd']],on='Timestamp')
labels=['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
up=json.load(open('data/upwind.json'))
events=[]
# hotspot alerts: same rule as the inspection list. A station reads >80 above and >1.6x the median of the
# other stations for 3+ hours, with at least 3 other stations reporting. Sector 62 is left out (known sensor fault).
ha=pd.read_parquet('data/noida_hourly.parquet'); ha=ha[(ha.Timestamp>=A)&(ha.Timestamp<B)&(ha.station!='Sector-62')].copy()
ha.loc[(ha['PM2.5']<=0)|(ha['PM2.5']>1000),'PM2.5']=np.nan
P_=ha.pivot_table(index='Timestamp',columns='station',values='PM2.5')
for st in P_.columns:
    oth=P_.drop(columns=st); med=oth.median(axis=1); n=oth.notna().sum(axis=1)
    cond=((P_[st]-med)>80)&((P_[st]/med)>1.6)&(n>=3)
    run=(cond!=cond.shift()).cumsum()
    for _,blk in cond[cond].groupby(run[cond]):
        if len(blk)<3: continue
        idx=blk.index; wd=float(cw.loc[idx,'wd'].mean()); ws=float(cw.loc[idx,'ws'].mean()); sec=labels[int(((wd+11.25)%360)//22.5)]
        events.append(dict(type='hotspot',station=st,start=str(idx.min()),hours=len(idx),peak=round(float(P_.loc[idx,st].max())),city=round(float(med.loc[idx].mean())),
            wind=f"{sec} {ws:.1f} m/s",upwind=[],red_upwind=0))
# forecast alerts from severe classifier (1 day ahead), city level
s=pd.read_parquet('data/sev250_H1.parquet'); s=s[(s.date>=A)&(s.date<B)]
cut=float(s.cut_ai_wx.iloc[0])
city=s.groupby('date').agg(p=('p_ai_wx','max'),pm=('pm','max'),prev=('pm_l1','max')).reset_index()
for _,r in city.iterrows():
    fired=(r.p>=cut) or (r.prev>250)
    if fired: events.append(dict(type='forecast',for_date=str(r.date.date()),issued=str((r.date-pd.Timedelta(days=1)).date())+' 17:00',prob=round(float(r.p),2),reason=('model' if r.p>=cut else 'today already Severe'),
        outcome=('Severe confirmed' if r.pm>250 else 'not Severe'),actual_max=round(float(r.pm))))
daily=w.groupby([w.Timestamp.dt.floor('D'),'station'])['PM2.5'].mean().unstack().round(0)
f1=pd.read_parquet('data/test_H1.parquet'); f1=f1[(f1.date>=A)&(f1.date<B)]
fc=f1.pivot(index='date',columns='station',values='ai_wx').round(0)
lo=f1.pivot(index='date',columns='station',values='ai_wx_lo').round(0); hi=f1.pivot(index='date',columns='station',values='ai_wx_hi').round(0)
pers=f1.pivot(index='date',columns='station',values='persist').round(0)
hourly=w.pivot_table(index='Timestamp',columns='station',values='PM2.5').round(0)
out=dict(window=[str(A.date()),str(B.date())],severe_cut=round(cut,2),events=sorted(events,key=lambda e:e.get('start',e.get('issued',''))),
  daily={c:[None if pd.isna(x) else x for x in daily[c]] for c in daily.columns},dates=[str(d.date()) for d in daily.index],
  fc={c:[None if pd.isna(x) else x for x in fc[c]] for c in fc.columns},fc_lo={c:[None if pd.isna(x) else x for x in lo[c]] for c in lo.columns},fc_hi={c:[None if pd.isna(x) else x for x in hi[c]] for c in hi.columns},
  persist={c:[None if pd.isna(x) else x for x in pers[c]] for c in pers.columns},fc_dates=[str(d.date()) for d in fc.index],
  hourly={c:[None if pd.isna(x) else x for x in hourly[c]] for c in hourly.columns},hours=[str(t) for t in hourly.index])
json.dump(out,open('data/replay.json','w'))
ev=pd.DataFrame(events); print(ev.type.value_counts().to_dict())
print(ev[ev.type=='forecast'][['for_date','prob','reason','outcome','actual_max']].to_string())
print(ev[ev.type=='hotspot'][['station','start','hours','peak','city','wind','upwind','red_upwind']].head(15).to_string())

# --- calm-wind local attribution ---
u=pd.read_csv('data/units_geo.csv',dtype={'lat':float,'lon':float}).dropna(subset=['lat'])
ST=up['stations']
for e in out['events']:
    if e['type']!='hotspot': continue
    ws=float(e['wind'].split()[1])
    s=ST[e['station']]; dy=(u.lat-s['lat'])*111; dx=(u.lon-s['lon'])*111*np.cos(np.radians(s['lat'])); d=np.hypot(dx,dy)
    near=u[(d<=2.0)&u.category.isin(['RED','ORANGE'])]
    e['mode']='calm: local source likely within 2 km' if ws<0.5 else 'wind-driven: check upwind cluster'
    e['near_red']=int((near.category=='RED').sum()); e['near_orange']=int((near.category=='ORANGE').sum())
    e['near_areas']=near.groupby('area').size().sort_values(ascending=False).head(3).to_dict()
    e['route']=['Noida Authority night patrol (open burning, C&D dust)','Dust Portal: sites within 2 km','UPPCB RO Noida: Red/Orange units within 2 km']
json.dump(out,open('data/replay.json','w'))
print([ (e['station'],e['near_red'],e['near_orange'],list(e['near_areas'].items())) for e in out['events'] if e['type']=='hotspot'][:4])
