import pandas as pd,numpy as np,json
def L(s): return [None if (x is None or (isinstance(x,float) and np.isnan(x))) else (round(float(x),1)) for x in s]
B={}
t1=pd.read_parquet('data/test_H1.parquet'); t2=pd.read_parquet('data/test_H2.parquet')
ser={}
for st,g in t1.groupby('station'):
    g=g.sort_values('date'); ser[st]=dict(dates=[str(d.date()) for d in g.date],pm=L(g.pm),ai=L(g.ai),wx=L(g.ai_wx),lo=L(g.ai_wx_lo),hi=L(g.ai_wx_hi),persist=L(g.persist))
B['series']=ser
# metrics
def m(te,c,thr=120):
    y=te.pm>thr; p=te[c]>thr; on=(te.pm>thr)&(te.pm_l1<=thr)
    return dict(mae=round(float((te[c]-te.pm).abs().mean()),1),hit=round(float((y&p).sum()/y.sum()),3),fa=round(float((~y&p).sum()/max(p.sum(),1)),3),onset=round(float((on&p).sum()/max(on.sum(),1)),3))
B['metrics']={f'H{H}':{c:m(te,c) for c in ['persist','ai','ai_wx']}|{'n':int(len(te)),'onsets':int(((te.pm>120)&(te.pm_l1<=120)).sum())} for H,te in [(1,t1),(2,t2)]}
B['metrics']['band80']={'H1':round(float(((t1.pm>=t1.ai_wx_lo)&(t1.pm<=t1.ai_wx_hi)).mean()),3)}
B['severe']=json.load(open('data/severe_results.json'))
for thr in [200,250]:
    s=pd.read_parquet(f'data/sev{thr}_H1.parquet')
    B[f'prob{thr}']=dict(p=[round(float(x),3) for x in s.p_ai_wx],y=[int(x>thr) for x in s.pm],prev=[int(x>thr) for x in s.pm_l1],cut=round(float(s.cut_ai_wx.iloc[0]),2))
B['attrib']=json.load(open('data/attrib.json'))
up=json.load(open('data/upwind.json')); B['stations']=up['stations']; B['upwind']=up['upwind']
dq=json.load(open('data/dq.json')); B['dq']=dq['summary']; B['dq_flags']=dq['recent_flags'][-120:]
u=pd.read_csv('data/units_geo.csv',dtype={'lat':float,'lon':float})
B['units_total']=int(len(u)); B['units_located']=int(u.lat.notna().sum())
B['units_by_cat']=u.category.value_counts().to_dict()
ag=u.dropna(subset=['lat']).groupby('area').agg(lat=('lat','first'),lon=('lon','first'),src=('geo_src','first'),red=('category',lambda s:(s=='RED').sum()),orange=('category',lambda s:(s=='ORANGE').sum()),green=('category',lambda s:(s=='GREEN').sum()),white=('category',lambda s:(s=='WHITE').sum()),n=('category','size')).reset_index()
reds=u[u.category=='RED'].dropna(subset=['lat']).groupby('area').name.apply(lambda s:list(s.head(5)))
ag['red_names']=ag.area.map(reds).apply(lambda x:x if isinstance(x,list) else [])
B['areas']=json.loads(ag.to_json(orient='records'))
B['replay']=json.load(open('data/replay.json'))
# station daily pm for map snapshot: latest 30 days
h=pd.read_parquet('data/noida_hourly.parquet'); last=h[h.Timestamp>=h.Timestamp.max()-pd.Timedelta(days=30)]
B['latest']=last.groupby('station')['PM2.5'].mean().round(0).to_dict()
B['generated']=str(pd.Timestamp.now().date()); B['data_end']=str(h.Timestamp.max())
json.dump(B,open('data/drishti_bundle.json','w'),separators=(',',':'))
import os; print(os.path.getsize('data/drishti_bundle.json')/1e3,'KB'); print(json.dumps(B['metrics'],indent=0)[:900])
