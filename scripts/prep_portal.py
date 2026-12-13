import json, math, re, base64, pandas as pd, numpy as np, cv2, glob
PERSON=re.compile(r'^(MR|MRS|MS|SHRI|SMT|DR)\.?\s',re.I)
def shown(n):
    n=n.strip(); return 'Individual consent holder' if PERSON.match(n) else n
B=json.load(open('data/drishti_bundle.json')); G=json.load(open('v2/noida_geo.json'))
U=pd.read_csv('v2/units_risk.csv'); E=pd.read_csv('v2/hotspot_events.csv')
h=pd.read_parquet('data/noida_hourly.parquet'); h['t']=pd.to_datetime(h.Timestamp)
ST={k:(v['lat'],v['lon']) for k,v in B['stations'].items()}
def km(a,b,c,d): return math.hypot((d-b)*111.32*math.cos(math.radians(a)),(c-a)*110.57)
def bearing(a,b,c,d):  # from station (a,b) to unit (c,d), degrees from north
    return (math.degrees(math.atan2((d-b)*math.cos(math.radians(a)),(c-a)))+360)%360
def mask(n):
    w=n.split(); return ' '.join([w[0]]+['•'*min(len(x),5) for x in w[1:3]])+(' …' if len(w)>3 else '')
def circmean(degs,ws):
    x=np.nansum(np.sin(np.radians(degs))*ws); y=np.nansum(np.cos(np.radians(degs))*ws); return (math.degrees(math.atan2(x,y))+360)%360
U['short']=U.name.map(mask)
events=[]
for _,e in E.sort_values('start').iterrows():
    if e.hours<4: continue
    t0=pd.Timestamp(e.start); seg=h[(h.t>=t0)&(h.t<t0+pd.Timedelta(hours=int(e.hours)))]
    w=seg[seg.station.isin(['Sector-1','Sector-116','Sector-125'])].dropna(subset=['WD','WS'])
    ws=float(w.WS.mean()) if len(w) else float('nan'); wd=circmean(w.WD.values,w.WS.values+0.01) if len(w) else None
    calm=not(ws==ws) or ws<0.8
    la,lo=ST[e.st]; c=[]
    for _,u in U.iterrows():
        d=km(la,lo,u.lat,u.lon)
        if calm: ok=d<=2.0
        else:
            diff=abs((bearing(la,lo,u.lat,u.lon)-wd+180)%360-180); ok=d<=6 and diff<=35
        dp=3 if d<=1 else 2 if d<=2 else 1 if d<=4 else 0
        if ok: c.append(dict(name=shown(u['name']),cat=u['cat'],area=u.area.replace(', Noida',''),km=round(d,1),score=int(u.score)+dp,status=u.status,kind=u.kind,why=u.why,lat=u.lat,lon=u.lon))
    c=sorted(c,key=lambda x:(-x['score'],x['km']))
    nb=seg.pivot_table(index='t',columns='station',values='PM2.5')
    events.append(dict(st=e.st,start=str(t0)[:16],hours=int(e.hours),peak=round(e.peak),nbr=round(e.med),ws=None if ws!=ws else round(ws,1),wd=None if wd is None else round(wd),calm=bool(calm),n=len(c),cand=c[:12],
                       trace={k:[None if pd.isna(v) else round(v) for v in nb[k].values] for k in nb.columns},times=[str(x)[11:16] for x in nb.index]))
print(len(events),[(x['st'],x['start'],x['calm'],x['n']) for x in events])
std=U[(U.kind!='non-industrial')].head(15)
standing=[dict(name=shown(u['name']),cat=u['cat'],area=u.area.replace(', Noida',''),score=int(u.score),status=u.status,kind=u.kind,why=u.why,lat=u.lat,lon=u.lon) for _,u in std.iterrows()]
pts=[dict(lat=round(u.lat,4),lon=round(u.lon,4),cat=u['cat'],st=u.status) for _,u in U.iterrows()]
reg=dict(total=871,expired=70,exp90=36,nocto=138)
cam={}
for tag in ['stack','plant']:
    R=json.load(open(f'/home/claude/cam/{tag}.json')); fr=[]
    for k in range(len(R)):
        im=cv2.imread(f'/home/claude/cam/{tag}_{k:02d}.jpg'); im=cv2.resize(im,(640,360))
        ok,buf=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,70]); fr.append('data:image/jpeg;base64,'+base64.b64encode(buf).decode())
    cam[tag]=dict(frames=fr,read=[dict(t=r['t'],plume=r['plume'],area=round(r['area'],3),op=None if r['opacity']!=r['opacity'] else round(r['opacity'],2),rg=None if r['ringelmann']!=r['ringelmann'] else int(r['ringelmann'])) for r in R])
B.update(live=json.load(open('data/live_forecast.json')),geo=G,events=events,standing=standing,upts=pts,reg=reg,cam=cam)
json.dump(B,open('v2/bundle2.json','w'),separators=(',',':'))
import os; print('bundle MB',os.path.getsize('v2/bundle2.json')/1e6)

# ---- "Today" page data: evening readings and wind for the latest day and for the replay day (7 Nov 2026)
def evening(day):
    t0=pd.Timestamp(day)+pd.Timedelta(hours=17); t1=pd.Timestamp(day)+pd.Timedelta(hours=24)
    s=h[(h.t>=t0)&(h.t<t1)]
    pm={k:(None if pd.isna(v) else round(float(v))) for k,v in s.groupby('station')['PM2.5'].mean().items()}
    w=s[s.station.isin(['Sector-1','Sector-116','Sector-125'])].dropna(subset=['WS','WD'])
    ws=float(w.WS.mean()) if len(w) else None; wd=circmean(w.WD.values,w.WS.values+0.01) if len(w) else None
    return dict(pm=pm,ws=None if ws is None else round(ws,1),wd=None if wd is None else round(wd))
last=str(h.t.max().date())
B2=json.load(open('v2/bundle2.json'))
B2['today']=dict(last=last,ev_last=evening(last),ev_replay=evening('2026-11-07'))
json.dump(B2,open('v2/bundle2.json','w'),separators=(',',':'))
print('today',B2['today'])
