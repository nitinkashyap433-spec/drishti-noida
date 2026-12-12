import json, re, pandas as pd, numpy as np
from shapely.geometry import shape, Point
g=json.load(open('geo/noida_osm_outline.json'))
N=shape(g['Noida_full'][0]['geojson']); Ns=N.simplify(0.0012, preserve_topology=True)
outline=[[round(x,5),round(y,5)] for x,y in Ns.exterior.coords]
# context: Delhi state + Ghaziabad district outline, clipped to view box
from shapely.geometry import box
VB=box(77.24,28.38,77.56,28.70)
ctx={}
for k,want in [('Delhi','state'),('Ghaziabad','state_district')]:
    for e in g[k]:
        if e['addresstype']==want:
            s=shape(e['geojson']).simplify(0.0015).intersection(VB)
            geoms=getattr(s,'geoms',[s]); ctx[k]=[[[round(x,5),round(y,5)] for x,y in gg.exterior.coords] for gg in geoms if gg.geom_type=='Polygon']
yam=[e for e in g['Yamuna River'] if e['geojson']['type'] in('Polygon','MultiPolygon')]
riv=[]
for e in yam:
    s=shape(e['geojson']).simplify(0.0008).intersection(VB)
    for gg in getattr(s,'geoms',[s]):
        if gg.geom_type=='Polygon': riv.append([[round(x,5),round(y,5)] for x,y in gg.exterior.coords])
print('outline pts',len(outline),'ctx',{k:len(v) for k,v in ctx.items()},'river polys',len(riv))
# ---- units risk
d=pd.read_csv('data/drishti_ocmms_noida_consents.csv')
d['g']=pd.to_datetime(d.granted_date,dayfirst=True,errors='coerce'); d['e']=pd.to_datetime(d.expiry_date,dayfirst=True,errors='coerce')
d['k']=d.name.str.upper().str.strip()
d=d[(d.dealing_group=='Noida')]
geo=pd.read_csv('data/units_geo.csv'); geo['k']=geo.key.str.upper().str.strip()
geo=geo.drop_duplicates('k').set_index('k')
CONS=re.compile(r'INFRA|BUILD|DEVELOPER|REALT|ESTATE|HOMES|GREENS|CONSTRUCT|PROJECT')
TODAY=pd.Timestamp('2026-12-13')
NONIND=re.compile(r'HOSPITAL|DIAGNOS|MEDICAL|CLINIC|HEALTH|NURSING|PATHOLOG|IMAGING|SCAN|DENTAL|EYE|HOTEL|RESORT|SCHOOL|COLLEGE|UNIVERSITY|MALL|SOFTWARE|INFOSYS|CONSULT|BANK|TOWER|HOUSING|APARTMENT|SOCIETY|RESIDEN|BANQUET|RESTAURANT|LAB\b|LABS\b|CHILD|MATERNITY|CARE')
rows=[]; allrows=[]
for k,gr in d.groupby('k'):
    cat=gr.sort_values('g').category.iloc[-1]
    if cat not in('RED','ORANGE'): continue
    airish=gr.application_for.isin(['air','both']).any()
    cto=gr[gr.type=='CTO']; has_cto=len(cto)>0
    exp=cto.e.max() if cto.e.notna().any() else pd.NaT
    if not has_cto: status='No consent to operate on record'
    elif pd.isna(exp): status='No expiry listed'
    elif exp<TODAY: status='Consent expired'
    elif exp<TODAY+pd.Timedelta(days=90): status='Expires within 90 days'
    else: status='Valid'
    allrows.append(dict(cat=cat,status=status,nonind=bool(NONIND.search(k)),air=bool(airish)))
    if k not in geo.index: continue
    r=geo.loc[k]; lat,lon=float(r.lat),float(r.lon)
    if not N.contains(Point(lon,lat)): continue
    nonind=bool(NONIND.search(k)); kind='non-industrial' if nonind else ('construction' if CONS.search(k) else 'industry')
    rows.append(dict(name=gr.name.iloc[-1].strip(),cat=cat,area=r.area,lat=lat,lon=lon,air=bool(airish),status=status,expiry=None if pd.isna(exp) else exp.strftime('%d %b %Y'),nonind=nonind,geo=r.geo_src,kind=kind))
A=pd.DataFrame(allrows); print('REGISTER LEVEL',len(A),A['cat'].value_counts().to_dict(),A.status.value_counts().to_dict()); Ai=A[~A.nonind&A.air]; print('industrial w air consent',len(Ai),Ai.status.value_counts().to_dict(), 'red expired',((Ai.status=='Consent expired')&(Ai['cat']=='RED')).sum())
U=pd.DataFrame(rows); print('units in Noida boundary, Red/Orange:',len(U), U.cat.value_counts().to_dict())
print(U.status.value_counts().to_dict()); print('non-industrial',U.nonind.sum(),'air consent',U.air.sum())
# upwind areas per station from bundle
B=json.load(open('data/drishti_bundle.json'))
up={}
for st,lst in B['upwind'].items():
    top=[x for x in lst if x['excess']>=5][:2]
    for x in top:
        for a in x['areas']: up.setdefault(a,set()).add(f"{st.replace('Sector-','Sector ')} ({x['dir']} wind)")
ZONES={'Zone 1':lambda la,lo:28.512<la<28.558 and 77.383<lo<77.432,'Zone 2':lambda la,lo:28.596<la<28.634 and 77.343<lo<77.393,'Zone 3':lambda la,lo:(28.578<la<28.598 and 77.389<lo<77.408) or (28.492<la<28.514 and 77.363<lo<77.418)}
def score(r):
    s=0; why=[]
    if r['cat']=='RED': s+=3; why.append('Red category')
    else: s+=1; why.append('Orange category')
    if r.status=='Consent expired': s+=3; why.append('consent expired '+(r.expiry or ''))
    elif r.status=='No consent to operate on record': s+=2; why.append('no consent to operate on record')
    elif r.status=='Expires within 90 days': s+=1; why.append('consent expires '+r.expiry)
    if r.area in up: s+=2; why.append('upwind of '+', '.join(sorted(up[r.area])))
    if r.nonind: s-=2; why.append('office or service unit (DG sets only)')
    if r.kind=='construction': why.append('construction or real estate project')
    if not r.air: s-=1; why.append('water consent only')
    z=[n for n,f in ZONES.items() if f(r.lat,r.lon)]
    return s,'; '.join(why),(z[0] if z else '')
U[['score','why','zone']]=U.apply(lambda r:pd.Series(score(r)),axis=1)
U=U.sort_values(['score','cat'],ascending=[False,False]).reset_index(drop=True)
U.to_csv('v2/units_risk.csv',index=False)
print(U.head(12)[['name','cat','area','status','score','why']].to_string())
ind=U[~U.nonind]
print('industrial red/orange',len(ind),'expired',(ind.status=='Consent expired').sum(),'red expired',((ind.status=='Consent expired')&(ind.cat=='RED')).sum(),'no CTO',(ind.status=='No consent to operate on record').sum(),'exp90',(ind.status=='Expires within 90 days').sum())
json.dump(dict(outline=outline,ctx=ctx,river=riv),open('v2/noida_geo.json','w'))
