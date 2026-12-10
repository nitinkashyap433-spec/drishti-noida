import json,re,pandas as pd,numpy as np
cent=pd.read_csv('data/osm_sector_centroids.csv').set_index(['zone','sec'])
op=pd.DataFrame(json.load(open('data/drishti_osm_sectors.json'))).dropna(subset=['lat'])
nom=json.load(open('data/drishti_geocode.json'))
MANUAL={ # approximate centroids for named industrial areas (flagged approx)
 'Kasna, Greater Noida':(28.444,77.539),'Ecotech III, Greater Noida':(28.546,77.440),'Ecotech XII, Greater Noida':(28.505,77.478),
 'Hosiery Complex, Phase II, Noida':(28.535,77.397),'Udyog Kendra, Greater Noida':(28.534,77.436),'Jarcha':(28.556,77.618),
 'Phase 2, Noida':(28.533,77.398),'Phase 3, Noida':(28.622,77.382)}
def osm_named(pat):
    m=op[op.n.str.contains(pat,case=False,na=False)]
    return (m.lat.median(),m.lon.median()) if len(m) else None
geo={}
areas=json.load(open('data/areas.json'))
for a in areas:
    m=re.match(r'Sector 0?(\d+[A-Z]?), (.*)',a)
    src=None;ll=None
    if m:
        sec=m.group(1); zone='GN' if ('Greater' in m.group(2) or 'Yamuna' in m.group(2)) else 'N'
        if (zone,sec) in cent.index: ll=tuple(cent.loc[(zone,sec)]); src='osm_sector'
        elif zone=='N' and ('N',sec) not in cent.index and ('GN',sec) in cent.index and False: pass
    if ll is None and a in MANUAL: ll=MANUAL[a]; src='approx'
    if ll is None and a.startswith('Surajpur'): ll=osm_named('Surajpur Industrial'); src='osm_named'
    if ll is None and a.startswith('Noida Special'): ll=osm_named('Noida Special Economic'); src='osm_named'
    if ll is None:
        v=nom.get(a)
        if v and v!='ERR':
            lat,lon,name=v
            ok=True
            if m: ok=re.search(r'Sector[\s\-]*'+m.group(1).lstrip('0')+r'\b',name,re.I) is not None and not re.match(r'^\d',name)
            if ok: ll=(lat,lon); src='nominatim'
    if ll: geo[a]=dict(lat=round(float(ll[0]),5),lon=round(float(ll[1]),5),src=src)
u=pd.read_csv('data/units.csv',dtype=str)
u['lat']=u.area.map(lambda a:geo.get(a,{}).get('lat')); u['lon']=u.area.map(lambda a:geo.get(a,{}).get('lon')); u['geo_src']=u.area.map(lambda a:geo.get(a,{}).get('src'))
print('areas located',len(geo),'/',len(areas)); print('units located',round(u.lat.notna().mean(),3))
print(u[u.lat.notna()].groupby('category').size().to_dict(), u.geo_src.value_counts().to_dict())
u.to_csv('data/units_geo.csv',index=False); json.dump(geo,open('data/area_geo.json','w'))
# stations
ST={}
for s in ['1','62','116','125','39','110','143','150']:
    if ('N',s) in cent.index: ST['Sector-'+s]=tuple(round(x,5) for x in cent.loc[('N',s)])
print(ST)
