import json,pandas as pd,numpy as np
ST={'Sector-1':(28.59036,77.31239,'osm'),'Sector-62':(28.62549,77.37422,'osm'),'Sector-125':(28.5448,77.33209,'osm'),'Sector-39':(28.56843,77.35208,'osm'),'Sector-143':(28.50244,77.42547,'osm'),
    'Sector-116':(28.5690,77.3934,'approx'),'Sector-110':(28.5420,77.3830,'approx'),'Sector-150':(28.4420,77.4760,'approx')}
u=pd.read_csv('data/units_geo.csv',dtype={'lat':float,'lon':float}).dropna(subset=['lat'])
att=json.load(open('data/attrib.json'))
def bearing_dist(lat1,lon1,lat2,lon2):
    dy=(lat2-lat1)*111.0; dx=(lon2-lon1)*111.0*np.cos(np.radians(lat1))
    return (np.degrees(np.arctan2(dx,dy))+360)%360, np.hypot(dx,dy)
res={}
for st,a in att.items():
    lat,lon,_=ST[st]
    b,dist=bearing_dist(lat,lon,u.lat.values,u.lon.values)
    rose=pd.DataFrame(a['rose']).dropna(subset=['excess'])
    top=rose.sort_values('excess',ascending=False).head(2)
    hits=[]
    for _,r in top.iterrows():
        if r.excess<=0: continue
        diff=np.abs((b-r.deg+180)%360-180)
        sel=(diff<=30)&(dist<=6)&u.category.isin(['RED','ORANGE']).values
        sub=u[sel].assign(dist=dist[sel],bearing=b[sel])
        hits.append(dict(dir=r.dir,deg=int(r.deg),excess=float(r.excess),cpf=float(r.cpf),red=int((sub.category=='RED').sum()),orange=int((sub.category=='ORANGE').sum()),
            areas=sub.groupby('area').size().sort_values(ascending=False).head(4).to_dict(),
            red_units=sub[sub.category=='RED'].sort_values('dist').head(6)[['name','area']].values.tolist()))
    res[st]=hits
    print(st,[(h['dir'],round(h['excess'],1),h['red'],h['orange'],list(h['areas'].items())[:3]) for h in hits])
json.dump(dict(stations={k:dict(lat=v[0],lon=v[1],loc=v[2]) for k,v in ST.items()},upwind=res),open('data/upwind.json','w'))
