import pandas as pd, glob, re
fr=[]
for f in sorted(glob.glob('data/cpcb/Raw_Data_*.csv')):
    m=re.search(r'Raw_Data_(\d{4})_site_(\d+)_(sector\d+)',f)
    d=pd.read_csv(f,na_values=['NA'])
    d=d.rename(columns=lambda c:c.split(' (')[0])
    d['site']='site_'+m.group(2); d['station']=m.group(3).replace('sector','Sector-')
    fr.append(d[['Timestamp','site','station','PM2.5','PM10','NO2','CO','AT','RH','WS','WD','RF']])
h=pd.concat(fr); h['Timestamp']=pd.to_datetime(h.Timestamp)
h=h.drop_duplicates(['site','Timestamp']).sort_values(['site','Timestamp'])
h.to_parquet('data/noida_hourly.parquet')
print(h.shape)
print(h.groupby('station').agg(start=('Timestamp','min'),end=('Timestamp','max'),n=('Timestamp','size'),pm25_cov=('PM2.5',lambda s:s.notna().mean().round(2)),ws_cov=('WS',lambda s:s.notna().mean().round(2))))
