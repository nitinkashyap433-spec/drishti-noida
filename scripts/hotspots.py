# Finds hotspot events in Nov-Dec 2026 (8-station period): a station reading >80 ug/m3 above
# and >1.6x the median of the other stations, for 3+ consecutive hours. Sector 62 excluded (known sensor fault).
import pandas as pd
h=pd.read_parquet('data/noida_hourly.parquet'); h['t']=pd.to_datetime(h.Timestamp)
p=h.pivot_table(index='t',columns='station',values='PM2.5'); a=p[p.index>='2026-11-01'].where(lambda x:x>0)
m=a.median(axis=1); e=a.sub(m,axis=0); f=(e>80)&(a.div(m,axis=0)>1.6)&(a.notna().sum(axis=1)>=5).values[:,None]
ev=[]
for c in a.columns:
    if c=='Sector-62': continue
    s=f[c]; grp=(s!=s.shift()).cumsum()
    for _,blk in s[s].groupby(grp[s]):
        if len(blk)>=3:
            t0,t1=blk.index[0],blk.index[-1]
            ev.append(dict(st=c,start=str(t0),hours=len(blk),peak=float(a.loc[t0:t1,c].max()),med=float(m.loc[t0:t1].mean())))
pd.DataFrame(ev).sort_values('hours',ascending=False).to_csv('v2/hotspot_events.csv',index=False)
