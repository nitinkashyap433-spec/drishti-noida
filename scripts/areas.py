import pandas as pd,re,json
d=pd.read_csv('data/drishti_ocmms_noida_consents.csv',dtype=str)
d['key']=d.name.str.upper().str.strip()
u=d.sort_values('granted_date').drop_duplicates('key',keep='last').copy()
NAMED=[('HOSIERY|HOISERY','Hosiery Complex, Phase II, Noida'),('NSEZ|NOIDA SPECIAL ECONOMIC','Noida Special Economic Zone, Noida'),
('ECOTECH[\s\-]*(III|3)\b','Ecotech III, Greater Noida'),('ECOTECH[\s\-]*(XII|12)','Ecotech XII, Greater Noida'),('ECOTECH[\s\-]*(XI|11)\b','Ecotech XI, Greater Noida'),('ECOTECH[\s\-]*(VI|6)\b','Ecotech VI, Greater Noida'),('ECOTECH[\s\-]*(II|2)\b','Ecotech II, Greater Noida'),('ECOTECH[\s\-]*(I|1)\b','Ecotech I, Greater Noida'),('ECOTECH','Ecotech III, Greater Noida'),
('SITE[\s\-]*B\b','Site B, Surajpur Industrial Area, Greater Noida'),('SITE[\s\-]*C\b','Site C, Surajpur Industrial Area, Greater Noida'),('SITE[\s\-]*(4|IV)\b','Site 4, Kasna, Greater Noida'),('SITE[\s\-]*(5|V)\b','Site 5, Kasna, Greater Noida'),
('KASNA','Kasna, Greater Noida'),('SURAJPUR','Surajpur, Greater Noida'),('UDYOG KENDRA','Udyog Kendra, Greater Noida'),('KNOWLEDGE PARK','Knowledge Park II, Greater Noida'),('TECHZONE|TECH ZONE','Techzone IV, Greater Noida West'),
('DADRI','Dadri, Gautam Buddha Nagar'),('YAMUNA EXP|YEIDA|YAMUNA AUTH','Sector 18, Yamuna Expressway, Greater Noida'),('PHASE[\s\-]*(II|2)','Phase 2, Noida'),('PHASE[\s\-]*(III|3)','Phase 3, Noida'),('JEWAR','Jewar'),('JARCHA','Jarcha'),('BISRAKH','Bisrakh'),('SIKANDRABAD','Sikandrabad')]
def area(a):
    a=str(a).upper()
    gn='GREATER NOIDA' in a or 'GR. NOIDA' in a or 'GR NOIDA' in a
    m=re.search(r'SEC(?:TOR)?[\s\-\.:]*(\d+[A-Z]?)\b',a)
    for pat,name in NAMED:
        if re.search(pat,a): return name
    if m:
        s=m.group(1)
        if 'YAMUNA' in a: return f'Sector {s}, Yamuna Expressway'
        return f'Sector {s}, Greater Noida' if gn else f'Sector {s}, Noida'
    return None
u['area']=u.address.map(area)
print('located',round(u.area.notna().mean(),3),'unique areas',u.area.nunique())
u.to_csv('data/units.csv',index=False)
json.dump(sorted(u.area.dropna().unique().tolist()),open('data/areas.json','w'))
print(u.area.value_counts().head(10))
