from bs4 import BeautifulSoup
from pathlib import Path
import pandas as pd
base=Path('/mnt/data/files'); out=Path('/mnt/data/EduPro_Project/data')
files={
 'users':'EduPro Online Platform.xlsx - Google Sheets.html',
 'courses':'EduPro Online Platform.xlsx - Google Sheets3.html',
 'teachers':'EduPro Online Platform.xlsx - Google Sheets 5.html',
 'transactions':'EduPro Online Platform.xlsx - Google Sheets 4.html'}
for key,fn in files.items():
 s=BeautifulSoup((base/fn).read_text(errors='ignore'),'html.parser')
 rows=[]
 for tr in s.find_all('tr'):
  vals=[c.get_text(' ',strip=True) for c in tr.find_all(['td','th'])]
  if vals and vals[0].isdigit() and int(vals[0])>=1:
   vals=vals[1:]
   while vals and vals[-1]=='': vals.pop()
   rows.append(vals)
 headers=rows[0]; records=[]
 for r in rows[1:]:
  r=(r+['']*len(headers))[:len(headers)]
  if any(x!='' for x in r): records.append(r)
 df=pd.DataFrame(records,columns=headers)
 df.to_csv(out/f'{key}.csv',index=False)
 print(key,len(df),list(df.columns))
