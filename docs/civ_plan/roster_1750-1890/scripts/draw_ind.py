import json, os, sys, itertools, statistics as st
import ind2
from ind2 import C,S,CS,MAJ
b={k:tuple(v) for k,v in json.load(open("i2.json",encoding="utf-8")).items()}
src=open('drawcities.py',encoding='utf-8').read()
e=src.index('names=list(b)'); a2=src.index('S.OCEAN_FROM_START.clear()'); a3=src.index('PAL=['); r=src.index('render("city_map.png"')
body=src[a3:r].replace("ci[n][:8:2]","ci[n]").replace("ci[m][:8:2]","ci[m]")
body=body.replace("for n in names:\n    def bad","for n in MAJ:\n    def bad").replace("itertools.combinations(names,2)","itertools.combinations(MAJ,2)")
body=body.replace("clash=[","for n in CS: col[n]=(150,150,150)\nclash=[")
body=body.replace('l=f"{i} {short.get(n,n)}"','l=f"{i} {short.get(n,n)}" if n in MAJ else n').replace('r=scale*(.62 if i==0 else .3)','r=scale*(.62 if i==0 and n in MAJ else .45 if i==0 else .3)')
body=body.replace('fill=(255,255,255),font=f,anchor=','fill=(255,255,255) if n in MAJ else (205,205,205),font=f if n in MAJ else f2,anchor=').replace("; tf=ImageFont",'; f2=ImageFont.truetype("arial.ttf",max(12,int(scale*(1.0 if scale<18 else .7)))); tf=ImageFont')
ns=dict(MAJ=MAJ,CS=CS); exec("import json, itertools\nfrom PIL import Image, ImageDraw, ImageFont\nimport civplan as C, cities as S, draw\n"+f"b={b!r}\n"+src[e:a2]+body,ns)
t,ci=ns["t"],ns["ci"]; ns["short"].update({"Austria-Hungary":"Austria-Hung.","Durrani Empire":"Durrani Emp.","Mughal Empire":"Mughal Emp.","Qing":"Qing China","United States":"United States"})
R=ns["render"]; full=sum(t[n]["cities"]==8 for n in MAJ); D="ind_out"; os.makedirs(D,exist_ok=True)
R(f"{D}/civs_1750-1890.png",11,(0,0,255,127),f"1750s-1890s: {len(MAJ)} civs ({full} fit all 8 cities) and 24 city-states (grey)")
R(f"{D}/zoom_europe.png",22,(0,70,82,127),"Europe, the Middle East and North Africa")
R(f"{D}/zoom_africa.png",20,(0,0,82,82),"Africa")
R(f"{D}/zoom_asia.png",18,(68,30,180,112),"South, East and Southeast Asia")
R(f"{D}/zoom_americas.png",16,(178,0,255,127),"The Americas")
json.dump(dict(civs=[dict(num=i,name=n,tile=b[n],city_tiles=ci[n],**t[n]) for i,n in enumerate(MAJ,1)],city_states=[dict(city=n,culture=CS[n][0],tile=b[n]) for n in CS]),open(f"{D}/starts.json","w",encoding="utf-8"),indent=1,ensure_ascii=False,default=int)
v=[t[n]["value"] for n in MAJ]; print("spread",round(st.pstdev(v)/st.mean(v),3)); print({n:len(ci[n]) for n in CS if len(ci[n])!=1})
c,_=S.simulate(b,14); print("room at 14",sum(len(c[n]) for n in MAJ),{n:len(c[n]) for n in MAJ if len(c[n])<10})
print({n:(t[n]["strat"].get("COAL"),t[n]["strat"].get("OIL"),t[n]["strat"].get("IRON")) for n in MAJ})
print("Maori",ci["Maori"])
