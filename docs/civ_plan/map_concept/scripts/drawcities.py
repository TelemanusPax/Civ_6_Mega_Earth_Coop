import json, itertools
from PIL import Image, ImageDraw, ImageFont
import civplan as C, cities as S, draw
b={k:tuple(v) for k,v in json.load(open("s7.json")).items()}
REAL={k:tuple(v) for k,v in json.load(open("real.json")).items()}
names=list(b); ci,ow=S.simulate(b); t=S.table(b,ci,ow)
S.OCEAN_FROM_START.clear(); c0,o0=S.simulate(b); t0=S.table(b,c0,o0); S.OCEAN_FROM_START.add("Maori")
print("Maori with/without ocean:",t["Maori"]["cities"],t["Maori"]["value"],"/",t0["Maori"]["cities"],t0["Maori"]["value"])
aus=lambda p: 109<=p[0]<=139 and 7<=p[1]<=31 and C.cont[p]=="CONTINENT_OCEANIA"
for n in ("Maori","Majapahit"): print(n,"Australian cities",[p for p in ci[n] if aus(p)],"all",ci[n])
PAL=[(230,40,40),(40,110,255),(255,215,0),(170,60,220),(255,130,20),(0,205,210),(255,120,190),(245,245,245),(120,60,20),(150,255,60)]
col={}
for n in names:
    def bad(c):
        s=0
        for m in col:
            d=min(C.dist(x,y) for x in ci[n][:8:2] for y in ci[m][:8:2])
            s+=(1e6 if d<12 else 1e3 if d<20 else 1)*(col[m]==c)
        return s+.1*sum(v==c for v in col.values())
    col[n]=min(PAL,key=bad)
clash=[(a,d) for a,d in itertools.combinations(names,2) if col[a]==col[d] and min(C.dist(x,y) for x in ci[a] for y in ci[d])<8]; print("same colour near:",clash)
short={"Holy Roman Empire":"Holy Roman Emp.","Poland-Lithuania":"Poland-Lith.","Maori":"Māori","Dai Viet":"Đại Việt"}
def render(path,scale,box,title):
    x0,y0,x1,y1=box; rh=scale*.866; top=44
    im=Image.new("RGB",(int((x1-x0+1.5)*scale),int((y1-y0+1.5)*rh)+top),(12,14,18)); d=ImageDraw.Draw(im)
    f=ImageFont.truetype("arialbd.ttf",max(13,int(scale*(1.15 if scale<18 else .8)))); tf=ImageFont.truetype("arialbd.ttf",24)
    ctr=lambda x,y:((x-x0+.5+.5*(y&1))*scale, top+(y1-y+.7)*rh)
    h,u=scale/2+.6,scale*.577+.6
    for y in range(y0,y1+1):
        for x in range(x0,x1+1):
            p=(x,y); cx,cy=ctr(x,y); k=draw.base_color(p)
            if p in ow: w=.3 if C.water(p) else .62; k=tuple(int(a*(1-w)+q*w) for a,q in zip(k,col[ow[p]]))
            d.polygon([(cx,cy-u),(cx+h,cy-u/2),(cx+h,cy+u/2),(cx,cy+u),(cx-h,cy+u/2),(cx-h,cy-u/2)],fill=k)
    for p,n in ow.items():
        if not(x0<=p[0]<=x1 and y0<=p[1]<=y1): continue
        cx,cy=ctr(*p)
        for q in C.nbrs(*p):
            if ow.get(q)==n or abs(q[0]-p[0])>2: continue
            nx,ny=ctr(*q); dx,dy=(nx-cx)/scale,(ny-cy)/scale; mx,my=(cx+nx)/2,(cy+ny)/2; s=scale*.29
            d.line([(mx-dy*s,my+dx*s),(mx+dy*s,my-dx*s)],fill=(0,0,0) if q in ow else (255,255,255),width=max(2,scale//8))
    for n in names:
        for i,p in enumerate(ci[n]):
            if not(x0<=p[0]<=x1 and y0<=p[1]<=y1): continue
            cx,cy=ctr(*p); r=scale*(.62 if i==0 else .3)
            if i==0: d.rectangle([cx-r,cy-r,cx+r,cy+r],fill=col[n],outline=(0,0,0),width=max(2,scale//7))
            else: d.ellipse([cx-r,cy-r,cx+r,cy+r],fill=(255,255,255),outline=(0,0,0),width=max(1,scale//10))
    for i,n in enumerate(names,1):
        p=ci[n][0]
        if x0<=p[0]<=x1 and y0<=p[1]<=y1:
            cx,cy=ctr(*p); l=f"{i} {short.get(n,n)}"; right=cx+scale+d.textlength(l,font=f)<im.width
            d.text((cx+(scale*.8 if right else -scale*.8),cy+(scale*1.3 if n=="Holy Roman Empire" else 0)),l,fill=(255,255,255),font=f,anchor="lm" if right else "rm",stroke_width=3,stroke_fill=(0,0,0))
    d.text((10,9),title,fill=(255,255,255),font=tf); im.save(path)
render("city_map.png",12,(0,0,229,115),"36 civs, 1200-1500: capital (square) and up to 7 more simulated cities (dots), borders 3 tiles out")
render("city_map_europe.png",24,(0,55,75,103),"Europe, Middle East and North Africa")
render("city_map_asia.png",20,(66,26,140,96),"South, East and Southeast Asia")
render("city_map_oceania.png",22,(95,0,158,42),"Majapahit, Australia and the Māori")
json.dump([dict(num=i,name=n,tile=b[n],city_tiles=ci[n],**t[n]) for i,n in enumerate(names,1)],open("final2.json","w"),indent=1)
o={c["name"]:tuple(c["tile"]) for c in json.load(open("s4.json"))}
print("min gap",sorted((C.dist(b[a],b[c]),a,c) for a,c in itertools.combinations(names,2))[:6])
print("unclaimed good land",{k:sum(1 for p in S.LAND if p not in ow and C.cont[p]==k and S.VAL[p]>=2) for k in set(C.cont.values()) if k})
for n in names: print(n,o[n],b[n],"off real",C.dist(REAL[n],b[n]),t[n]["cities"],t[n]["land"],t[n]["value"])
