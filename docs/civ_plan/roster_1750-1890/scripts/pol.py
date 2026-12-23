import json, heapq, sys, collections, numpy as np
def gaussian_filter(a,s):
    r=int(3*s+.5); k=np.exp(-.5*(np.arange(-r,r+1)/s)**2); k/=k.sum()
    for ax in(0,1):
        q=np.moveaxis(np.pad(a,[(r,r) if i==ax else (0,0) for i in(0,1)],mode="reflect" if a.shape[ax]>r else "edge"),ax,0); n=a.shape[ax]
        a=np.moveaxis(sum(q[i:i+n]*np.float32(w) for i,w in enumerate(k)),0,ax)
    return a
def map_coordinates(A,c,order=0,mode=""): return A[np.clip(np.rint(c[0]).astype(int),0,A.shape[0]-1),np.clip(np.rint(c[1]).astype(int),0,A.shape[1]-1)]
def bd(e,iterations=1):
    o=e.copy(); o[1:]|=e[:-1]; o[:-1]|=e[1:]; o[:,1:]|=e[:,:-1]; o[:,:-1]|=e[:,1:]; return o
def biggest(m):
    left=set(map(tuple,np.argwhere(m))); best=[]
    while left:
        a=left.pop(); st=[a]; part=[a]
        while st:
            y,x=st.pop()
            for q in((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
                if q in left: left.remove(q); st.append(q); part.append(q)
        if len(part)>len(best): best=part
    o=np.zeros_like(m); p=np.array(best); o[p[:,0],p[:,1]]=True; return o
from PIL import Image, ImageDraw, ImageFont
import ind2
from ind2 import C,S,CS,MAJ,ind,warp
POS={k:tuple(v) for k,v in json.load(open("i2.json",encoding="utf-8")).items()}
HIST={ # real places that belonged to each one at some time in 1750-1890: lat, lon, reach
"Britain":"51.5,-.1 54,-1.1 56,-3.2 57.5,-4.2 53,-8 54.3,-7.5","France":"48.9,2.3 45.8,4.8 43.6,1.4 48.1,-1.7 43.5,5.4","Spain":"40.4,-3.7 37.4,-6 41.4,2.2 42.9,-8.5 38.7,-9","Prussia":"52.5,13.4 54.7,20.5 50.9,7 53.5,10 52.4,16.9 48.5,10.5",
"Austria-Hungary":"48.2,16.4 50,14.4 47.5,19 49.8,24 45.8,16 46.8,23.6","Russia":"55.75,37.6 59.9,30.3 50.4,30.5 52.2,21 53.9,27.6 61,25 64.5,40.5,7 55.8,49 56.8,60.6,7 55,73,6 56.5,85,8 52.3,104.3,8 62,129.7,11 59.4,143,8 53,158.6,8 47,39.7 46.5,30.7 46.3,48 64,75,9 63,100,10 66,160,8",
"Ottomans":"41,29 39.9,32.9 39.9,41.3 42.7,23.3 38,23.7 43.9,18.4 44.4,26.1 33.5,36.3 33.3,44.4 21.4,39.8 30.5,47.8,3 36.7,3,3 32.9,13.2 36.8,10.2 25,38","Egypt":"30,31.2 24,32.9 31.2,29.9 29.2,25.5 26,31","Sokoto":"13,5.2 12,8.5 9.2,12.5 10,6","Ashanti":"6.7,-1.6,5 8.5,-1","Ethiopia":"12.6,37.5 9,38.7 9.3,42.1","Zanzibar":"-6.2,39.2 -4,39.7 -8.9,39.5 -5,32.8,4 2,45.3,3",
"Lunda":"-8.5,22.5,6 -10,28.7 -9.5,18","Zulu":"-28.3,31.4,4","Merina":"-18.9,47.5,6 -21.5,47 -15.7,46.3 -13,49.5","Persia":"35.7,51.4 32.6,51.7 38,46.3 29.6,52.5 36.3,59.6 30.3,57","Durrani Empire":"31.6,65.7 34.5,69.2 34.3,62.2 34,71.5,3 30.2,67 28,65","Mughal Empire":"28.65,77.2 27.2,78 31.5,74.3 26.8,81","Marathas":"18.5,73.9 21.1,79.1 22.7,75.9 20.5,85.9 22.3,73.2 17.4,78.5","Bengal":"24.2,88.3 23.8,90.4 25.6,85.1 22.6,88.4",
"Kazakhs":"48.6,67,7 50.4,80.2 50.3,57.2 43.3,68.3 46.8,75","Qing":"39.9,116.4 32,118.8 30.6,114.3 23.1,113.3 30.7,104 34.3,108.9 25,102.7 41.8,123.4 45.8,126.5,6 43.8,87.6,6 39.5,76 42.8,93.5,6 47.9,106.9,6 36,103.8 36.4,94.9,6 26,119.3 25,121.5 48,91.6,6 48.5,135,6 38.5,88,6 42,110,6 28,109","Joseon":"37.5,127 39,125.7 36,128","Japan":"35.7,139.7 35,135.8 31.6,130.5 38.3,140.9 41.8,140.7 43,141.3 34.4,132.5",
"Siam":"13.7,100.5 18.8,99 18,102.6 8.4,100 12.5,103.5","Vietnam":"16.5,107.6 21,105.8 10.8,106.7","Java":"-7.8,110.4,4 -6.2,106.8,3 -7.3,112.7,3","Maori":"-36.8,174.8 -41.3,174.8 -43.5,172.6 -45.9,170.5","Tlingit":"57,-135.3 59.5,-139.7 55.5,-131","Lakota":"44,-103 44.4,-100.3 46.8,-100.8 44.8,-106","Comanche":"34,-101 31,-100 36,-103",
"United States":"38.9,-77 42.4,-71 32.8,-80 40.4,-80 39.1,-84.5 36.2,-86.8 38.6,-90.2 30,-90 28,-82 41.9,-87.6 44.5,-69","Mexico":"19.4,-99 20.7,-103.3 25.7,-100.3 28.6,-106 21,-89.6 17,-96.7 29,-111 35.7,-106,3 34,-118 37.8,-122.4 24,-110 16.7,-92.6","Gran Colombia":"4.6,-74 10.5,-66.9 -.2,-78.5 9,-79.5 10.4,-75.5 8.1,-63.5 5,-68","Peru":"-12,-77 -13.5,-72 -16.5,-68 -8,-79 -17.8,-63 -19.6,-65.8 -5,-75",
"Brazil":"-22.9,-43.2 -13,-38.5 -8,-35 -23.5,-46.6 -1.5,-48.5,6 -3.1,-60,6 -15.6,-56,6 -16,-50,6 -30,-51 -3.7,-38.5 -8,-47,6 -8,-63,6","Mapuche":"-38.7,-72.6 -39,-68 -37,-64 -43,-70"}
def grow(seeds,sea=1.6):
    """seeds: (name, tile, reach). Everybody spreads over land until borders meet; mountains and water slow them down."""
    own={}; pq=[]; k=0
    for n,p,r in seeds: heapq.heappush(pq,(0,k,p,n,r)); k+=1
    while pq:
        c,_,p,n,r=heapq.heappop(pq)
        if p in own: continue
        own[p]=n
        for q in C.nbrs(*p):
            if q in own or C.terrain[q]=="TERRAIN_OCEAN": continue
            d=c+(sea if C.water(q) else 2.2 if C.mountain(q) else 1.5 if C.terrain[q].startswith("TERRAIN_SNOW") else 1)
            if d<=r: k+=1; heapq.heappush(pq,(d,k,q,n,r))
    return {p:n for p,n in own.items() if not C.water(p)}
def game():
    ci,ow=S.simulate(POS,14); s=[(n,p,5) for n in POS for p in (ci[n] if n in MAJ else [POS[n]])]
    own=grow(s)
    for p,n in ow.items():
        if not C.water(p) and p not in own: own[p]=n
    return own,ci
def hist():
    s=[]
    for n,t in HIST.items():
        for x in t.split():
            v=[float(a) for a in x.split(",")]; s.append((n,ind2.snap(v[0],v[1],0),v[2] if len(v)>2 else 5))
    s+=[(n,ind2.CA[n],3) for n in CS]; own=grow(s,3)
    # small unclaimed pockets go to the neighbour with the longest border; whole islands stay unclaimed
    todo={p for p in C.terrain if not C.water(p) and p not in own}
    while todo:
        a=todo.pop(); part=[a]; st=[a]
        while st:
            for q in C.nbrs(*st.pop()):
                if q in todo: todo.remove(q); st.append(q); part.append(q)
        nb=collections.Counter(own[q] for p in part for q in C.nbrs(*p) if q in own and own[q] in MAJ)
        if nb and len(part)<=14: own.update({p:nb.most_common(1)[0][0] for p in part})
    return own,None
SEA,WILD,SNOW,CSC=(181,219,241),(176,240,170),(236,244,240),(250,250,250)
COL={"Britain":(240,110,120),"France":(60,80,230),"Spain":(200,160,30),"Prussia":(70,100,125),"Austria-Hungary":(150,30,75),"Russia":(205,200,20),"Ottomans":(35,95,50),"Egypt":(235,205,110),"Sokoto":(110,140,60),"Ashanti":(245,150,30),"Ethiopia":(255,240,60),"Zanzibar":(200,90,200),"Lunda":(85,170,165),"Zulu":(165,60,40),"Merina":(120,90,200),
"Persia":(240,165,50),"Durrani Empire":(150,200,100),"Mughal Empire":(95,25,130),"Marathas":(225,25,130),"Bengal":(250,130,100),"Kazakhs":(150,140,90),"Qing":(215,225,50),"Joseon":(30,115,215),"Japan":(255,120,170),"Siam":(180,80,145),"Vietnam":(20,150,70),"Java":(245,140,40),"Maori":(20,130,130),"Tlingit":(120,60,40),"Lakota":(215,70,50),"Comanche":(240,175,70),"United States":(20,60,175),"Mexico":(30,135,75),"Gran Colombia":(245,215,50),"Peru":(210,50,70),"Brazil":(10,140,85),"Mapuche":(80,130,215)}
NAME={"Ottomans":"Ottoman Empire","Austria-Hungary":"Austria-Hungary","Qing":"China","Marathas":"Maratha Confederacy","Russia":"Russian Empire","Sokoto":"Sokoto Caliphate","Maori":"Māori","Great Britain":"Britain"}
SC=14
def draw(own,path,title,ci=None):
    W,H=C.W,C.H; cut=min(range(180,191),key=lambda x:(sum(not C.water(((x+d)%W,y)) for y in range(H) for d in(-1,0,1)),abs(x-184)))
    names=MAJ+list(CS); idx={n:i+3 for i,n in enumerate(names)}
    w,h=int((W+.5)*SC),int(H*SC*.866+SC*.3); L=Image.new("I",(w,h),0); d=ImageDraw.Draw(L); u=SC*.577+.8; hh=SC/2+.6
    ctr=lambda p:((((p[0]-cut)%W)+.5+.5*(p[1]&1))*SC,(H-1-p[1]+.65)*SC*.866)
    for p,t in C.terrain.items():
        if C.water(p): continue
        v=idx[own[p]] if p in own else 2 if t.startswith("TERRAIN_SNOW") else 1; x,y=ctr(p)
        d.polygon([(x,y-u),(x+hh,y-u/2),(x+hh,y+u/2),(x,y+u),(x-hh,y+u/2),(x-hh,y-u/2)],fill=v)
    A=np.array(L); rng=np.random.default_rng(5); yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    def noise():
        o=0
        for s,a in((SC*.9,.42),(SC*.35,.2)):
            z=gaussian_filter(rng.standard_normal((h,w)).astype(np.float32),s); o=o+z/z.std()*a*SC*.6
        return o
    A=map_coordinates(A,[yy+noise(),xx+noise()],order=0,mode="nearest")
    land=gaussian_filter((A>0).astype(np.float32),SC*.3)>.42; best=np.zeros((h,w),np.float32); R=np.zeros((h,w),np.int32)
    for v in np.unique(A):
        if v==0: continue
        ys,xs=np.where(A==v); m=2*SC; sl=(slice(max(0,ys.min()-m),ys.max()+m),slice(max(0,xs.min()-m),xs.max()+m))
        g=gaussian_filter((A[sl]==v).astype(np.float32),SC*.45); b=best[sl]; q=g>b; b[q]=g[q]; R[sl][q]=v
    R[~land]=0
    lut=np.array([SEA,WILD,SNOW]+[COL[n] for n in MAJ]+[CSC]*len(CS),np.uint8); im=lut[R]
    e=np.zeros((h,w),bool); co=np.zeros((h,w),bool)
    for a,b,s in((R[:,1:],R[:,:-1],np.s_[:,1:]),(R[1:],R[:-1],np.s_[1:,:])):
        df=a!=b; sea=(a==0)|(b==0); wild=(a<3)&(b<3); e[s]|=df&~sea&~wild; co[s]|=df&sea
    im[co]=(90,120,140); im[bd(e,iterations=1)]=(25,25,25)
    img=Image.fromarray(im); D=ImageDraw.Draw(img); f=lambda s:ImageFont.truetype("bahnschrift.ttf",s); DS=4
    taken=np.zeros((h//DS+1,w//DS+1),bool)
    for n in sorted(names,key=lambda n:-(R==idx[n]).sum()):
        M=(R==idx[n]); 
        if not M.any(): continue
        if not M[::DS,::DS].any(): continue
        m=biggest(M[::DS,::DS]); I=np.pad(m.cumsum(0).cumsum(1),((1,0),(1,0)))
        t=NAME.get(n,n) if n in MAJ else n; opts=[t]+([t.replace(" ","\n"),t.replace("-","-\n")] if (" " in t or "-" in t) else []); done=False
        for s in ([110,96,84,72,62,54,46,40,34,30,26,22,19] if n in MAJ else []):
            for o in opts:
                bb=D.multiline_textbbox((0,0),o,font=f(s),align="center",spacing=2); tw,th=int((bb[2]-bb[0])/DS)+2,int((bb[3]-bb[1])/DS)+2
                if th>=m.shape[0] or tw>=m.shape[1]: continue
                cov=(I[th:,tw:]-I[:-th,tw:]-I[th:,:-tw]+I[:-th,:-tw])/(tw*th); ys,xs=np.where(cov>=(.97 if s>30 else .9))
                if len(ys)==0: continue
                my,mx=np.argwhere(m).mean(0); j=np.argmin((ys+th/2-my)**2+(xs+tw/2-mx)**2); x,y=(xs[j]+1)*DS-bb[0],(ys[j]+1)*DS-bb[1]; done=True
                c=COL[n]; dark=.3*c[0]+.59*c[1]+.11*c[2]<125; D.multiline_text((x,y),o,font=f(s),fill=(255,255,255) if dark else (20,20,20),align="center",spacing=2); break
            if done: break
        if not done:
            my,mx=np.argwhere(m).mean(0)*DS; s=20 if n in MAJ else 15; D.multiline_text((mx,my),opts[1] if len(opts)>1 and n in MAJ else t,font=f(s),fill=(20,20,20),anchor="mm",align="center",spacing=1,stroke_width=2,stroke_fill=(255,255,255))
    if ci:
        for n in MAJ:
            x,y=ctr(POS[n]); D.regular_polygon((x,y,6),4,rotation=45,fill=(255,255,255),outline=(0,0,0))
    out=Image.new("RGB",(w,h+64),(255,255,255)); out.paste(img,(0,64)); D=ImageDraw.Draw(out); D.text((18,12),title,font=f(36),fill=(20,20,20)); out.save(path)
if __name__=="__main__":
    k=sys.argv[1]
    if k=="game": own,ci=game(); draw(own,"pol_game.png","GAME BORDERS (simulated): up to 14 cities each, borders fully grown to 5 tiles.  White = city-state, light green = unclaimed",ci)
    else: own,ci=hist(); draw(own,"pol_history.png","HISTORICAL HOMELANDS (approximate, 1750s-1890s) on our map.  White = city-state, light green = unclaimed")
    json.dump([[int(p[0]),int(p[1]),n] for p,n in own.items()],open(f"pol_{k}.json","w",encoding="utf-8")); c=collections.Counter(own.values()); print(k,sum(c.values()),c.most_common(45))
