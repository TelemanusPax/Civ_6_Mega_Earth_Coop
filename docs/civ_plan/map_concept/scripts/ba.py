import sys,json,collections,civplan as C
new=sys.argv[1]=="after"
if new:
    import newmap; newmap.install()
import cities as S
from PIL import Image, ImageDraw, ImageFont
import draw
NM=[("Africa","AFRICA"),("Asia","ASIA"),("Europe","EUROPE"),("N. America","NORTH_AMERICA"),("S. America","SOUTH_AMERICA"),("Oceania","OCEANIA"),("Antarctica","ANTARCTICA")]
land=[p for p in C.terrain if not C.water(p)]; use=[p for p in land if C.land_ok(p)]
c=collections.Counter((C.cont[p] or"").replace("CONTINENT_","") for p in land)
print(sys.argv[1],len(land),len(use),dict(c),"other",len(land)-sum(c[k] for _,k in NM))
tag=("AFTER (concept)" if new else "BEFORE (current)")
head=f"{tag}: {C.W} x {C.H} = {C.W*C.H:,} tiles   |   {len(land):,} land tiles, {len(use):,} usable (no mountains or snow)"
sub="Land tiles:  "+"    ".join(f"{n} {c[k]:,}" for n,k in NM)
def finish(path,out):
    im=Image.open(path); o=Image.new("RGB",(im.width,im.height+84),(12,14,18)); o.paste(im,(0,84)); d=ImageDraw.Draw(o)
    d.text((14,8),head,fill=(255,255,255),font=ImageFont.truetype("arialbd.ttf",30)); d.text((14,48),sub,fill=(210,220,230),font=ImageFont.truetype("arial.ttf",25)); o.save(out)
draw.draw([],f"_{sys.argv[1]}.png",scale=11,territory=False); finish(f"_{sys.argv[1]}.png",f"map_{sys.argv[1]}.png")
src=open('drawcities.py',encoding='utf-8').read()
a=src.index('b={k:'); e=src.index('names=list(b)'); a2=src.index('S.OCEAN_FROM_START.clear()'); a3=src.index('PAL=['); r=src.index('render("city_map.png"')
b={k:tuple(v) for k,v in json.load(open("s9.json" if new else "s8.json")).items()}
ns={}; exec(src[:a]+f'b={b!r}\n'+src[e:a2]+src[a3:r],ns); t=ns['t']; full=sum(x['cities']==8 for x in t.values())
ns['render'](f"civs_{sys.argv[1]}.png",11,(0,0,C.W-1,C.H-1),f"{tag}: 35 civs, {full} fit all 8 cities, {len(land):,} land tiles")
