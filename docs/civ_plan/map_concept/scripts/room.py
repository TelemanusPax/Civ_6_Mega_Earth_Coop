import sys,json,civplan as C
if sys.argv[1]=="new":
    import newmap; newmap.install()
import cities as S
b={k:tuple(v) for k,v in json.load(open("s9.json" if sys.argv[1]=="new" else "s8.json")).items()}
c,o=S.simulate(b,14); n={k:len(v) for k,v in c.items()}
print(sys.argv[1],"up to 14 cities: total",sum(n.values()),"fewest",sorted((v,k) for k,v in n.items())[:10])
