import sys, math, collections
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..", "server"))
import feats
KEEP=("residential","tertiary","secondary","unclassified","living_street","primary")
def graph(roads):
    deg=collections.Counter(); turn=[]; L=[]; mids=[]
    for cls,r in roads:
        if cls not in KEEP or len(r)<2: continue
        a=tuple(np.round(r[0])); b=tuple(np.round(r[-1])); deg[a]+=1; deg[b]+=1
        e=np.diff(r,axis=0); l=np.hypot(*e.T); ok=l>1
        h=np.arctan2(e[ok,1],e[ok,0]); t=np.abs((np.diff(h)+np.pi)%(2*np.pi)-np.pi)
        turn.append(np.degrees(t[t>math.radians(2)]).sum()); L.append(l.sum()); mids.append(r.mean(0))
    return deg, np.array(turn), np.array(L), np.array(mids)
def local(deg, turn, L, mids, c, R):
    m=np.hypot(*(mids-c).T)<R
    tk=turn[m].sum()/max(L[m].sum()/1000,0.05)
    nd=[(p,n) for p,n in deg.items() if np.hypot(p[0]-c[0],p[1]-c[1])<R]
    j=[n for _,n in nd if n>=3]; d1=sum(1 for _,n in nd if n==1)
    return tk, (sum(1 for n in j if n>=4)/max(len(j),1)), d1/max(len(j),1)
if __name__=="__main__":
  for n in sys.argv[1:]:
    lat0,lon0,houses,roads=feats.load(n)
    g=graph(roads); 
    vals=[local(*g,np.array(c),300) for c in [(0,0),(200,200),(-200,-200),(200,-200),(-200,200)]]
    v=np.median(np.array(vals),0)
    print(f"{n:22s} turn deg/km {v[0]:5.0f}  4way {v[1]:.2f}  deadend/junction {v[2]:.2f}")
