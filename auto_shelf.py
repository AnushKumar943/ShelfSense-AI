"""Conservative automatic estimates for visible shelf facings."""
import math
from statistics import median
from collections import Counter

def analyze(detections, shelf):
    def center(d):
        a,b,c,e=d['box']; return ((a+c)/2,(b+e)/2)
    def width(d): return d['box'][2]-d['box'][0]
    def height(d): return d['box'][3]-d['box'][1]
    def overlap(a,b):
        x,y,z,t=a; u,v,w,q=b
        return max(0,min(z,w)-max(x,u))*max(0,min(t,q)-max(y,v))/max(1,(z-x)*(t-y))
    products=[d for d in detections if width(d)>0 and height(d)>0]
    occupied=products.copy()
    for d in sorted(shelf,key=lambda d:-d['confidence']):
        if d['name'] in ('occupied_product','occupied product','product') and width(d)>0 and height(d)>0 and not any(overlap(d['box'],p['box'])>.4 or overlap(p['box'],d['box'])>.4 for p in occupied):
            occupied.append(dict(d,name='Unknown'))
    rows=[]
    for d in sorted(occupied,key=lambda d:center(d)[1]):
        candidates=[r for r in rows if abs(center(d)[1]-median(center(p)[1] for p in r))<.45*median(height(p) for p in r)]
        if candidates: min(candidates,key=lambda r:abs(center(d)[1]-median(center(p)[1] for p in r))).append(d)
        else: rows.append([d])
    gaps=[]
    def add(box,qty,name,source):
        if qty<1 or any(overlap(box,p['box'])>.25 for p in occupied): return
        if any(overlap(box,g['box'])>.3 or overlap(g['box'],box)>.3 for g in gaps): return
        gaps.append(dict(box=list(map(int,box)),quantity=qty,name=name,source=source))
    for r in rows:
        r.sort(key=lambda d:center(d)[0]); pitch=median(width(p) for p in r)*1.12
        if pitch<=0: continue
        for a,b in zip(r,r[1:]):
            x=a['box'][2]; z=b['box'][0]; y=max(a['box'][1],b['box'][1]); t=min(a['box'][3],b['box'][3]); q=math.floor((z-x)/pitch+.15)
            if t>y and z-x>=.85*pitch:
                add([x,y,z,t],max(1,q),a['name'] if a['name']==b['name'] else 'Unknown','spacing')
    unresolved=0
    for d in sorted(shelf,key=lambda d:-d['confidence']):
        if d['name'] not in ('empty_space','empty space','empty','missing'): continue
        x,y,z,t=d['box']; cx,cy=center(d)
        if z<=x or t<=y: continue
        near=[p for p in occupied if abs(center(p)[1]-cy)<.55*height(p)]
        if not near:
            unresolved+=1; continue
        pitch=median(width(p) for p in near)*1.12
        left=[p for p in near if center(p)[0]<cx]; right=[p for p in near if center(p)[0]>cx]
        neighbors=([max(left,key=lambda p:center(p)[0])] if left else [])+([min(right,key=lambda p:center(p)[0])] if right else [])
        names={p['name'] for p in neighbors}; name=next(iter(names)) if len(names)==1 else 'Unknown'
        add([x,y,z,t],max(1,round((z-x)/pitch)),name,'shelf model')
    counts=Counter(p['name'] for p in occupied); missing=Counter()
    for g in gaps: missing[g['name']]+=g['quantity']
    total=sum(counts.values()); shortage=sum(missing.values()); capacity=total+shortage
    return dict(automatic=True,estimated=True,empty_spaces=len(gaps),occupied_positions=total,total_positions=capacity,availability=round(100*total/capacity,1) if capacity else None,shortage=shortage,unresolved=unresolved,gaps=gaps,replenishment=[dict(name=n,visible=counts[n],capacity=counts[n]+missing[n],shortage=missing[n]) for n in sorted(counts.keys()|missing.keys())])
