import re
import numpy as np
from context import local
from model import extract

def static(rows,info):
    out={}
    for uid,v,ch,t,cs in rows:
        extra=info[uid][0]
        entries=[(c,"original",[j]) for j,c in enumerate(cs)]+[e[:3] for e in extra]
        sellers=[(i,x.value) for i,(side,msg) in enumerate(ch) if side
                 for x in extract([(False,msg)]) if 0<x.value<1e9]
        features=[]
        for c,kind,idx in entries:
            i=c.index
            left=ch[i][1][:c.start].lower().rstrip()
            right=ch[i][1][c.end:].lower().lstrip()
            prior=[c.value/x for j,x in sellers if j<i]
            later=[c.value/x for j,x in sellers if j>i]
            peers=[x for x in cs if x.index!=i or x.end<=c.start or x.start>=c.end]
            def relative(r):
                return [len(r),min((abs(1-x) for x in r),default=-1),1 in r,
                        sum(.45<x<1 for x in r),sum(1<x<2 for x in r)]
            digits="".join(x for x in c.text if x.isdecimal())
            overlap=[x for x,_,_ in entries if x.index==i and x.start<c.end and x.end>c.start and x!=c]
            f=[*local(v,ch,c,kind).values(),len(digits),len(digits)-len(digits.rstrip("0")),
               len(overlap),any(x.end>c.end for x in overlap),any(x.start<c.start for x in overlap),
               len(idx),len(cs),len(peers),sum(x.value>c.value for x in peers),
               sum(x.value==c.value for x in peers),sum(x.index<i for x in peers),
               sum(x.index==i for x in peers),i/len(ch),*relative(prior),*relative(later),
               prior[-1] if prior else -1,later[0] if later else -1,
               bool(re.search(r"(?:от|до|за|по|дам|есть|бюджет|предлагаю)$",left)),
               bool(re.match(r"[-–—]\s*\d",right)),bool(re.search(r"\d\s*[-–—]$",left)),
               bool(re.match(r"(?:отда|уступ|забер|возьм|продад|готов|договор)",right)),
               bool(re.search(r"(?:уже|другие|раньше|мне предлагали|брал|покупал)",left))]
            features.append((c,kind,idx,f))
        out[uid]=features
    return out


def matrix(rows,probs,data):
    X,y=[],[]
    for uid,v,ch,t,cs in rows:
        z=probs[uid]
        avg=z.mean(axis=1)
        for c,kind,idx,f in data[uid]:
            a=z[idx].max(axis=0) if idx else np.zeros(3)
            other=[j for j in range(len(cs)) if j not in idx]
            rivals=z[other].max(axis=0) if other else np.zeros(3)
            top=max((avg[j] for j in other),default=0)
            X.append([*f,*a,a.mean(),a.std(),a.max(),a.min(),*rivals,*(a-rivals),
                      top,a.mean()-top,sum(avg[j]>.2 for j in other),
                      max((avg[j] for j in other if cs[j].value>c.value),default=0),
                      max((avg[j] for j in other if cs[j].index>c.index),default=0)])
            y.append(int(c.text==t))
    return np.asarray(X,dtype=np.float32),y


def choose(entries,alpha,threshold,shift=0):
    return max(((s[0],(1-alpha)*s[2]+alpha*(s[3]-threshold)+shift,s[1]) for s in entries),
               key=lambda x:(x[1],x[2]),default=("NONE",-2,0))


def decision(entries,rule):
    g,r,h=rule
    gate=choose(entries,g,.32)
    top=choose(entries,r,.32)
    return (top[0] if gate[1]>=h else "NONE"),gate[1],top[0]


def predict_price(entries,rules):
    """Require the original rule to accept a price before applying the tuned rule."""
    if decision(entries,rules["old"])[0]=="NONE":
        return "NONE"
    return decision(entries,rules["selected"])[0]
