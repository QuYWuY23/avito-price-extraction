import numpy as np
from catboost import CatBoostClassifier
from context import features

STAGES=("spans","context")


def train(rows,probs,data,stage):
    x,y=[],[]
    for uid,v,ch,t,cs in rows:
        for entry in data[uid][stage]:
            x.append(features(entry,cs,probs[uid]))
            y.append(int(entry[0].text==t))
    model=CatBoostClassifier(iterations=200 if stage else 155,depth=5 if stage else 4,
                             learning_rate=.055,l2_leaf_reg=4,random_seed=42,
                             allow_writing_files=False,verbose=False,thread_count=4)
    model.fit(np.asarray(x,dtype=np.float32),y)
    return model


def apply_model(model,rows,probs,data,stage):
    x=[features(entry,cs,probs[uid]) for uid,v,ch,t,cs in rows for entry in data[uid][stage]]
    p=model.predict_proba(np.asarray(x,dtype=np.float32),thread_count=4)[:,1]
    out={}
    offset=0
    for uid,*_ in rows:
        size=len(data[uid][stage])
        out[uid]=p[offset:offset+size]
        offset+=size
    assert offset==len(p)
    return out


def adjust(entries,new,pnew):
    adjusted=entries.copy()
    for (c,kind,overlap,_),p in zip(new,pnew,strict=True):
        margin=p-.40
        # A confident extension replaces its abbreviated version at the same location.
        if p>=.55 and overlap:
            margin=max(margin,max(entries[j][1] for j in overlap)+1e-6)
        adjusted.append((c,margin,kind))
    return adjusted
