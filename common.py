import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from model import extract

ROOT = Path(__file__).resolve().parent
VERTICALS = ("Goods", "Transport", "Realty", "Services")
SIZES = {"train": 19876, "val": 3621, "test": 3349}

def read_split(name):
    with (ROOT / "data" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = ["chat_id", "vertical", "payload"]
        if name != "test":
            fields.append("target")
        if sorted(reader.fieldnames) != sorted(fields):
            raise ValueError(f"{name}: unexpected header")
        for i, row in enumerate(reader, 2):
            if None in row or not all(v and v.strip() for v in row.values()):
                raise ValueError(f"{name}: invalid record {i}")
            chat = json.loads(row["payload"])
            if row["vertical"] not in VERTICALS or not isinstance(chat, list) or not all(
                isinstance(m, dict) and isinstance(m.get("side"), bool)
                and isinstance(m.get("text"), str) for m in chat
            ):
                raise ValueError(f"{name}: invalid chat {i}")
            yield (row["chat_id"], row["vertical"],
                   tuple((m["side"], m["text"]) for m in chat), row.get("target"))


def load():
    tr,va = (list(read_split(s)) for s in ("train","val"))
    assert len(tr)==SIZES["train"] and len(va)==SIZES["val"]
    assert len({r[0] for r in va}) == len(va)
    heldout = {r[2] for r in va}
    groups = defaultdict(list)
    for r in tr:
        if r[2] not in heldout:
            groups[r[2]].append(r)
    train = [group[0] for group in groups.values() if len({r[3] for r in group})==1]
    return [[(*r,extract(r[2])) for r in rows] for rows in (train,va)]


def metrics(pairs):
    p = t = c = extra = miss = wrong = 0
    for target,pred in pairs:
        p += pred!="NONE"
        t += target!="NONE"
        c += target==pred!="NONE"
        extra += target=="NONE" and pred!="NONE"
        miss += pred=="NONE" and target!="NONE"
        wrong += pred!=target and "NONE" not in (pred,target)
    return dict(P=p,T=t,C=c,extra=extra,miss=miss,wrong=wrong,
                precision=c/p if p else 0,recall=c/t if t else 0,f1=2*c/(p+t) if p+t else 0)


def items(rows):
    for _,v,ch,t,cs in rows:
        for j,c in enumerate(cs):
            yield v,ch,cs,j,c,int(t==c.text)


def assign(rows, scores):
    for (_,_,_,_,c,_),p in zip(items(rows),scores,strict=True):
        c.score = float(p)


def get_data():
    tr,va = load()
    assert len(tr)==len({r[0] for r in tr})==len({r[2] for r in tr})==19860
    folds = np.full(len(tr),-1)
    labels = [v+str(t!="NONE") for _,v,_,t,_ in tr]
    for k,(_,test) in enumerate(StratifiedKFold(3,shuffle=True,random_state=42).split(tr,labels)):
        folds[test]=k
    assert set(folds)=={0,1,2}
    return tr,va,folds
