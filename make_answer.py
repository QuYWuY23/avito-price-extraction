import csv
import json
import numpy as np
from threadpoolctl import threadpool_limits
from catboost import CatBoostClassifier
import ranking as rank
import refine
import model
from context import prepare
from common import ROOT as root, items, read_split, get_data, metrics, VERTICALS

def inputs():
    tr,va,_=get_data()
    test=[(*r,model.extract(r[2])) for r in read_split("test")]
    return tr,va,test


def logistic(tr,rows):
    with threadpool_limits(limits=1):
        model.score(model.fit(tr),rows)
    return np.array([a[-2].score for a in items(rows)])


def cat(path):
    classifier=CatBoostClassifier()
    classifier.load_model(str(path))
    return classifier


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def predict(tr,va,test):
    import rubert as rb
    import boost
    from safetensors.torch import load_file
    weights=root/"weights"
    path=root/"pretrained"
    tok=rb.AutoTokenizer.from_pretrained(path,local_files_only=True)
    bottom=rb.BertModel.from_pretrained(path,local_files_only=True,add_pooling_layer=False,
                                        attn_implementation="eager").eval()
    head=rb.Head(bottom.encoder.layer.pop(-1))
    bottom.config.num_hidden_layers=2
    head.load_state_dict(load_file(weights/"rubert.safetensors"))
    rows=[(i,v,ch,None,cs) for i,v,ch,t,cs in va+test]
    bert=list(rb.infer(head.eval(),rb.cache(rows,tok,bottom)))
    cols=load_json(weights/"columns.json")
    X=np.asarray([[f.get(k,0) for k in cols] for f in (boost.features(*a) for a in items(rows))],dtype=np.float32)
    cb=cat(weights/"catboost.cbm").predict_proba(X,thread_count=3)[:,1]
    lr=logistic(tr,rows)
    z=np.column_stack([lr,cb,bert])
    assert np.isfinite(z).all()
    probs={}
    off=0
    for i,v,ch,t,cs in rows:
        probs[i]=z[off:off+len(cs)]
        off+=len(cs)
    assert len(probs)==len(rows) and off==len(z)
    info=prepare(rows)
    spans,ctx=[refine.apply_model(cat(root/f"weights/{n}.cbm"),rows,probs,info,k)
               for k,n in enumerate(refine.STAGES)]
    matrix=rank.matrix(rows,probs,rank.static(rows,info))[0]
    scores=cat(root/"weights/rank.cbm").predict_proba(matrix,thread_count=3)[:,1]
    strategy=load_json(root/"strategy.json")
    out={}
    off=0
    for i,v,ch,t,cs in rows:
        base=[(c,float(p)-strategy[v]["threshold"],"original") for c,p in zip(cs,probs[i].mean(axis=1))]
        for j,s in enumerate(ctx[i]):
            c,m,k=base[j]
            base[j]=(c,.45*m+.55*(s-.36),k)
        entries=refine.adjust(base,info[i][0],spans[i])
        choices=[(c.text,c.value,float(m),float(scores[off+j]),k) for j,(c,m,k) in enumerate(entries)]
        off+=len(entries)
        out[i]=rank.predict_price(choices,strategy[v])
    assert off==len(scores)
    return out


def main():
    tr,va,test=inputs()
    out=predict(tr,va,test)
    scores=[]
    for category in VERTICALS:
        result=metrics((t,out[i]) for i,v,ch,t,cs in va if v==category)
        print(category,result)
        scores.append(result["f1"])
    print("Macro-F1",np.mean(scores))
    path=root/"answer.csv"
    tmp=path.with_suffix(".csv.tmp")
    with tmp.open("w",encoding="utf-8",newline="") as fp:
        writer=csv.writer(fp,lineterminator="\n")
        writer.writerow(["chat_id","target_price"])
        writer.writerows((r[0],out[r[0]]) for r in test)
    with tmp.open(encoding="utf-8",newline="") as fp:
        reader=csv.reader(fp,strict=True)
        assert next(reader)==["chat_id","target_price"]
        rows=list(reader)
    assert len(rows)==len(set(i for i,p in rows))==len(test)==3349
    for (i,p),(uid,v,ch,_,_) in zip(rows,test,strict=True):
        assert i==uid and p==out[i] and p and p==p.strip()
        assert p=="NONE" or any(not side and p in m for side,m in ch)
    tmp.replace(path)
    print("Test",len(rows),"prices",sum(p!="NONE" for i,p in rows))


if __name__=="__main__":
    main()
