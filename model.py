import re
from dataclasses import dataclass
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

NUMBER = r"(?:\d{1,3}(?:[ \u00a0\u202f.,]\d{3})+(?!\d)|\d+)(?:[.,]\d+)?"
SCALE = r"(?:тысяч(?:а|и|у)?|тыс|миллион(?:а|ов)?|млн|лям(?:а|ов)?|косар(?:ей|я|ь)|[кk]|т\.?\s?р\.?|т)(?![а-яa-zё])"
MONEY = r"(?:₽|€|\$|(?:рублей|рубля|рубль|руб|р)(?![а-яёa-z]))"
PRICE = re.compile(rf"(?P<num>{NUMBER})(?:\s*(?P<scale>{SCALE}))?(?:\s*(?P<currency>{MONEY}))?", re.I)


@dataclass
class Candidate:
    text: str
    value: float
    index: int
    start: int
    end: int
    scale: str
    currency: bool
    score: float = 0.


def extract(chat):
    out = []
    for i, (side, msg) in enumerate(chat):
        if side:
            continue
        for m in PRICE.finditer(msg):
            number = "".join(m["num"].split()).replace(",", ".")
            parts = number.split(".")
            if len(parts) > 1 and len(parts[-1]) <= 2:
                number = "".join(parts[:-1]) + "." + parts[-1]
            else:
                number = "".join(parts)
            scale = (m["scale"] or "").lower()
            factor = 1_000_000 if scale.startswith(("м", "л")) else 1000 if scale else 1
            out.append(Candidate(m[0], float(number)*factor, i, m.start(), m.end(),
                                 scale, bool(m["currency"])))
    return out


def clean(text):
    return re.sub(r"\d+", "#", " ".join(text.lower().replace("ё","е").split()))


def features(v, chat, candidates, j):
    c = candidates[j]
    i = c.index
    msg = chat[i][1]
    left, right = clean(msg[:c.start]), clean(msg[c.end:])
    digits = "".join(x for x in c.text if x.isdecimal())
    shape = clean(c.text)
    flags = [
        v, "shape="+shape, "length="+str(len(digits)), "scale="+c.scale,
        "money="+str(c.currency), "round="+str(min(4,len(digits)-len(digits.rstrip("0")))),
        "first="+str(j==0), "last="+str(j==len(candidates)-1),
        "max="+str(c.value==max(x.value for x in candidates)),
        "count="+str(min(len(candidates),5)), "pos="+str(min(i,5)),
        "alone="+str(not (left+right).strip("?!., ")), "question="+str("?" in msg),
        "other="+str(sum(x.index==i for x in candidates)>1),
        "prior="+str(any(side and c.text in t for side,t in chat[:i])),
    ]
    for prefix, text in (("l",left[-26:]),("r",right[:26])):
        for n in (1,2,3,4,5,7,10):
            flags.append(prefix+str(n)+"="+(text[-n:] if prefix=="l" else text[:n]))
    f = {x: 1. for x in flags}
    f.update({v+"_"+x: .6 for x in flags})
    for delta in (-1,0,1):
        if not 0 <= i+delta < len(chat):
            continue
        side,text = chat[i+delta]
        text = left[-70:]+" @ "+right[:70] if not delta else clean(text)[:90]
        prefix = str(delta)+str(int(side))+"="
        for word in re.findall(r"[а-яa-z]+|[#?!₽]", text):
            f[prefix+word] = .8
        for n in (3,4):
            for k in range(len(text)-n+1):
                f[prefix+"~"+text[k:k+n]] = .24 if delta else .35
    return f


def fit(rows):
    X = (features(v,chat,cs,j) for _,v,chat,_,cs in rows for j in range(len(cs)))
    y = [c.text == t for _,_,_,t,cs in rows for c in cs]
    clf = make_pipeline(DictVectorizer(sort=False),
                        LogisticRegression(C=2,solver="liblinear",random_state=42,max_iter=200))
    return clf.fit(X,y)


def score(clf, rows):
    for start in range(0,len(rows),256):
        batch = rows[start:start+256]
        pairs = [(c,features(v,ch,cs,j)) for _,v,ch,_,cs in batch for j,c in enumerate(cs)]
        if pairs:
            for (c,_),p in zip(pairs,clf.predict_proba([f for _,f in pairs])[:,1]):
                c.score = float(p)
