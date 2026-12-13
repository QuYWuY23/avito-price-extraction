import re
import math
from catboost import CatBoostClassifier
from sklearn.feature_extraction import DictVectorizer
from collections import Counter

from common import items, assign
from model import clean
from markers import PATTERNS

LEXICON = {
    "offer":r"забер|возьм|купл|готов|предл|могу|беру|забрат|согла|устро|договор|рассмотр",
    "ask":r"уступ|отда|отдашь|прода|отпуст|отдат|отдад|интерес|отдаете",
    "budget":r"бюдж|потолок|макс|рассчит|на руках|располага|улож|финанс|тяну|предел",
    "cost":r"стоим|скольк|почем|цен|прайс|стоит|расцен|расчет|посчита|обойд|смет",
    "deal":r"торг|скид|скин|дешев|сниз|подвин|миним|уступ|последн|крайн|дорог",
    "delivery":r"достав|транспортн|отправ|самовывоз|сдэк|авито|пересыл|привез",
    "exchange":r"обмен|меняю|доплат|добав|разниц|плюс|доплач|бартер",
    "time":r"час|минут|год|дн[яе]|день|месяц|срок|сут|завтра|сегодня|недел|вечер|утр[ао]",
    "service":r"услуг|работ|заказ|ремонт|сдела|материал|монтаж|объем|установ|аренд|оплат",
    "units":r"штук|человек|штк?|метр|квадрат|площад|этаж|размер|длин|ширин|колич|высот|вес|тонн",
    "address":r"улиц|адрес|дом|подъезд|корпус|телефон|номер|звон|ватсап",
    "no":r"\bнет\b|мало|низк|не отдам|без торга|не прода|не готов|не смогу|не устра|отказ|не интерес",
    "yes":r"забирай|соглас|догов|подход|устроит|хорошо|можно|давайте|приезж",
    "rub":r"руб|₽|тысяч|млн|миллион|налич|денег|оплат|тыс",
    "limit":r"\bдо\b|не больше|не выше|не более|в районе|не дороже|хотя бы|примерно",
    "question":r"\?",
    "neg":r"\bне\b|дорог|отказ|слишком|невыгод",
    "quantity":r"\d\s*(?:[хx*×]|шт|см|мм|м2|км|кг|час|чел|дн|лет|год|сут|мин|эт|м²)",
    "date":r"\d[:./]\d{1,2}\b|\d\s*[-–]\s*\d",
    "amount":r"\d",
}
RX = {k:re.compile(v) for k,v in LEXICON.items()}


def features(v,ch,cs,j,c,y):
    i = c.index
    msg = ch[i][1].lower().replace("ё","е")
    l,r = msg[:c.start].rstrip(),msg[c.end:].lstrip()
    b = [m for side,m in ch[:i] if not side]
    s = [m for side,m in ch[:i] if side]
    nxt = next((m for side,m in ch[i+1:] if side),"")
    local = [x for x in cs if x.index==i]
    values = [x.value for x in cs]
    ds = "".join(x for x in c.text if x.isdecimal())
    f = dict(n=len(cs),j=j,last=len(cs)-j-1,n_msg=len(local),messages=len(ch),pos=i,
             buyer=len(b),seller=len(s),length=len(msg),left=len(l),right=len(r),
             first=j==0,final=j==len(cs)-1,chars=len(c.text),digits=len(ds),
             log=math.log1p(c.value),zeros=len(ds)-len(ds.rstrip("0")),
             maximum=c.value==max(values),larger=sum(x>c.value for x in values),
             ratio=c.value/max(1,max(values)),local_max=c.value==max(x.value for x in local),
             repeated=values.count(c.value),scale=bool(c.scale),currency=c.currency,
             decimal="." in c.text or "," in c.text,
             prev_seller=any(c.text in m for m in s),next_seller=c.text in nxt,
             alone=not (l+r).strip(" .?!,"),year=1900<=c.value<=2030,
             after_buyer=i>0 and not ch[i-1][0],after_seller=i>0 and ch[i-1][0],
             before_digit=bool(re.search(r"\d",l)),after_digit=bool(re.search(r"\d",r)))
    f["v="+v] = 1
    f["unit="+clean(c.text)] = 1
    for k,p in PATTERNS.items():
        f["msg_"+k]=bool(p.search(msg))
    for key,text in [("l",l[-43:]),("r",r[:43]),("prev",s[-1] if s else ""),
                     ("next",nxt),("buyer",b[-1] if b else ""),
                     ("history"," ".join(b[-4:])[-320:])]:
        text = text.lower().replace("ё","е")
        for word,rx in RX.items():
            f[key+word] = bool(rx.search(text))
    for prefix,t in [("before",l),("after",r)]:
        words = re.findall(r"[а-яa-z]+|[#?!₽:–-]",clean(t))
        if words:
            word = words[-1] if prefix=="before" else words[0]
            f["word_"+prefix+"="+word[:6]]=1
    return f


def fit(rows):
    feats,labels = [],[]
    for sample in items(rows):
        feats.append(features(*sample))
        labels.append(sample[-1])
    counts = Counter(k for f in feats for k in f)
    def filtered():
        for f in feats:
            yield {k:v for k,v in f.items() if counts[k]>=35}
    vec = DictVectorizer(sparse=False)
    X = vec.fit_transform(filtered())
    clf = CatBoostClassifier(iterations=500,learning_rate=.075,depth=6,l2_leaf_reg=4,
                             random_seed=42,thread_count=3,allow_writing_files=False,verbose=100)
    clf.fit(X,labels)
    return clf,vec


def score(pair,rows):
    clf,vec = pair
    X = vec.transform(features(*s) for s in items(rows))
    assign(rows,clf.predict_proba(X,thread_count=3)[:,1])
