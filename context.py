import re
import math
import numpy as np
from boost import RX
from spans import NOISE, OFFER, variants
from model import extract

MARKERS = {
    "external":r"мне (?:уже )?(?:предлаг|дела|посчита|сдела)|у других|дешевле|уже (?:куп|наш|заказ|сдел)|брал|покупал|платил|отдал|обошл|уже за|в другом|заказывал|в прошл",
    "willing":r"устрои|устраива|край|пойдет|давайте|рассчитыва|могу|готов|предлож|соглас|рассмотр|можно|предлага|потян|хотел|подойдет|даю|реально|получится",
    "my":r"\b(?:мне|меня|мой|у нас|мы|я|нам|наш|моя)\b",
    "quote":r"за сколько|сколько|какая цена|посчита|рассчита|расчет|стоить|обойдется|по стоимости|цену|почем",
    "ask_budget":r"какой бюджет|бюджет|рассчитыва|предложите|на какую|сколько (?:да|готов|хот|мож)|ваша цена",
    "bargain":r"дорого|дешевле|скид|торг|уступ|цена оконч|скин|край|хотя бы|договор|меньше|миним|максим|предел",
    "order":r"сдела|выполн|заказ|запла|опла|платить|предопл|готов|давайте|работ|забер|сможете",
    "reject":r"дорог|дешев|мало|за такие|не буду|не смогу|не готов|не интересно|не сдела|низк|нет\b|невозмож",
}
LEX = {**RX,**{k:re.compile(v) for k,v in MARKERS.items()}}
MEASURE = re.compile(r"^\s*(?:[:/хx×%]|(?:ч|мин|час\w*|шт\w*|метр\w*|кг|мм|см|км|м2|кв|м²|дн\w*|сут\w*|год\w*|лет|дня|чел\w*|мест\w*|эт\w*|комн\w*|тонн\w*)\b)")


def long_service(row):
    return row[1]=="Services" and sum(not s for s,_ in row[2])>=4


def texts(chat):
    return [NOISE.sub(" ",m.lower().replace("ё","е")) for _,m in chat]


def local(v,ch,c,kind):
    msg = ch[c.index][1].lower().replace("ё","е")
    l,r = msg[:c.start].rstrip(),msg[c.end:].lstrip()
    before = ch[c.index-1][1].lower() if c.index else ""
    after = ch[c.index+1][1].lower() if c.index+1<len(ch) else ""
    f = dict(length=len(msg),span=len(c.text),left=len(l),right=len(r),value=math.log1p(c.value),
             alone=not (l+r).strip(" .?!,"),question="?" in msg,starts_q=r.startswith("?"),
             hasunit=c.currency,scale=bool(c.scale),space=" " in c.text,other=bool(re.search(r"\d",l+r)),
             by_za=bool(re.search(r"\bза$",l)),by_do=bool(re.search(r"\bдо$",l)),
             unit_after=bool(MEASURE.search(r)),punct=bool(re.search(r"[.,]$",c.text)),
             prev_num=bool(re.search(r"\d",before)),next_num=bool(re.search(r"\d",after)),
             offer=bool(OFFER.search(l) or OFFER.search(r)),messages=len(ch),pos=c.index,
             tail=len(ch)-1-c.index,escaped=any(a.start()<c.end and a.end()>c.start for a in NOISE.finditer(msg)))
    for k in ("suffix","words","group","compound","inverse","dot","rate"):
        f[k] = kind==k
    for k in ("Goods","Transport","Realty","Services"):
        f[k]=v==k
    for k in ("мл","м","тыщ","тыс","руб","тр","миллион","лям","тысяч"):
        f["ends"+k]=c.text.lower().rstrip(".").endswith(k)
    for name,text in (("l",l[-45:]),("r",r[:45]),("previous",before[-140:]),("next",after[:140])):
        for key,rx in LEX.items():
            f[name+"_"+key] = bool(rx.search(text))
    return f


def history(ch,cs,c,clean):
    i = c.index
    before = [j for j in range(i) if ch[j][0]]
    after = [j for j in range(i+1,len(ch)) if ch[j][0]]
    b = [j for j in range(i) if not ch[j][0]]
    prior = [x for x in cs if x.index<i]
    later = [x for x in cs if x.index>i]
    f = dict(relative=i/len(ch),buyer_turn=len(b)+1,seller_turns=len(before),
             prior_n=len(prior),later_n=len(later),prior_repeat=sum(x.value==c.value for x in prior),
             repeated_later=sum(x.value==c.value for x in later),last_number=not later,
             higher_than_prior=sum(x.value<c.value for x in prior),
             last_turn_gap=i-b[-1] if b else 0,at_end=i>=len(ch)-2)
    # A distant message that explicitly discusses money can be more useful than "OK".
    relevant = [j for j in before if any(LEX[k].search(clean[j]) for k in
                                       ("rub","bargain","cost","ask_budget")) or re.search(r"\d",clean[j])]
    groups = {"seller":before[-3:],"earlier":before[:-3],"following":after[:3],
              "earlier_buyer":b,"topic":relevant[-1:]}
    for name,ids in groups.items():
        zone = " ".join(clean[j] for j in ids)
        for key in ("rub","bargain","reject","willing","ask_budget","quote","cost","amount","quantity","external","yes","budget"):
            f[name+"_"+key] = bool(LEX[key].search(zone))
    for key in ("ask_budget","bargain","rub","amount"):
        f["gap_"+key] = next((i-j for j in reversed(before) if LEX[key].search(clean[j])),999)
    for name,ids in [("prior",before),("post",after[:3])]:
        amounts=[]
        for j in ids:
            for other in extract([(False,clean[j])]):
                if 0 < other.value <= 1e9:
                    amounts.append((other.value,j))
        ratios = [c.value/x for x,j in amounts]
        f[name+"_count"]=len(ratios)
        f[name+"_match"]=1 in ratios
        f[name+"_discount"]=any(.45<=x<1 for x in ratios)
        f[name+"_similar"]=any(.5<x<1.6 for x in ratios)
        f[name+"_last"]=ratios[-1] if ratios else -1
        f[name+"_gap"]=abs(i-amounts[-1][1]) if amounts else 999
    return f


def prepare(rows):
    data = {}
    for row in rows:
        uid,v,ch,t,cs=row
        extra=variants(ch,cs,v)
        new=[]
        for c,kind in extra:
            overlap=[j for j,x in enumerate(cs) if x.index==c.index and x.end>c.start and x.start<c.end]
            f=local(v,ch,c,kind)
            f["overlap"]=len(overlap)
            f["longer"]=any(len(c.text)>len(cs[j].text) for j in overlap)
            f["shorter"]=any(len(c.text)<len(cs[j].text) for j in overlap)
            new.append((c,kind,overlap,f))
        long=[]
        if long_service(row) and cs:
            clean=texts(ch)
            for j,c in enumerate(cs):
                f=local(v,ch,c,"original")
                f.update(history(ch,cs,c,clean))
                long.append((c,"original",[j],f))
        data[uid] = (new,long)
    return data


def features(entry,cs,scores):
    c,kind,overlap,base=entry
    own = scores[overlap].max(axis=0) if overlap else np.zeros(3)
    others = [(x,s.mean()) for j,(x,s) in enumerate(zip(cs,scores)) if j not in overlap]
    rival = max((p for x,p in others),default=0.)
    return [*base.values(),*own,own.mean(),own.min(),own.max(),len(cs),rival,own.mean()-rival,
            max((p for x,p in others if x.index<c.index),default=0.),
            max((p for x,p in others if x.index>c.index),default=0.),
            sum(p>.2 for x,p in others),sum(x.index==c.index for x,p in others)]
