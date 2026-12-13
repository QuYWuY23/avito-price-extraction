"""Extract alternative price spans from buyer messages."""
import re
from model import Candidate

MIL = r"(?:миллион(?:а|ов)?|милион|мильон|млн|мил|мл|лям(?:а|ов|он)?|м)"
TH = r"(?:тысяч(?:у|а|и)?|тысч|тыс|тыщ[ауи]?|тис|тсч|тиш|т\.?\s?р|[ктk])"
CUR = r"(?:рублей|рубля|рубль|руб|рэ|р|₽|€|\$|доллар(?:ов|а)?)"
RATE = r"(?:(?:в|за)\s+(?:месяц|сутки|час|квадрат|куб)|/\s*(?:мес(?:яц)?|час|сутки)|\+\s*(?:ку|коммуналк[ау]|счетчики))"
END = r"(?![а-яa-zё])"
NUM = r"(?:\d+(?:[ \u00a0\u202f'’.,]\d{3})+(?!\d)|\d+)(?:[.,]\d+)?"
UNIT = rf"(?:(?:{MIL}|{TH}){END}\.?(?:\s*{CUR}{END}\.?)?|{CUR}{END}\.?)"
SUFFIX = re.compile(rf"(?P<n>{NUM})(?:\s*\.?\s*(?P<u>{UNIT}))?(?:\s*(?P<r>{RATE}){END})?")
COMPOUND = re.compile(rf"(?<!\w)(?:(?P<n>\d+)\s*)?(?P<m>{MIL}){END}\.?\s*(?P<k>\d{{1,3}})(?!\d)(?:\s*{TH}{END})?(?:\s*{CUR}{END})?")
INVERSE = re.compile(r"(?<!\w)тысяч(?:и)?\s+(?:за\s+)?(?P<n>\d+)(?!\d)")
WORDS = dict(одну=1,одна=1,две=2,полтора=1.5,полторы=1.5,полтинник=50,сотку=100,десятку=10,
             пятерку=5,полмиллиона=500000,лимон=1000000,трехсот=300)
for step,names in [(1,"один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать"),
                   (10,"десять двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто"),
                   (100,"сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот")]:
    WORDS.update({w:i*step for i,w in enumerate(names.split(),1)})
TERM = "(?:"+"|".join(WORDS)+rf"|{MIL}|{TH})"
SPELLED = re.compile(rf"(?<!\w){TERM}\b(?:\s+{TERM}\b){{0,5}}(?:\s+{CUR}{END})?")
OFFER = re.compile(r"за\s*$|предлож|макс|бюджет|отдад|уступ|дам\b|готов|забер|возьм|продад|соглас|предлага|на руках|куплю|договор|рассмотр|край")
NOISE = re.compile(r"<[^<>\n]{1,90}>|(?:\\u[0-9a-f]{4})+|https?://\S+",re.I)


def parse_words(w):
    value = current = 0
    scale = ""
    for token in w.split():
        if token in WORDS:
            current += WORDS[token]
        elif re.fullmatch(MIL,token):
            value += (current or 1)*1e6
            current,scale = 0,"million"
        elif re.fullmatch(TH,token):
            value += (current or 1)*1000
            current,scale = 0,"thousand"
    if scale=="million" and 0<current<1000:
        current *= 1000
    return value+current,scale


def variants(chat,old,vertical):
    seen = {(c.index,c.start,c.end) for c in old}
    extra = []
    for i,(side,msg) in enumerate(chat):
        if side:
            continue
        text = msg.lower().replace("ё","е")
        if len(text)!=len(msg):
            continue
        blocked = [m.span() for m in NOISE.finditer(text)]
        def add(a,b,value,scale,kind):
            key = (i,a,b)
            if key in seen or any(x<b and a<y for x,y in blocked):
                return
            raw = msg[a:b]
            if raw!=raw.strip() or not raw or len(raw)>75:
                return
            seen.add(key)
            extra.append((Candidate(raw,float(value),i,a,b,scale,bool(re.search(CUR+r"$",text[a:b]))),kind))
        for m in SUFFIX.finditer(text):
            a,b = m.span()
            u = (m["u"] or "").rstrip(".")
            if u=="м" and vertical not in ("Transport","Realty"):
                continue
            parts = re.sub(r"[\s'’]","",m["n"]).replace(",",".").split(".")
            num = float("".join(parts[:-1])+"."+parts[-1] if len(parts)>1 and len(parts[-1])<=2
                        else "".join(parts))
            factor = 1e6 if re.match(MIL,u) else 1000 if re.match(TH,u) else 1
            kind = "rate" if m["r"] else "suffix" if u else "group"
            if text[b-1]==".":
                add(a,b-1,num*factor,u,kind)
                if not re.search(r"(?:тр|тысяч|рублей|₽)\.$",text[a:b]):
                    add(a,b,num*factor,u,"dot")
            else:
                add(a,b,num*factor,u,kind)
        for m in COMPOUND.finditer(text):
            if not m["n"] and (m["m"] in ("м","мл","мил","млн") or
                               re.search(r"\d\s*$",text[:m.start("m")])):
                continue
            if m["m"]=="м" and vertical not in ("Transport","Realty"):
                continue
            add(m.start(),m.end(),int(m["n"] or 1)*1e6+int(m["k"])*1e3,
                "million","compound")
        for m in INVERSE.finditer(text):
            if not re.search(r"\d\s*$",text[:m.start()]):
                add(*m.span(),int(m["n"])*1000,"thousand","inverse")
        for m in SPELLED.finditer(text):
            w = m[0]
            if len(w)<=2 or re.search(r"\d[. ]*$",text[:m.start()]) or re.match(r"\s*\d",text[m.end():]):
                continue
            if w.split()[0] in ("м","т","к","k","мл","мил","тр"):
                continue
            value,scale = parse_words(w)
            if not value:
                continue
            if value<50 and not scale and " " not in w and len(text)>12 and not OFFER.search(
                    text[max(0,m.start()-26):m.start()]+" "+text[m.end():m.end()+26]):
                continue
            add(*m.span(),value,scale,"words")
    return extra
