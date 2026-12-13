"""Fine-tune the third encoder block of RuBERT-tiny2 on CPU."""
import copy
import os
import random
from time import perf_counter

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from torch import nn
from transformers import BertModel, AutoTokenizer

from common import items

NAMES = dict(Goods="товар",Transport="авто",Realty="жилье",Services="услуга")
SEED = 42
BATCH = 64
EPOCHS = 2
torch.set_num_threads(4)


def encode(tok, v, ch, cs, j, c, y):
    def ids(text):
        return tok.encode(text,add_special_tokens=False,verbose=False)
    m = ch[c.index][1]
    left = ids(m[:c.start][-65:])[-7:]
    right = ids(m[c.end:][:65])[:7]
    prefix = [tok.cls_token_id]+ids(NAMES[v])+left
    seq = prefix+[tok.mask_token_id]+ids(c.text)[:5]+right+[tok.sep_token_id]
    for k in (c.index-1,c.index+1):
        if 0<=k<len(ch):
            side,text = ch[k]
            seq += ids(("он " if side else "я ")+text[:55])[:7]+[tok.sep_token_id]
    return seq,len(prefix),y


def batch_ids(indices, shuffle=False):
    chunks = [indices[i:i+BATCH] for i in range(0,len(indices),BATCH)]
    if shuffle:
        random.shuffle(chunks)
    return chunks


@torch.no_grad()
def cache(rows, tok, bottom):
    start = perf_counter()
    tokens = [encode(tok,*it) for it in items(rows)]
    order = sorted(range(len(tokens)),key=lambda i:len(tokens[i][0]))
    print("Encoding",len(order),round(perf_counter()-start,1),flush=True)
    result = [None]*len(order)
    for step,idx in enumerate(batch_ids(order)):
        seqs = [torch.tensor(tokens[i][0]) for i in idx]
        x = nn.utils.rnn.pad_sequence(seqs,batch_first=True)
        out = bottom(input_ids=x,attention_mask=(x!=0).long()).last_hidden_state.half()
        for i,h in zip(idx,out):
            seq,pos,y = tokens[i]
            result[i] = (h[:len(seq)].clone(),pos,y)
        if step%100==0:
            print("Cache",step,round(perf_counter()-start,1),flush=True)
    return result


class Head(nn.Module):
    def __init__(self,block):
        super().__init__()
        self.block = copy.deepcopy(block)
        self.classifier = nn.Sequential(nn.Dropout(.15),nn.Linear(624,1))

    def forward(self,rows):
        x,pos,y = zip(*rows)
        h = nn.utils.rnn.pad_sequence(x,batch_first=True).float()
        mask = torch.arange(h.size(1))[None,:]>=torch.tensor([len(t) for t in x])[:,None]
        z = self.block(h,attention_mask=mask[:,None,None,:].float()*-10000.)[0]
        pooled = torch.cat((z[:,0],z[torch.arange(len(x)),list(pos)]),dim=1)
        return self.classifier(pooled).flatten(),torch.tensor(y,dtype=torch.float)


def train(block, inputs):
    torch.manual_seed(SEED)
    random.seed(SEED)
    model = Head(block).train()
    opt = torch.optim.AdamW([{"params":model.block.parameters(),"lr":8e-5},
                             {"params":model.classifier.parameters(),"lr":8e-4}])
    start = perf_counter()
    for epoch in range(EPOCHS):
        order = list(range(len(inputs)))
        random.shuffle(order)
        order.sort(key=lambda i:len(inputs[i][0])//6)
        total = 0.
        for step,idx in enumerate(batch_ids(order,True)):
            logits,y = model([inputs[i] for i in idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logits,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total += loss.item()*len(y)
            if step%150==0:
                print("Train",epoch+1,step,round(perf_counter()-start,1),flush=True)
        print("Epoch",epoch+1,total/len(inputs),flush=True)
    return model.eval()


@torch.no_grad()
def infer(model,inputs):
    for idx in batch_ids(list(range(len(inputs)))):
        yield from model([inputs[i] for i in idx])[0].sigmoid().tolist()
