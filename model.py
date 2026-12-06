import csv, re
from pathlib import Path
import torch
from torch import nn
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]
def tokenize(text): return re.findall(r"[\w\u0B80-\u0BFF]+|[^\w\s]", text.lower(), flags=re.UNICODE)
def build_vocab(sentences):
    vocab = {token:i for i,token in enumerate(SPECIALS)}
    for word in sorted({w for s in sentences for w in tokenize(s)}):
        if word not in vocab: vocab[word] = len(vocab)
    return vocab
class Seq2Seq(nn.Module):
    """GRU encoder-decoder; encoder state initializes decoder."""
    def __init__(self, source_size, target_size, embedding_size=96, hidden_size=128):
        super().__init__()
        self.source_embedding=nn.Embedding(source_size,embedding_size,padding_idx=0)
        self.target_embedding=nn.Embedding(target_size,embedding_size,padding_idx=0)
        self.encoder=nn.GRU(embedding_size,hidden_size,batch_first=True)
        self.decoder=nn.GRU(embedding_size,hidden_size,batch_first=True)
        self.output=nn.Linear(hidden_size,target_size)
    def forward(self, source, target):
        _, hidden=self.encoder(self.source_embedding(source))
        decoded,_=self.decoder(self.target_embedding(target[:,:-1]),hidden)
        return self.output(decoded)
    @torch.no_grad()
    def translate(self,sentence,source_vocab,target_vocab,max_length=40):
        self.eval(); ids=[source_vocab.get(w,source_vocab[UNK]) for w in tokenize(sentence)]
        if not ids: return ""
        src=torch.tensor([ids],dtype=torch.long,device=next(self.parameters()).device)
        _,hidden=self.encoder(self.source_embedding(src))
        current=torch.tensor([[target_vocab[BOS]]],dtype=torch.long,device=src.device)
        reverse={i:t for t,i in target_vocab.items()}; result=[]
        for _ in range(max_length):
            decoded,hidden=self.decoder(self.target_embedding(current),hidden)
            next_id=int(self.output(decoded[:,-1]).argmax(-1).item()); token=reverse.get(next_id,UNK)
            if token==EOS: break
            if token not in (PAD,BOS,UNK): result.append(token)
            current=torch.tensor([[next_id]],dtype=torch.long,device=src.device)
        return " ".join(result)
def load_pairs(path):
    with open(path,newline="",encoding="utf-8-sig") as f:
        return [(r["english"].strip(),r["tamil"].strip()) for r in csv.DictReader(f) if r.get("english") and r.get("tamil")]
def train_model(data_path,model_path,epochs=500):
    pairs=load_pairs(data_path)
    if len(pairs)<2: raise ValueError("Add at least two sentence pairs to the CSV dataset.")
    sv=build_vocab([a for a,_ in pairs]); tv=build_vocab([b for _,b in pairs])
    model=Seq2Seq(len(sv),len(tv)); opt=torch.optim.Adam(model.parameters(),lr=0.01); loss_fn=nn.CrossEntropyLoss(ignore_index=0); examples=[]
    for en,ta in pairs:
        src=[sv.get(w,sv[UNK]) for w in tokenize(en)]
        tgt=[tv[BOS]]+[tv.get(w,tv[UNK]) for w in tokenize(ta)]+[tv[EOS]]
        examples.append((torch.tensor([src]),torch.tensor([tgt])))
    model.train()
    for epoch in range(epochs):
        total=0.0
        for src,tgt in examples:
            opt.zero_grad(); logits=model(src,tgt)
            loss=loss_fn(logits.reshape(-1,logits.size(-1)),tgt[:,1:].reshape(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=loss.item()
        if (epoch+1)%50==0: print(f"Epoch {epoch+1}/{epochs} | loss {total/len(examples):.4f}")
    Path(model_path).parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"source_vocab":sv,"target_vocab":tv,"embedding_size":96,"hidden_size":128},model_path)
    print(f"Saved {model_path}. Tiny dataset means limited translation quality.")
def load_model(path):
    # Checkpoint is created locally by this project's train.py.
    c=torch.load(path,map_location="cpu",weights_only=False)
    model=Seq2Seq(len(c["source_vocab"]),len(c["target_vocab"]),c["embedding_size"],c["hidden_size"])
    model.load_state_dict(c["state_dict"]); model.eval()
    return model,c["source_vocab"],c["target_vocab"]
