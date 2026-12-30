
import numpy as np

def softmax(x,axis=-1):
    x=x-np.max(x,axis=axis,keepdims=True); e=np.exp(x); return e/np.sum(e,axis=axis,keepdims=True)

class CharTokenizer:
    """Character tokenizer with optional BPE-lite merge learning for inspection."""
    def __init__(self,text):
        self.chars=sorted(set(text)); self.stoi={c:i for i,c in enumerate(self.chars)}; self.itos={i:c for c,i in self.stoi.items()}
        self.merges=[]
    @property
    def vocab_size(self): return len(self.chars)
    def encode(self,text): return [self.stoi[c] for c in text if c in self.stoi]
    def decode(self,ids): return "".join(self.itos[int(i)] for i in ids)
    def learn_bpe_lite(self,text,num_merges=10):
        """Learn frequent adjacent pairs (demonstration; model itself is char-level)."""
        tokens=list(text); merges=[]
        for _ in range(num_merges):
            pairs={}
            for a,b in zip(tokens,tokens[1:]): pairs[(a,b)]=pairs.get((a,b),0)+1
            if not pairs: break
            best=max(pairs,key=pairs.get)
            if pairs[best]<2: break
            merges.append((best,pairs[best])); merged=[]; i=0
            while i<len(tokens):
                if i<len(tokens)-1 and (tokens[i],tokens[i+1])==best:
                    merged.append(tokens[i]+tokens[i+1]); i+=2
                else: merged.append(tokens[i]); i+=1
            tokens=merged
        self.merges=merges; return merges

class TinyTransformer:
    """One causal-attention block, manual NumPy backpropagation.

    Shapes: X(T,D) -> attention -> residual -> tanh MLP -> residual -> logits(T,V).
    This is deliberately small enough to read end to end.
    """
    def __init__(self,vocab_size,d_model=32,hidden=64,max_len=64,seed=7):
        rng=np.random.default_rng(seed); self.vocab_size=vocab_size; self.d=d_model; self.hidden=hidden; self.max_len=max_len
        s=lambda *shape: rng.normal(0,0.08,shape)
        self.params={
            "E":s(vocab_size,d_model),"P":s(max_len,d_model),
            "Wq":s(d_model,d_model),"Wk":s(d_model,d_model),"Wv":s(d_model,d_model),"Wo":s(d_model,d_model),
            "W1":s(d_model,hidden),"b1":np.zeros(hidden),"W2":s(hidden,d_model),"b2":np.zeros(d_model),
            "Wout":s(d_model,vocab_size),"bout":np.zeros(vocab_size)}
    def forward(self,tokens):
        p=self.params; T=len(tokens); d=self.d
        X=p["E"][tokens]+p["P"][:T]
        Q,K,V=X@p["Wq"],X@p["Wk"],X@p["Wv"]
        scores=(Q@K.T)/np.sqrt(d)
        mask=np.triu(np.ones((T,T),bool),k=1); scores=np.where(mask,-1e9,scores)
        A=softmax(scores,axis=1); attn=A@V; attn_out=attn@p["Wo"]
        X2=X+attn_out; H=np.tanh(X2@p["W1"]+p["b1"]); mlp=H@p["W2"]+p["b2"]; X3=X2+mlp
        logits=X3@p["Wout"]+p["bout"]
        cache=dict(tokens=np.asarray(tokens),X=X,Q=Q,K=K,V=V,A=A,attn=attn,X2=X2,H=H,X3=X3,logits=logits)
        return logits,cache
    def loss_and_grads(self,tokens,targets):
        logits,c=self.forward(tokens); T=len(tokens); probs=softmax(logits,axis=1)
        loss=-np.mean(np.log(probs[np.arange(T),targets]+1e-12))
        dlogits=probs.copy(); dlogits[np.arange(T),targets]-=1; dlogits/=T
        p=self.params; grads={k:np.zeros_like(v) for k,v in p.items()}
        grads["Wout"]=c["X3"].T@dlogits; grads["bout"]=dlogits.sum(0); dX3=dlogits@p["Wout"].T
        # MLP branch: X3=X2+H@W2+b2
        dH=dX3@p["W2"].T; grads["W2"]=c["H"].T@dX3; grads["b2"]=dX3.sum(0)
        dpre=dH*(1-c["H"]**2); grads["W1"]=c["X2"].T@dpre; grads["b1"]=dpre.sum(0); dX2=dX3+dpre@p["W1"].T
        # Attention branch: X2=X+attn@Wo
        dattn=dX2@p["Wo"].T; grads["Wo"]=c["attn"].T@dX2; dX=dX2.copy()
        dA=dattn@c["V"].T; dV=c["A"].T@dattn
        # Softmax Jacobian per row
        dscores=c["A"]*(dA-np.sum(dA*c["A"],axis=1,keepdims=True))/np.sqrt(self.d)
        dQ=dscores@c["K"]; dK=dscores.T@c["Q"]
        for name,dY in [("Wq",dQ),("Wk",dK),("Wv",dV)]:
            grads[name]=c["X"].T@dY; dX=dX+dY@p[name].T
        np.add.at(grads["E"],c["tokens"],dX); grads["P"][:T]+=dX
        return float(loss),grads
    def train(self,data,steps=300,seq_len=32,lr=0.02,seed=1,log_every=50,batch_size=8):
        rng=np.random.default_rng(seed); history=[]
        # Adam state keeps tiny-model training stable without a framework.
        # Gradients are averaged over a mini-batch of random windows.
        m={k:np.zeros_like(v) for k,v in self.params.items()}; v={k:np.zeros_like(v) for k,v in self.params.items()}
        for step in range(1,steps+1):
            grads={k:np.zeros_like(val) for k,val in self.params.items()}; loss=0.0
            for _ in range(batch_size):
                start=int(rng.integers(0,max(1,len(data)-seq_len-1)))
                chunk=data[start:start+seq_len+1]; batch_loss,batch_grads=self.loss_and_grads(chunk[:-1],chunk[1:])
                loss+=batch_loss/batch_size
                for k in grads: grads[k]+=batch_grads[k]/batch_size
            for k in self.params:
                g=np.clip(grads[k],-5,5); m[k]=0.9*m[k]+0.1*g; v[k]=0.999*v[k]+0.001*g*g
                mh=m[k]/(1-0.9**step); vh=v[k]/(1-0.999**step)
                self.params[k]-=lr*mh/(np.sqrt(vh)+1e-8)
            if step==1 or step%log_every==0 or step==steps: history.append((step,loss))
        return history
    def perplexity(self,data,seq_len=32):
        losses=[]
        for start in range(0,max(1,len(data)-seq_len-1),seq_len):
            chunk=data[start:start+seq_len+1]
            if len(chunk)<3: continue
            loss,_=self.loss_and_grads(chunk[:-1],chunk[1:]); losses.append(loss)
        return float(np.exp(np.mean(losses))) if losses else float("inf")
    def generate(self,prompt_ids,n=60,temperature=0.8,seed=3):
        rng=np.random.default_rng(seed); ids=list(prompt_ids)
        for _ in range(n):
            ctx=ids[-self.max_len:]; logits,_=self.forward(ctx); probs=softmax(logits[-1]/max(temperature,1e-6))
            ids.append(int(rng.choice(self.vocab_size,p=probs)))
        return ids
    def parameter_count(self): return int(sum(v.size for v in self.params.values()))
