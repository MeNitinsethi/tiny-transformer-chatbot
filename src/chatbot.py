import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from model import CharTokenizer,TinyTransformer
from dialogue import CORPUS
class Chatbot:
    def __init__(self,steps=600,seed=7):
        self.tok=CharTokenizer(CORPUS); self.data=self.tok.encode(CORPUS)
        self.model=TinyTransformer(self.tok.vocab_size,d_model=32,hidden=64,max_len=96,seed=seed)
        self.history=self.model.train(self.data,steps=steps,seq_len=48,lr=0.02,log_every=100) if steps else []
    def reply(self,user_text,max_chars=40,temperature=0.5,seed=11):
        prompt=f"user: {user_text.strip().lower()}\nbot:"
        ids=self.model.generate(self.tok.encode(prompt),n=max_chars,temperature=temperature,seed=seed)
        text=self.tok.decode(ids)[len(prompt):]
        return text.split("\n")[0].strip() or "hello"
    def perplexity(self): return self.model.perplexity(self.data,seq_len=48)
