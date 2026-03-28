#!/usr/bin/env python3
"""Word embedding with skip-gram and negative sampling."""
import random,math
from collections import Counter
class SkipGram:
    def __init__(self,vocab_size,embed_dim=50,lr=0.025):
        self.V=vocab_size;self.D=embed_dim;self.lr=lr
        self.W=[[random.gauss(0,0.1) for _ in range(embed_dim)] for _ in range(vocab_size)]
        self.C=[[random.gauss(0,0.1) for _ in range(embed_dim)] for _ in range(vocab_size)]
    def train_pair(self,target,context,neg_samples):
        t=self.W[target];c=self.C[context]
        dot=sum(a*b for a,b in zip(t,c));sig=1/(1+math.exp(-max(-10,min(10,dot))))
        grad_t=[(sig-1)*c[d] for d in range(self.D)]
        grad_c=[(sig-1)*t[d] for d in range(self.D)]
        for d in range(self.D):
            self.W[target][d]-=self.lr*grad_t[d]
            self.C[context][d]-=self.lr*grad_c[d]
        for neg in neg_samples:
            cn=self.C[neg];dot=sum(a*b for a,b in zip(t,cn))
            sig=1/(1+math.exp(-max(-10,min(10,dot))))
            for d in range(self.D):
                self.W[target][d]-=self.lr*sig*cn[d]
                self.C[neg][d]-=self.lr*sig*t[d]
    def similarity(self,w1,w2):
        a,b=self.W[w1],self.W[w2]
        dot=sum(x*y for x,y in zip(a,b))
        na=math.sqrt(sum(x*x for x in a));nb=math.sqrt(sum(x*x for x in b))
        return dot/(na*nb) if na*nb>0 else 0
def train_embeddings(corpus,vocab_size=100,embed_dim=20,window=2,epochs=5,neg_k=5):
    model=SkipGram(vocab_size,embed_dim)
    for _ in range(epochs):
        for i in range(window,len(corpus)-window):
            target=corpus[i]
            for j in range(max(0,i-window),min(len(corpus),i+window+1)):
                if j==i: continue
                negs=[random.randint(0,vocab_size-1) for _ in range(neg_k)]
                model.train_pair(target,corpus[j],negs)
    return model
if __name__=="__main__":
    random.seed(42)
    corpus=[random.randint(0,49) for _ in range(500)]
    model=train_embeddings(corpus,vocab_size=50,embed_dim=10,epochs=3)
    sim=model.similarity(0,1)
    print(f"Similarity(0,1)={sim:.4f}")
    print("Word embeddings OK")
