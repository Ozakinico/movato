"""Optional Apple MLX inference for the pinned GPT-2 checkpoint.

Only transformer/head run in MLX; shared sampling and guidance run on CPU.
No automatic precision changes or fallback.  Quantization is experimental.
"""
import math
from collections import OrderedDict

class MLXDecoder:
    device="cpu"
    def __init__(self, model, precision="float32", bits=0, cache_mode="concat", fused=False, quant_scope="all"):
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        self.mx,self.nn,self.np=mx,nn,np
        self.config=c=model.config
        if (c.model_type!="gpt2" or c.add_cross_attention or
            getattr(c,"reorder_and_upcast_attn",False) or
            c.activation_function not in ("gelu","gelu_new","gelu_pytorch_tanh")):
            raise ValueError("Unsupported GPT-2 configuration for MLX")
        if precision not in ("float32","float16") or bits not in (0,4,8):
            raise ValueError("MLX precision or quantization unsupported")
        self.dtype=getattr(mx,precision)
        self.bits=bits
        if quant_scope not in ('all','mlp','attention','head'):raise ValueError('invalid quantization scope')
        self.quant_scope=quant_scope
        self.fused=fused
        if cache_mode not in ('concat','block'):raise ValueError('invalid MLX cache mode')
        self.cache_mode=cache_mode
        self.cache_step=128
        self.heads=c.n_head
        self.width=c.n_embd
        self.dim=self.width//self.heads
        self.eps=c.layer_norm_epsilon
        def arr(t):return mx.array(t.detach().cpu().float().numpy()).astype(self.dtype)
        def linear(m,scope):
            # HF Conv1D stores [in,out]; MLX stores [out,in].
            w=mx.contiguous(arr(m.weight).T)
            return self._pack(w) if self.quant_scope in ('all',scope) else w,arr(m.bias)
        def norm(m):return arr(m.weight),arr(m.bias)
        t=model.transformer
        self.wte,self.wpe=arr(t.wte.weight),arr(t.wpe.weight)
        if not c.tie_word_embeddings:
            self.head=arr(model.lm_head.weight)
        else:
            self.head=self.wte
        if model.lm_head.bias is not None:
            raise ValueError("Unexpected GPT-2 head bias")
        self.blocks=[(norm(b.ln_1),linear(b.attn.c_attn,'attention'),linear(b.attn.c_proj,'attention'),
                      norm(b.ln_2),linear(b.mlp.c_fc,'mlp'),linear(b.mlp.c_proj,'mlp')) for b in t.h]
        self.final=norm(t.ln_f)
        self.head_cache=OrderedDict()
        mx.eval(self.wte,self.wpe,self.head,self.blocks,self.final)

    def _pack(self,w):
        if self.bits:
            if w.shape[-1]%64:
                raise ValueError("Quantized weight dimension must be divisible by 64")
            return tuple(self.mx.quantize(w,group_size=64,bits=self.bits))
        return w

    def _matmul(self,x,w):
        if isinstance(w,tuple):
            return self.mx.quantized_matmul(x,*w,transpose=True,group_size=64,bits=self.bits)
        return x@w.T

    def _linear(self,x,layer):
        w,b=layer
        if self.fused and not isinstance(w,tuple):
            return self.mx.addmm(b,x,w.T)
        return self._matmul(x,w)+b

    def _norm(self,x,layer):
        return self.mx.fast.layer_norm(x,*layer,eps=self.eps)

    def _head(self,rows):
        key=tuple(rows) if rows is not None else None
        if key not in self.head_cache:
            w=self.head if key is None else self.head[self.mx.array(key)]
            w=self.mx.contiguous(w)
            self.head_cache[key]=self._pack(w) if self.quant_scope in ('all','head') else w
            self.mx.eval(self.head_cache[key])
            if len(self.head_cache)>8:self.head_cache.popitem(last=False)
        self.head_cache.move_to_end(key)
        return self.head_cache[key]

    def _append_kv(self,previous,k,v,offset):
        """Return allocated buffers and the valid prefix, never attend to padding."""
        mx=self.mx
        n=k.shape[2];end=offset+n
        if self.cache_mode=="concat":
            if previous is not None:
                k=mx.concatenate((previous[0],k),axis=2)
                v=mx.concatenate((previous[1],v),axis=2)
            return (k,v),k,v
        capacity=min(self.config.n_positions,((end+self.cache_step-1)//self.cache_step)*self.cache_step)
        if previous is None:
            kb=mx.zeros((*k.shape[:2],capacity,k.shape[-1]),dtype=k.dtype)
            vb=mx.zeros((*v.shape[:2],capacity,v.shape[-1]),dtype=v.dtype)
        else:
            kb,vb=previous
            if end>kb.shape[2]:
                extra=capacity-kb.shape[2]
                kb=mx.concatenate((kb,mx.zeros((*k.shape[:2],extra,k.shape[-1]),dtype=k.dtype)),axis=2)
                vb=mx.concatenate((vb,mx.zeros((*v.shape[:2],extra,v.shape[-1]),dtype=v.dtype)),axis=2)
        kb[...,offset:end,:]=k
        vb[...,offset:end,:]=v
        return (kb,vb),kb[...,:end,:],vb[...,:end,:]

    def _hidden(self,ids,past):
        mx=self.mx
        offset=0 if past is None else past[0]
        previous=None if past is None else past[1]
        n=len(ids)
        if offset+n>self.config.n_positions:raise ValueError("MLX context overflow")
        x=(self.wte[mx.array(ids)]+self.wpe[mx.arange(offset,offset+n)])[None,:,:]
        mask=None if n==1 else mx.arange(offset+n)[None,:]<=mx.arange(offset,offset+n)[:,None]
        cache=[]
        for i,(ln1,qkv,proj,ln2,fc,mlp) in enumerate(self.blocks):
            q,k,v=mx.split(self._linear(self._norm(x,ln1),qkv),3,axis=-1)
            q,k,v=[a.reshape(1,n,self.heads,self.dim).transpose(0,2,1,3) for a in (q,k,v)]
            allocated,k,v=self._append_kv(None if previous is None else previous[i],k,v,offset)
            cache.append(allocated)
            scale=self.dim**-.5 if self.config.scale_attn_weights else 1.
            if self.config.scale_attn_by_inverse_layer_idx:scale/=i+1
            a=mx.fast.scaled_dot_product_attention(q,k,v,scale=scale,mask=mask)
            x=x+self._linear(a.transpose(0,2,1,3).reshape(1,n,self.width),proj)
            h=self._linear(self._norm(x,ln2),fc)
            h=self.nn.gelu(h) if self.config.activation_function=="gelu" else self.nn.gelu_approx(h)
            x=x+self._linear(h,mlp)
        return self._norm(x,self.final)[0],(offset+n,cache)

    def _host(self,array):
        import torch
        return torch.from_numpy(self.np.array(array,dtype=self.np.float32,copy=True))

    def decode_logits(self,ids,past,rows=None):
        hidden,cache=self._hidden(ids,past)
        logits=self._matmul(hidden[-1],self._head(rows))
        self.mx.eval(logits,cache[1])
        return self._host(logits),cache

    def truncate_cache(self,past,length):
        if self.cache_mode!='block' or past is None or not 0<=length<=past[0]:
            raise ValueError("rollback requires valid block cache")
        # Keep allocated buffers; _hidden only attends to the valid prefix.
        return length,past[1]

    def verify_tokens(self,ids,past,row_sets):
        """Teacher-forced batched next-token logits, not speculative sampling.
        Each position predicts the token after the given input position.
        All logits use the same pinned target model, and causal masking.
        A caller must still implement acceptance/residual sampling and rollback.
        """
        if not ids or len(ids)!=len(row_sets):raise ValueError("one row set per input token")
        hidden,cache=self._hidden(ids,past)
        logits=[self._matmul(hidden[i],self._head(rows)) for i,rows in enumerate(row_sets)]
        self.mx.eval(logits,cache[1])
        return [self._host(x) for x in logits],cache
