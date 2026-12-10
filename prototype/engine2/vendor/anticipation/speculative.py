"""Experimental one-token draft, exact rejection/residual correction.

Only a duration is proposed; the target verifies duration and following
pitch in one batched forward. This does not approximate the target law
apart from backend floating point differences.
"""
import torch
from anticipation.config import MAX_DUR
from anticipation.vocab import DUR_OFFSET,NOTE_OFFSET,REST

def duration_proposal(history):
    recent=[d-DUR_OFFSET for d,n in zip(history[1::3],history[2::3])
            if NOTE_OFFSET<=n<REST and 0<=d-DUR_OFFSET<MAX_DUR][-32:]
    if len(recent)<4:return None
    q=torch.full((MAX_DUR,),.03/MAX_DUR,dtype=torch.float32)
    weight=torch.arange(1,len(recent)+1,dtype=torch.float32)
    q.scatter_add_(0,torch.tensor(recent),.97*weight/weight.sum())
    return q/q.sum()

def corrected_sample(p,q,draft):
    """Return (index, accepted); p is the guided, top-p target law."""
    if not 0<=draft<len(q) or q[draft]<=0:raise ValueError('invalid draft')
    ratio=min(1.,float(p[draft]/q[draft]))
    if float(torch.rand(()))<ratio:return draft,True
    residual=(p-q).clamp_min(0)
    if not float(residual.sum())>0:raise RuntimeError('invalid rejection residual')
    return int(torch.multinomial(residual,1).item()),False
