# Modified by movato: bounded event count, time-zero controls, strict token slots, optional generation guidance.
"""
API functions for sampling from anticipatory infilling models.
"""

import math
import time

import torch
import torch.nn.functional as F

from tqdm import tqdm

from anticipation import ops
from anticipation.config import *
from anticipation.vocab import *


def safe_logits(logits, idx):
    logits[CONTROL_OFFSET:SPECIAL_OFFSET] = -float('inf') # don't generate controls
    logits[SPECIAL_OFFSET:] = -float('inf')               # don't generate special tokens

    # REST is a note token, never a valid time or duration token.
    if idx % 3 != 2:
        logits[REST] = -float('inf')
    # don't generate stuff in the wrong time slot
    if idx % 3 == 0:
        logits[DUR_OFFSET:DUR_OFFSET+MAX_DUR] = -float('inf')
        logits[NOTE_OFFSET:NOTE_OFFSET+MAX_NOTE] = -float('inf')
    elif idx % 3 == 1:
        logits[TIME_OFFSET:TIME_OFFSET+MAX_TIME] = -float('inf')
        logits[NOTE_OFFSET:NOTE_OFFSET+MAX_NOTE] = -float('inf')
    elif idx % 3 == 2:
        logits[TIME_OFFSET:TIME_OFFSET+MAX_TIME] = -float('inf')
        logits[DUR_OFFSET:DUR_OFFSET+MAX_DUR] = -float('inf')

    return logits


def nucleus(logits, top_p):
    # from HF implementation
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold (token with 0 are kept)
        sorted_indices_to_remove = cumulative_probs > top_p

        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = -float("inf")

    return logits


def future_logits(logits, curtime):
    """ don't sample events in the past """
    if curtime > 0:
        logits[TIME_OFFSET:TIME_OFFSET+curtime] = -float('inf')

    return logits


def instr_logits(logits, full_history):
    """ don't sample more than 16 instruments """
    instrs = ops.get_instruments(full_history)
    if len(instrs) < 15: # 16 - 1 to account for the reserved drum track
        return logits

    for instr in range(MAX_INSTR):
        if instr not in instrs:
            logits[NOTE_OFFSET+instr*MAX_PITCH:NOTE_OFFSET+(instr+1)*MAX_PITCH] = -float('inf')

    return logits


class SlotProjection:
    """Project only legal token rows from the final GPT-2 hidden state."""
    def __init__(self,model,programs=None):
        self.model=model
        self.native=hasattr(model,'decode_logits')
        self.enabled=self.native or (getattr(getattr(model,'config',None),'model_type',None)=='gpt2'
                      and hasattr(model,'transformer') and hasattr(model,'lm_head'))
        self.rows={};self.weights={}
        if not self.enabled:return
        w=None if self.native else model.lm_head.weight
        for slot,lo,hi in ((0,TIME_OFFSET,TIME_OFFSET+MAX_TIME),(1,DUR_OFFSET,DUR_OFFSET+MAX_DUR)):
            self.rows[slot]=torch.arange(lo,hi,dtype=torch.long)
            if w is not None:self.weights[slot]=w[lo:hi]
        p=range(MAX_INSTR) if programs is None else sorted(programs)
        self.programs=tuple(p)
        ids=[NOTE_OFFSET+i*MAX_PITCH+j for i in p for j in range(MAX_PITCH)]+[REST]
        self.rows[2]=torch.tensor(ids,dtype=torch.long)
        if w is not None:self.weights[2]=w.index_select(0,self.rows[2].to(w.device))
        self.row_ids={k:tuple(v.tolist()) for k,v in self.rows.items()}
    def compact(self,hidden,slot):
        bias=getattr(self.model.lm_head,'bias',None)
        if bias is not None:bias=bias.index_select(0,self.rows[slot].to(bias.device))
        return F.linear(hidden,self.weights[slot],bias)
    def project(self,hidden,slot):
        small=self.compact(hidden,slot)
        full=small.new_full((self.model.lm_head.weight.shape[0],),-float('inf'))
        full.scatter_(0,self.rows[slot].to(small.device),small)
        return full

class CachedDecoder:
    """Reuse a KV cache only if the entire prior token prefix is unchanged."""
    def __init__(self, model, projection=None, stats=None, speculative=False):
        self.model = model
        self.prefix = []
        self.past = None
        self.projection=projection
        self.stats=stats
        self.speculative=speculative
        self.draft_attempts=0
        self.draft_accepted=0

    def logits(self, ids, slot=None, compact=False):
        reuse = (self.past is not None and len(ids) > len(self.prefix)
                 and ids[:len(self.prefix)] == self.prefix)
        suffix = ids[len(self.prefix):] if reuse else ids
        fast=self.projection is not None and self.projection.enabled and slot is not None
        if self.stats is not None:
            self.stats['forward_calls']+=1
            self.stats['cache_hits']+=int(reuse)
            self.stats['input_tokens']+=len(suffix)
            self.stats['projected_rows']+=len(self.projection.rows[slot]) if fast else getattr(getattr(self.model,'config',None),'vocab_size',0)*len(suffix)
        if hasattr(self.model,'decode_logits'):
            rows=self.projection.row_ids[slot] if fast else None
            logits,self.past=self.model.decode_logits(suffix,self.past if reuse else None,rows)
            self.prefix=list(ids)
            if fast and not compact:
                full=logits.new_full((self.model.config.vocab_size,),-math.inf)
                full.scatter_(0,self.projection.rows[slot],logits)
                return full
            return logits
        tensor = torch.tensor(suffix, dtype=torch.long, device=self.model.device).unsqueeze(0)
        if fast:
            out=self.model.transformer(tensor,past_key_values=self.past if reuse else None,use_cache=True,return_dict=True)
            logits=(self.projection.compact if compact else self.projection.project)(out.last_hidden_state[0,-1],slot)
        else:
            out=self.model(tensor,past_key_values=self.past if reuse else None,use_cache=True)
            logits=out.logits[0,-1].clone()
        self.past=getattr(out,'past_key_values',None)
        self.prefix=list(ids)
        return logits

    def verify_duration(self,ids,draft):
        if not (self.past is not None and len(ids)==len(self.prefix)+1 and ids[:-1]==self.prefix):
            return None
        rows=[self.projection.row_ids[1],self.projection.row_ids[2]]
        logits,self.past=self.model.verify_tokens([ids[-1],DUR_OFFSET+draft],self.past,rows)
        self.prefix=list(ids)+[DUR_OFFSET+draft]
        self.draft_attempts+=1
        if self.stats is not None:
            self.stats['forward_calls']+=1
            self.stats['cache_hits']+=1
            self.stats['input_tokens']+=2
            self.stats['projected_rows']+=sum(map(len,rows))
            self.stats['draft_attempts']=self.draft_attempts
        return logits

    def resolve_duration(self,ids,accepted):
        if accepted:self.draft_accepted+=1
        else:
            self.past=self.model.truncate_cache(self.past,len(ids))
            self.prefix=list(ids)
        if self.stats is not None:self.stats['draft_accepted']=self.draft_accepted


class GenerationInterrupted(Exception):
    pass


def add_token(model, z, tokens, top_p, current_time, debug=False, guidance=None, decoder=None, end_time=None, deadline=None, cancelled=None):
    assert len(tokens) % 3 == 0

    history = tokens.copy()
    lookback = max(len(tokens) - 1017, 0)
    history = history[lookback:] # Markov window
    offset = ops.min_time(history, seconds=False)
    history[::3] = [tok - offset for tok in history[::3]] # relativize time in the history buffer

    new_token = []
    verified_pitch=None
    with torch.no_grad():
        for i in range(3):
            if cancelled is not None and cancelled():raise GenerationInterrupted('cancelled')
            if deadline is not None and time.monotonic()>=deadline:raise GenerationInterrupted('deadline')
            ids = z + history + new_token
            projection=decoder.projection if decoder is not None else None
            compact=bool(projection is not None and projection.enabled and
                         (guidance is None or hasattr(guidance,'compact')))
            tick=time.perf_counter() if decoder is not None and decoder.stats is not None else None
            proposal=None
            draft=None
            if (i==1 and compact and decoder.speculative and
                (decoder.draft_attempts<16 or decoder.draft_accepted/decoder.draft_attempts>=.25)):
                from anticipation.speculative import duration_proposal
                proposal=duration_proposal(tokens)
                if proposal is not None:
                    draft=int(torch.multinomial(proposal,1).item())
                    result=decoder.verify_duration(ids,draft)
                    if result is None:proposal=None
                    else:logits,verified_pitch=result
            if proposal is not None:
                pass
            elif i==2 and verified_pitch is not None:
                logits=verified_pitch
            elif decoder is None:
                input_tokens = torch.tensor(ids).unsqueeze(0).to(model.device)
                logits = model(input_tokens).logits[0,-1].clone()
            else:
                logits = decoder.logits(ids,i,compact=compact)
            # GPU transformer, CPU sampling: one explicit transfer avoids many
            # tiny device kernels and unsupported MPS sampler operations.
            if logits.device.type=='mps':logits=logits.float().cpu()
            if tick is not None:
                decoder.stats['forward_host_seconds']+=time.perf_counter()-tick
                tick=time.perf_counter()
            rows=None
            if compact:
                rows=projection.rows[i]
                if i==0:
                    logits[:max(0,current_time-offset)]=-math.inf
                elif i==2:
                    instrs=ops.get_instruments(tokens)
                    if len(instrs)>=15:
                        for j,program in enumerate(projection.programs):
                            if program not in instrs:
                                logits[j*MAX_PITCH:(j+1)*MAX_PITCH]=-math.inf
                if guidance is not None:
                    logits=guidance.compact(logits,i,offset,new_token,tokens,projection.programs)
            else:
                logits=safe_logits(logits,len(ids)-1)
                if i==0:
                    logits=future_logits(logits,current_time-offset)
                elif i==2:
                    logits=instr_logits(logits,tokens)
                if guidance is not None:
                    logits=guidance(logits,i,offset,new_token,tokens)
                if projection is not None and projection.enabled:
                    rows=projection.rows[i]
                    logits=logits.index_select(0,rows.to(logits.device))
            if tick is not None:
                decoder.stats['guidance_host_seconds']+=time.perf_counter()-tick
                tick=time.perf_counter()
            logits=nucleus(logits,top_p)
            probs=F.softmax(logits,dim=-1)
            if not torch.isfinite(probs).all() or probs.sum()<=0:
                raise RuntimeError('No valid token probability remains after constraints')
            if proposal is not None:
                from anticipation.speculative import corrected_sample
                index,accepted=corrected_sample(probs,proposal,draft)
                decoder.resolve_duration(ids,accepted)
                if not accepted:verified_pitch=None
                token=int(rows[index].item())
            else:
                token=torch.multinomial(probs,1)
                token=int(rows[int(token.item())].item()) if rows is not None else int(token)
            if tick is not None:
                decoder.stats['sampling_host_seconds']+=time.perf_counter()-tick
            new_token.append(token)
            if i==0 and end_time is not None and token+offset-TIME_OFFSET>=end_time:
                return [token+offset]

    new_token[0] += offset # revert to full sequence timing
    if debug:
        print(f'  OFFSET = {offset}, LEN = {len(history)}, TIME = {tokens[::3][-5:]}')

    return new_token


def generate(model, start_time, end_time, inputs=None, controls=None, top_p=1.0, debug=False, delta=DELTA*TIME_RESOLUTION, max_events=512, guidance=None, use_cache=True, fast=True, stats=None, deadline=None, cancelled=None, speculative=False):
    if inputs is None:
        inputs = []

    if controls is None:
        controls = []

    start_time = int(TIME_RESOLUTION*start_time)
    end_time = int(TIME_RESOLUTION*end_time)

    # prompt is events up to start_time
    prompt = ops.pad(ops.clip(inputs, 0, start_time, clip_duration=False, seconds=False), start_time)

    # treat events beyond start_time as controls
    future = ops.clip(inputs, start_time+1, ops.max_time(inputs, seconds=False), clip_duration=False, seconds=False)
    if debug:
        print('Future')
        ops.print_tokens(future)

    # clip controls that preceed the sequence
    controls = ops.clip(controls, 0, ops.max_time(controls, seconds=False), clip_duration=False, seconds=False)

    if debug:
        print('Controls')
        ops.print_tokens(controls)

    z = [ANTICIPATE] if len(controls) > 0 or len(future) > 0 else [AUTOREGRESS]
    if debug:
        print('AR Mode' if z[0] == AUTOREGRESS else 'AAR Mode')

    # interleave the controls with the events
    tokens, controls = ops.anticipate(prompt, ops.sort(controls + [CONTROL_OFFSET+token for token in future]))

    if debug:
        print('Prompt')
        ops.print_tokens(tokens)

    current_time = ops.max_time(prompt, seconds=False)
    projection=None
    if fast and use_cache:
        key=getattr(guidance,'programs',None)
        key=None if key is None else frozenset(key)
        cache=getattr(model,'_movato_projections',None)
        if cache is None:
            cache={};model._movato_projections=cache
        if key not in cache:
            if len(cache)>=8:cache.pop(next(iter(cache)))
            cache[key]=SlotProjection(model,key)
        projection=cache[key]
    if hasattr(model,'decode_logits') and not use_cache:
        raise ValueError('MLX decoder requires use_cache=True')
    if stats is not None:stats.update(forward_calls=0,cache_hits=0,input_tokens=0,projected_rows=0,forward_host_seconds=0.,guidance_host_seconds=0.,sampling_host_seconds=0.,stop='horizon',events=0,fast=bool(projection and projection.enabled),covered_seconds=0.)
    if speculative and not (projection and projection.enabled and hasattr(model,'verify_tokens') and getattr(model,'cache_mode',None)=='block'):
        raise ValueError('duration speculation requires native MLX block cache and compact projection')
    if stats is not None:stats.update(draft_attempts=0,draft_accepted=0)
    decoder=CachedDecoder(model,projection,stats,speculative=speculative) if use_cache else None
    if debug:
        print('Current time:', current_time)

    with tqdm(range(end_time-start_time),disable=not debug) as progress:
        if controls:
            atime, adur, anote = controls[0:3]
            anticipated_tokens = controls[3:]
            anticipated_time = atime - ATIME_OFFSET
        else:
            # nothing to anticipate
            anticipated_time = math.inf

        generated_count = 0
        while generated_count < max_events:
            if cancelled is not None and cancelled():
                if stats is not None:stats['stop']='cancelled'
                break
            if deadline is not None and time.monotonic()>=deadline:
                if stats is not None:stats['stop']='deadline'
                break
            while current_time >= anticipated_time - delta:
                tokens.extend([atime, adur, anote])
                if debug:
                    note = anote - ANOTE_OFFSET
                    instr = note//2**7
                    print('A', atime - ATIME_OFFSET, adur - ADUR_OFFSET, instr, note - (2**7)*instr)

                if len(anticipated_tokens) > 0:
                    atime, adur, anote = anticipated_tokens[0:3]
                    anticipated_tokens = anticipated_tokens[3:]
                    anticipated_time = atime - ATIME_OFFSET
                else:
                    # nothing more to anticipate
                    anticipated_time = math.inf

            try:
                new_token = add_token(model, z, tokens, top_p, max(start_time,current_time), guidance=guidance, decoder=decoder,end_time=end_time if fast else None,deadline=deadline,cancelled=cancelled)
            except GenerationInterrupted as exc:
                if stats is not None:stats['stop']=str(exc)
                break
            new_time = new_token[0] - TIME_OFFSET
            if new_time >= end_time:
                break

            if debug:
                new_note = new_token[2] - NOTE_OFFSET
                new_instr = new_note//2**7
                new_pitch = new_note - (2**7)*new_instr
                print('C', new_time, new_token[1] - DUR_OFFSET, new_instr, new_pitch)

            tokens.extend(new_token)
            generated_count += 1
            dt = new_time - current_time
            assert dt >= 0
            current_time = new_time
            progress.update(dt)

    if stats is not None:
        stats['events']=generated_count
        if generated_count>=max_events:stats['stop']='event_budget'
        stats['covered_seconds']=(end_time-start_time if stats['stop']=='horizon' else max(0,current_time-start_time))/TIME_RESOLUTION
    if generated_count >= max_events:
        import warnings
        warnings.warn('Generation reached the event budget before the requested end; output may be shorter.', RuntimeWarning)
    events, _ = ops.split(tokens)
    return ops.sort(ops.unpad(events) + future)


def generate_ar(model, start_time, end_time, inputs=None, controls=None, top_p=1.0, debug=False, delta=DELTA*TIME_RESOLUTION):
    if inputs is None:
        inputs = []

    if controls is None:
        controls = []
    else:
        # treat controls as ordinary tokens
        controls = [token-CONTROL_OFFSET for token in controls]

    start_time = int(TIME_RESOLUTION*start_time)
    end_time = int(TIME_RESOLUTION*end_time)

    inputs = ops.sort(inputs + controls)

    # prompt is events up to start_time
    prompt = ops.pad(ops.clip(inputs, 0, start_time, clip_duration=False, seconds=False), start_time)
    if debug:
        print('Prompt')
        ops.print_tokens(prompt)

    # treat events beyond start_time as controls
    controls = ops.clip(inputs, start_time+1, ops.max_time(inputs, seconds=False), clip_duration=False, seconds=False)
    if debug:
        print('Future')
        ops.print_tokens(controls)

    z = [AUTOREGRESS]
    if debug:
        print('AR Mode')

    current_time = ops.max_time(prompt, seconds=False)
    if debug:
        print('Current time:', current_time)

    tokens = prompt
    with tqdm(range(end_time-start_time)) as progress:
        if controls:
            atime, adur, anote = controls[0:3]
            anticipated_tokens = controls[3:]
            anticipated_time = atime - TIME_OFFSET
        else:
            # nothing to anticipate
            anticipated_time = math.inf

        while True:
            new_token = add_token(model, z, tokens, top_p, max(start_time,current_time))
            new_time = new_token[0] - TIME_OFFSET
            if new_time >= end_time:
                break

            dt = new_time - current_time
            assert dt >= 0
            current_time = new_time

            # backfill anything that should have come before the new token
            while current_time >= anticipated_time:
                tokens.extend([atime, adur, anote])
                if debug:
                    note = anote - NOTE_OFFSET
                    instr = note//2**7
                    print('A', atime - TIME_OFFSET, adur - DUR_OFFSET, instr, note - (2**7)*instr)

                if len(anticipated_tokens) > 0:
                    atime, adur, anote = anticipated_tokens[0:3]
                    anticipated_tokens = anticipated_tokens[3:]
                    anticipated_time = atime - TIME_OFFSET
                else:
                    # nothing more to anticipate
                    anticipated_time = math.inf

            if debug:
                new_note = new_token[2] - NOTE_OFFSET
                new_instr = new_note//2**7
                new_pitch = new_note - (2**7)*new_instr
                print('C', new_time, new_token[1] - DUR_OFFSET, new_instr, new_pitch)

            tokens.extend(new_token)
            progress.update(dt)

    if anticipated_time != math.inf:
        tokens.extend([atime, adur, anote])

    return ops.sort(ops.unpad(tokens) + controls)
