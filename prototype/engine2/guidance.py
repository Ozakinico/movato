"""Soft sampling controls inside the Anticipatory decoder, using MIDI-GPT control utilities.

These modify the probability distribution, not the generated note timing after the fact.
Raw profile bypasses all musical preference weights. No hard-coded harmony sequences.
"""
import math
from vendor.midigpt_controls import pitch_shape_weight, resolve_pitch_allow_set, rhythm_grid_step_ticks


def profile_spec(profile):
    return {
        "raw": None,
        "calm": {"grid": "quarter", "grid_strength": .30, "duration": .55, "duration_strength": .25, "register": 64., "register_strength": .22, "polyphony": 3, "onsets": 3},
        "lead": {"grid": "eighth", "grid_strength": .26, "duration": .46, "duration_strength": .12, "register": 67., "register_strength": .12, "polyphony": 1, "onsets": 1},
        "balanced": {"grid": "eighth", "grid_strength": .20, "duration": .32, "duration_strength": .12, "register": 66., "register_strength": .12, "polyphony": 4, "onsets": 4},
        "drive": {"grid": "sixteenth", "grid_strength": .48, "duration": .16, "duration_strength": .42, "register": 69., "register_strength": .18, "polyphony": 4, "onsets": 4},
    }[profile]


class SamplingGuidance:
    def __init__(self, profile, bpm, allowed_programs=None, pitch_mask=None, *, register=None, articulation=None, tension=None, origin=0., tonal=None, density=None, flow=None, harmony=(), harmony_programs=(), program_priors=None, role_balance=0., role_targets=None, role_mix=0., phrase_shape=0.):
        if not math.isfinite(bpm) or bpm<=0:
            raise ValueError("invalid guide tempo")
        self.spec=profile_spec(profile)
        self.origin=origin
        self.register=register
        self.articulation=articulation
        self.tension=tension
        self.density=density
        self.flow=flow
        if tonal is not None and (len(tonal)!=2 or type(tonal[0]) is not int or not 0<=tonal[0]<=11 or tonal[1] not in ('major','minor')):
            raise ValueError('invalid tonal prior')
        self.tonal=tonal
        self.harmony=tuple(tuple(chord) for chord in harmony)
        if len(self.harmony)>8 or any(len(chord)!=3 or any(type(p) is not int or not 0<=p<12 for p in chord) for chord in self.harmony):
            raise ValueError('invalid harmony horizon')
        self.harmony_programs=tuple(harmony_programs)
        self.program_priors=dict(program_priors or {})
        if not math.isfinite(role_balance) or not 0<=role_balance<=4:
            raise ValueError("invalid role balance")
        if not math.isfinite(role_mix) or not 0<=role_mix<=1:
            raise ValueError("invalid role mixture")
        if not math.isfinite(phrase_shape) or not 0<=phrase_shape<=4:
            raise ValueError("invalid phrase shaping")
        self.role_mix=role_mix
        self.phrase_shape=phrase_shape
        self.role_balance=role_balance
        self.role_targets=dict(role_targets or {})
        if any(type(p) is not int or not 0<=p<128 or not math.isfinite(v) or v<=0 for p,v in self.role_targets.items()):
            raise ValueError("invalid role targets")
        if self.role_targets and abs(sum(self.role_targets.values())-1)>1e-6:
            raise ValueError("role targets must sum to one")
        for program,(lo,hi,bias) in self.program_priors.items():
            if type(program)!=int or not 0<=program<128 or not 0<=lo<=hi<=127 or not math.isfinite(bias) or abs(bias)>1:
                raise ValueError('invalid instrument prior')
        if any(type(p) is not int or not 0<=p<128 for p in self.harmony_programs):
            raise ValueError('invalid harmony programs')
        for value in (register,articulation,tension,density,flow):
            if value is not None and (not math.isfinite(value) or not 0<=value<=1):
                raise ValueError('continuous controls must be 0–1')
        self.bpm=bpm
        self.programs=None if allowed_programs is None else frozenset(allowed_programs)
        self.allowed=resolve_pitch_allow_set(pitch_mask)
        if self.allowed is not None and not self.allowed:
            raise ValueError("empty pitch mask")
        if self.programs is not None and (not self.programs or any(type(p) is not int or not 0<=p<=128 for p in self.programs)):
            raise ValueError("invalid allowed programs")
        self.cache={}

    def _balance(self,history):
        from collections import Counter
        from anticipation.config import TIME_RESOLUTION, MAX_PITCH
        from anticipation.vocab import TIME_OFFSET, NOTE_OFFSET, REST
        from live_context import balance_bias
        # Only generated notes in the current phrase count; past context
        # cannot predetermine the orchestration of the next phrase.
        origin=round(self.origin*TIME_RESOLUTION)+TIME_OFFSET
        counts=Counter((n-NOTE_OFFSET)//MAX_PITCH for t,n in zip(history[::3],history[2::3])
            if t>=origin and NOTE_OFFSET<=n<REST)
        return balance_bias(counts,self.role_targets,self.role_balance)

    def _role_mixture(self,logits,programs,history):
        """Redistribute pitched probability mass, retaining conditional pitch
        probabilities and all existing hard masks. REST/drums remain untouched.
        Apply only when recent material is dominated by one voice."""
        import torch
        from collections import Counter
        from anticipation.vocab import NOTE_OFFSET,REST
        from anticipation.config import MAX_PITCH
        if not self.role_mix or len(programs)<2:return
        recent=[(n-NOTE_OFFSET)//MAX_PITCH for n in history[2::3]
                if NOTE_OFFSET<=n<REST and (n-NOTE_OFFSET)//MAX_PITCH in self.role_targets][-32:]
        if len(recent)<6:return
        counts=Counter(recent)
        dominance=max(counts.values())/len(recent)
        # Full solo phrases are still possible; no instrument quota.
        mix=self.role_mix*min(1.,max(0.,(dominance-.55)/.45))
        if mix<=0:return
        positions=[j for j,p in enumerate(programs) if p in self.role_targets]
        if len(positions)<2:return
        blocks=logits[:len(programs)*MAX_PITCH].view(len(programs),MAX_PITCH)
        selected=blocks[positions]
        mass=torch.logsumexp(selected,dim=1)
        valid=torch.isfinite(mass)
        if int(valid.sum())<2:return
        total=torch.logsumexp(mass,dim=0)
        weights=mass.new_tensor([self.role_targets[programs[j]]/(1+counts.get(programs[j],0))**.5 for j in positions])
        weights=weights*valid
        weights=weights/weights.sum()
        current=(mass-total).exp()
        new=(1-mix)*current+mix*weights
        shift=torch.where(valid,new.log()+total-mass,torch.zeros_like(mass))
        blocks[positions]=selected+shift[:,None]

    def _shape(self,logits,slot,offset,prefix,history):
        """Soft beat-relative articulation and onset spacing. Never trim output."""
        import torch
        from anticipation.config import TIME_RESOLUTION
        from anticipation.vocab import TIME_OFFSET,DUR_OFFSET,NOTE_OFFSET,REST
        if not self.phrase_shape or not self.spec:return
        beat=TIME_RESOLUTION*60/self.bpm
        articulation=.5 if self.articulation is None else self.articulation
        flow=.5 if self.flow is None else self.flow
        density=.5 if self.density is None else self.density
        recent=[(t-TIME_OFFSET,d-DUR_OFFSET) for t,d,n in zip(history[::3],history[1::3],history[2::3])
                if NOTE_OFFSET<=n<NOTE_OFFSET+128*128][-24:]
        if slot==1:
            # Penalize excessively clipped notes more when legato is intended
            # and when short notes have become a repetitive pattern.
            threshold=beat*(.20-.12*articulation)*(.85+.3*flow)
            short=sum(d<threshold for _,d in recent)/len(recent) if recent else 0.
            strength=self.phrase_shape*(.4+.6*flow)*(1.0+short)
            key=('shape-duration',str(logits.device),logits.dtype)
            if key not in self.cache:
                ticks=torch.arange(len(logits),device=logits.device,dtype=logits.dtype)
                self.cache[key]=torch.clamp(1-ticks/max(1.,threshold),min=0.)**2
            logits-=strength*self.cache[key]
        elif slot==0 and len(recent)>=6:
            # Distinct attacks rather than chord size; keep same-onset chords
            # under the original polyphony constraint.
            last=recent[-1][0]
            attacks=len({t for t,_ in recent if last-beat<=t<=last})
            desired=2+6*density
            pressure=min(1.,max(0.,(attacks-desired)/max(1.,desired)))
            rel=last-offset
            width=max(1,round(beat*.25))
            lo=max(0,rel+1);hi=min(len(logits),rel+width+1)
            if pressure and hi>lo:
                gap=torch.arange(lo,hi,device=logits.device,dtype=logits.dtype)-rel
                logits[lo:hi]-=self.phrase_shape*pressure*(1-gap/(width+1))

    def __call__(self, logits, slot, offset, prefix, history=()):
        import torch
        from anticipation.config import TIME_RESOLUTION, MAX_TIME, MAX_DUR, MAX_INSTR, MAX_PITCH
        from anticipation.vocab import TIME_OFFSET,DUR_OFFSET,NOTE_OFFSET,REST
        if slot==0 and self.spec:
            grid={"unit":self.spec["grid"]}
            step=rhythm_grid_step_ticks(grid,round(TIME_RESOLUTION*60/self.bpm))
            # Offset is the absolute token time removed from the history buffer.
            t=torch.arange(MAX_TIME,device=logits.device)+offset-round(self.origin*TIME_RESOLUTION)
            off=(t%step)!=0
            logits[TIME_OFFSET:TIME_OFFSET+MAX_TIME]+=off.to(logits.dtype)*math.log(1-self.spec["grid_strength"])
            # Reject further pitched onsets at an already saturated onset.
            if history:
                last=max((t for t,d,n in zip(history[::3],history[1::3],history[2::3])
                          if NOTE_OFFSET<=n<REST),default=-1)
                count=sum(t==last and NOTE_OFFSET<=n<REST for t,d,n in zip(history[::3],history[1::3],history[2::3]))
                rel=last-offset-TIME_OFFSET
                if self.density is not None and 0<=rel<MAX_TIME:
                    # Soft near-onset preference: low density favors spacing, high density
                    # permits close attacks without forcing grid placement.
                    delta=torch.arange(MAX_TIME,device=logits.device)-rel
                    near=(delta>=0)&(delta<max(1,round(TIME_RESOLUTION*60/self.bpm*.45)))
                    logits[TIME_OFFSET:TIME_OFFSET+MAX_TIME]+=near.to(logits.dtype)*(.5*(self.density-.5))
                if count>=self.spec["onsets"] and 0<=rel<MAX_TIME-1:
                    logits[TIME_OFFSET+rel]=-math.inf
        elif slot==1 and self.spec:
            key=("duration",str(logits.device),logits.dtype)
            if key not in self.cache:
                sec=torch.arange(MAX_DUR,device=logits.device,dtype=logits.dtype)/TIME_RESOLUTION
                target=self.spec["duration"]*(108/self.bpm)
                if self.articulation is not None:
                    target*=1.5-.9*self.articulation
                if self.flow is not None:
                    target*=.75+.50*self.flow
                self.cache[key]=-torch.abs(torch.log((sec+.025)/(target+.025)))*self.spec["duration_strength"]
            logits[DUR_OFFSET:DUR_OFFSET+MAX_DUR]+=self.cache[key]
        elif slot==2 and (self.spec or self.allowed is not None or self.programs is not None):
            key=("pitch",str(logits.device),logits.dtype)
            if key not in self.cache:
                weights=[]
                for program in range(MAX_INSTR):
                    for pitch in range(MAX_PITCH):
                        if self.programs is not None and program not in self.programs:
                            weights.append(-math.inf)
                        elif program!=128 and self.allowed is not None and pitch not in self.allowed:
                            weights.append(-math.inf)
                        elif self.spec and program!=128:
                            mean=43 if 32<=program<=39 else self.spec["register"]
                            if self.register is not None and not 32<=program<=39:
                                mean=54+28*self.register
                            w=pitch_shape_weight({"type":"normal","mean":mean,"std":18},pitch)
                            tonal_weight=0.
                            if self.tonal is not None:
                                from composition import MAJOR,MINOR
                                root,mode=self.tonal
                                tonal_weight=.40*(MAJOR if mode=='major' else MINOR)[(pitch-root)%12]
                            instrument=0.
                            if program in self.program_priors:
                                lo,hi,bias=self.program_priors[program]
                                outside=max(0,lo-pitch,pitch-hi)
                                # A weak range preference, never a hard pitch mask.
                                instrument=bias-.065*outside
                            weights.append(math.log(max(1e-10,w))*self.spec["register_strength"]+tonal_weight+instrument)
                        else:
                            weights.append(0.)
                self.cache[key]=torch.tensor(weights,device=logits.device,dtype=logits.dtype)
            logits[NOTE_OFFSET:NOTE_OFFSET+MAX_INSTR*MAX_PITCH]+=self.cache[key]
            if self.spec and self.harmony and prefix:
                elapsed=(prefix[0]+offset-TIME_OFFSET)/TIME_RESOLUTION-self.origin
                slot_index=min(len(self.harmony)-1,max(0,int(elapsed*self.bpm/120)))
                pcs=self.harmony[slot_index]
                key=('harmony',pcs,str(logits.device),logits.dtype)
                if key not in self.cache:
                    self.cache[key]=torch.tensor([.30 if p%12 in pcs else 0. for p in range(MAX_PITCH)],device=logits.device,dtype=logits.dtype)
                for program in self.harmony_programs:
                    lo=NOTE_OFFSET+program*MAX_PITCH
                    logits[lo:lo+MAX_PITCH]+=self.cache[key]
            if self.spec and self.role_balance and prefix:
                for p,bias in self._balance(history).items():
                    lo=NOTE_OFFSET+p*MAX_PITCH
                    logits[lo:lo+MAX_PITCH]+=bias
            # Tension is a soft preference for upper/lower interval friction, not a key guess.
            if self.spec and self.tension is not None and history and prefix:
                onset=prefix[0]+offset
                active_pitches=[(n-NOTE_OFFSET)%MAX_PITCH for t,d,n in zip(history[::3],history[1::3],history[2::3])
                    if NOTE_OFFSET<=n<NOTE_OFFSET+128*MAX_PITCH and t<=onset<t+d-DUR_OFFSET]
                if active_pitches:
                    pc=torch.arange(MAX_PITCH,device=logits.device)
                    friction=torch.zeros(MAX_PITCH,device=logits.device,dtype=logits.dtype)
                    for p in active_pitches:
                        distance=(pc-p).abs()%12
                        friction+=((distance==1)|(distance==2)|(distance==6)|(distance==10)|(distance==11)).to(logits.dtype)
                    friction=friction/max(1,len(active_pitches))
                    logits[NOTE_OFFSET:NOTE_OFFSET+128*MAX_PITCH]+=(friction*(self.tension-.5)*.7).repeat(128)
            if self.spec and prefix:
                onset=prefix[0]+offset
                active=[n for t,d,n in zip(history[::3],history[1::3],history[2::3])
                        if NOTE_OFFSET<=n<REST and t<=onset<t+d-DUR_OFFSET]
                for n in set(active):
                    logits[n]=-math.inf
                pitched=sum(n<NOTE_OFFSET+128*MAX_PITCH for n in active)
                if pitched>=self.spec["polyphony"]:
                    logits[NOTE_OFFSET:NOTE_OFFSET+128*MAX_PITCH]=-math.inf
        if slot==0 and self.spec:self._shape(logits[TIME_OFFSET:TIME_OFFSET+MAX_TIME],0,offset,prefix,history)
        if slot==1 and self.spec:self._shape(logits[DUR_OFFSET:DUR_OFFSET+MAX_DUR],1,offset,prefix,history)
        if slot==2 and self.spec and prefix and self.role_mix:
            programs=tuple(sorted(self.role_targets if self.programs is None else self.programs))
            if programs:
                selected=torch.cat([logits[NOTE_OFFSET+p*MAX_PITCH:NOTE_OFFSET+(p+1)*MAX_PITCH] for p in programs])
                self._role_mixture(selected,programs,history)
                for j,p in enumerate(programs):
                    logits[NOTE_OFFSET+p*MAX_PITCH:NOTE_OFFSET+(p+1)*MAX_PITCH]=selected[j*MAX_PITCH:(j+1)*MAX_PITCH]
        return logits

    def compact(self, logits, slot, offset, prefix, history, programs):
        """Same constraints on legal rows only; no full-vocabulary scatter."""
        import torch
        from anticipation.config import TIME_RESOLUTION, MAX_TIME, MAX_DUR, MAX_PITCH
        from anticipation.vocab import TIME_OFFSET, DUR_OFFSET, NOTE_OFFSET, REST
        device, dtype = str(logits.device), logits.dtype
        if slot == 0 and self.spec:
            step=rhythm_grid_step_ticks({"unit":self.spec["grid"]},round(TIME_RESOLUTION*60/self.bpm))
            phase=(offset-round(self.origin*TIME_RESOLUTION))%step
            key=("grid",device,dtype,phase)
            if key not in self.cache:
                self.cache[key]=((torch.arange(MAX_TIME,device=logits.device)+phase)%step!=0).to(dtype)*math.log(1-self.spec["grid_strength"])
            logits+=self.cache[key]
            if history:
                onsets=[t for t,n in zip(history[::3],history[2::3]) if NOTE_OFFSET<=n<REST]
                last=max(onsets,default=-1)
                rel=last-offset-TIME_OFFSET
                if self.density is not None and 0<=rel<MAX_TIME:
                    end=min(MAX_TIME,rel+max(1,round(TIME_RESOLUTION*60/self.bpm*.45)))
                    logits[rel:end]+=.5*(self.density-.5)
                if onsets.count(last)>=self.spec["onsets"] and 0<=rel<MAX_TIME-1:
                    logits[rel]=-math.inf
        elif slot == 1 and self.spec:
            key=("duration",device,dtype)
            if key not in self.cache:
                sec=torch.arange(MAX_DUR,device=logits.device,dtype=dtype)/TIME_RESOLUTION
                target=self.spec["duration"]*(108/self.bpm)
                if self.articulation is not None:target*=1.5-.9*self.articulation
                if self.flow is not None:target*=.75+.50*self.flow
                self.cache[key]=-torch.abs(torch.log((sec+.025)/(target+.025)))*self.spec["duration_strength"]
            logits+=self.cache[key]
        elif slot == 2 and (self.spec or self.allowed is not None or self.programs is not None):
            key=("compact_pitch",device,dtype,programs)
            if key not in self.cache:
                # Use the reference implementation for static priors; build once
                # per phrase, then keep only the selected instrument rows.
                base=torch.zeros(REST+1,device=logits.device,dtype=dtype)
                self(base,2,offset,[],())
                self.cache[key]=torch.cat([base[NOTE_OFFSET+p*MAX_PITCH:NOTE_OFFSET+(p+1)*MAX_PITCH] for p in programs]+[base[REST:REST+1]])
            logits+=self.cache[key]
            if self.spec and prefix:
                onset=prefix[0]+offset
                active=[n for t,d,n in zip(history[::3],history[1::3],history[2::3])
                        if NOTE_OFFSET<=n<REST and t<=onset<t+d-DUR_OFFSET]
                pitched=[n for n in active if n<NOTE_OFFSET+128*MAX_PITCH]
                positions={p:j for j,p in enumerate(programs)}
                if self.role_balance:
                    for p,bias in self._balance(history).items():
                        if p in positions:
                            j=positions[p]*MAX_PITCH
                            logits[j:j+MAX_PITCH]+=bias
                if self.harmony:
                    elapsed=(onset-TIME_OFFSET)/TIME_RESOLUTION-self.origin
                    pcs=self.harmony[min(len(self.harmony)-1,max(0,int(elapsed*self.bpm/120)))]
                    key=("harmony",pcs,device,dtype)
                    if key not in self.cache:
                        self.cache[key]=torch.tensor([.30 if p%12 in pcs else 0. for p in range(MAX_PITCH)],device=logits.device,dtype=dtype)
                    for p in self.harmony_programs:
                        if p in positions:
                            j=positions[p]*MAX_PITCH
                            logits[j:j+MAX_PITCH]+=self.cache[key]
                if self.tension is not None and pitched:
                    # All friction intervals are invariant modulo an octave.
                    # A single vector transfer replaces per-active-note kernels.
                    pitches=[(n-NOTE_OFFSET)%MAX_PITCH for n in pitched]
                    friction=[sum(abs(p-q)%12 in (1,2,6,10,11) for q in pitches) for p in range(MAX_PITCH)]
                    weight=torch.tensor(friction,device=logits.device,dtype=dtype)/len(pitched)*(self.tension-.5)*.7
                    for j,p in enumerate(programs):
                        if p!=128:logits[j*MAX_PITCH:(j+1)*MAX_PITCH]+=weight
                for n in set(active):
                    p,pitch=divmod(n-NOTE_OFFSET,MAX_PITCH)
                    if p in positions:logits[positions[p]*MAX_PITCH+pitch]=-math.inf
                if len(pitched)>=self.spec["polyphony"]:
                    for j,p in enumerate(programs):
                        if p!=128:logits[j*MAX_PITCH:(j+1)*MAX_PITCH]=-math.inf
        if slot in (0,1) and self.spec:self._shape(logits,slot,offset,prefix,history)
        if slot==2 and self.spec and prefix:self._role_mixture(logits,programs,history)
        return logits
