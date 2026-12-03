"""Continuous complete-event commit, bounded context, no timed output blocks."""
from fractions import Fraction
from collections import ChainMap, OrderedDict
from copy import copy, deepcopy
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import torch
from .codec import render_atom
from .stream_data import StreamDataset,collate_stream
from .retry_sampling import RejectedEventTree,RetrySpaceExhausted
from .proven_guard import ProvenTokenGuard
from .generate import WindowSampler,_sample,_atom_heads,_new_guard,_check_window,_comfort,_action_sampling,_sampling_policy
from .audio_metadata import resolve_chart_metadata
from maichart.event_timing import EventPoint
from maichart.generation.event_compile import write_playable_chart
from maichart.composer.event_set_codec import _atoms


class RefreshContext(ValueError):pass


class _PlannedTokens(list):
    """Keep a sampled group's pre-layout readout with that specific proposal."""
    hand_probabilities = None


def _committed_readouts(points,records,make_sampler):
    result=[]
    for index,point in enumerate(points):
        entry=records.get(point.beat)
        previous=points[index-1] if index else None
        if entry is None or entry[0] is not point or entry[1]!=point.note_text or entry[2] is not previous:
            break
        result.append((*entry[3],'committed'))
    # An edit can change every subsequent hand. Replay both the pre-note
    # forecast and the actual post-note readout in bounded causal batches.
    while len(result)<len(points):
        start=len(result)
        replay=make_sampler(points[:start])
        tokens=[]; ends=[]
        for point in points[start:start+replay.dataset.refresh_events]:
            group=replay.codec.encode_points([point])
            if ends and (len(replay.prefix)+len(tokens)+len(group)>replay.max_tokens or
                         replay.dataset._evidence_v2() and point.beat>=replay.reference_refresh_beat):
                break
            tokens.extend(group)
            ends.append(len(replay.prefix)+len(tokens)-1)
        replay._logits(tokens)
        result.extend((*replay._read_committed_hands(i),'final_prefix_replay') for i in ends)
    return result


class RecoveryBudget:
    """Bound backtracking at one frontier, not successful repairs over a song."""
    def __init__(self, limit):
        self.limit=limit;self.used=0;self.frontier=Fraction(-1)
    @property
    def available(self):return self.used<self.limit
    def spend(self):self.used+=1
    def commit(self, beat):
        if beat<=self.frontier:return False
        self.frontier=beat;self.used=0
        return True
    def report(self):
        return dict(recovery_budget=self.limit,recovery_budget_scope='forward_progress_v2',
            recovery_used_at_frontier=self.used,furthest_committed_beat=str(self.frontier))


class GrammarDeadEnd(ValueError):
    def __init__(self,diagnostic):
        super().__init__('native_precheck_resampled_proposal' if diagnostic.get('reason')=='proven_conflict_replan'
                         else 'Component grammar has no legal continuation')
        self.diagnostic=diagnostic


class GridDurationRejected(ValueError):
    def __init__(self,beat,body,*,completed_atoms=(),pulse=None):
        super().__init__('grid_duration_outside_forward_bound')
        self.beat=beat
        self.body=body
        self.completed_atoms=tuple(completed_atoms)
        self.pulse=pulse

    def diagnostic(self):
        return dict(reason=str(self),beat=str(self.beat),duration_beats=self.body,
                    completed_atoms=list(self.completed_atoms),pulse=self.pulse)


def _layout_positions(codec, ids, start, stop):
    """Select the note tokens of completed events, preserving their timing."""
    layout_start = None
    for index in range(start, stop):
        if ids[index] == codec.phase_id:
            layout_start = index + 2
        elif ids[index] == codec.event_end_id and layout_start is not None:
            yield from range(layout_start, index)
            layout_start = None


def _duration_head_pulse(codec, atom):
    """Keep only the authored proposal's initial contact and head modifiers."""
    kind, pad, *suffix = (codec.tokens[token] for token in atom)
    if not pad.startswith('P:') or kind not in ('N:hold','N:touch_hold','N:slide'):
        return None
    modifiers=set()
    for token in suffix:
        if token in ('S:?', 'S:!', 'S:m'):
            return None
        if token in ('S:b','S:x','S:f'):
            modifiers.add(token[2:])
        elif token!='S:h':
            break
    order='bf' if kind=='N:touch_hold' else 'bx'
    return pad[2:]+''.join(flag for flag in order if flag in modifiers)


class EventSampler(WindowSampler):
    def __init__(self,model,dataset,song,points,device,rng,args,*,action_generator=None,history_exclude=(),
                 intent_options=None, review_context=None):
        self.progress=getattr(args,'_generation_progress',None)
        self.model=model;self.codec=dataset.codec;self.dataset=dataset;self.song=song
        self.device=device;self.generator=rng;self.temperature=args.temperature;self.top_p=args.top_p
        self.action_temperature,self.action_top_p,_=_action_sampling(args)
        self.action_generator=rng if action_generator is None else action_generator
        self.cursor=points[-1].beat if points else Fraction(0)
        context={'history_exclude':history_exclude,'reference_start':None} if history_exclude else {}
        item=dataset.build_stream(song,points,self.cursor,**context)
        self.reference=dict(cursor=str(self.cursor),shift=item.get('reference_shift'),score=item.get('reference_score'),
            checked_start=item.get('reference_checked_start'),checked_end=item.get('reference_checked_end'))
        if getattr(dataset, 'levare_stream', False):
            start = item.get('reference_start')
            self.reference['start_beat'] = None if start is None else str(start)
        self.reference_refresh_beat=math.floor(self.cursor)+dataset.window_beats
        if getattr(dataset, 'levare_stream', False):
            self.reference_refresh_beat, _ = dataset.trial_bounds(song, self.cursor, song.end_beat)
        self.prefix=item['input_ids'].tolist();self.anchors=list(item['anchors'])
        self.anchor_ids={a:i for i,a in enumerate(self.anchors)}
        self.local_anchor_ids = {a: i for i, a in enumerate(item['local_anchors'])}
        self.batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in collate_stream([item]).items()}
        if review_context is not None:
            self.batch['levare_review'] = review_context
        from .onset_readout import effective_strength
        self.batch['onset_strength'] = effective_strength(getattr(args,'onset_strength',None),
            getattr(model.config,'onset_readout_policy','off'))
        edit = getattr(song, 'curve_edit', None)
        self.batch['intensity_strength'] = edit.direct if edit is not None else getattr(args,'intensity_strength',1.)
        if edit is not None:
            self.batch['curve_edit'] = edit
        if 'curve_section_override' in self.batch:
            self.batch['curve_edit_key']=song.descriptor_cache.get('curve_edit_key')
        if hasattr(model,'hand_memory'):
            self.batch['use_hand_feedback']=not getattr(args,'no_hand_memory_feedback',False)
        if intent_options is not None:
            self.batch.update(intent_options)
        self.max_tokens=model.config.max_tokens;self.cache=model.encode_audio(self.batch)
        self._defer_forced_tokens=hasattr(model,'rewind_decode_cache')
        if intent_options is not None and 'intent_plan' not in intent_options:
            intent_options['intent_plan'] = self.cache.get('intent_plan')
        if getattr(model.config,'intensity_policy','off')!='off' and not hasattr(dataset,'intensity_profile'):
            if edit is not None:
                dataset.intensity_profile = edit.profile
            else:
                from .intensity import serialize,blend_profile
                dataset.intensity_profile=blend_profile(serialize(self.cache['curve_context'][0].expm1(),song,dataset.intensity_policy),
                    getattr(song,'intensity_input_profile',None),self.batch['intensity_strength'])
        self.retry_stats={};self._retry_scope=None
        self._fixed_retry_scope=None;self._fixed_retry_tree=None;self._retry_offset=0
        need_ranking_probabilities=getattr(args,'phrase_rank_policy',None) in ('comfort_v2','likelihood_veto_v1')
        need_probabilities=(need_ranking_probabilities or
            bool(getattr(args,'record_candidate_probabilities',False)) and getattr(args,'phrase_search','layout')!='event')
        self.record_probabilities=bool(need_probabilities and getattr(args,'candidates',2)>1
            and getattr(args,'_candidate_audit_active',True))
        self.last_probability_event=None;self._probability=None
        self._reset_query_buffers()
        self.args=args;self._active_guard=None;self._forward_cache=None
        self.condition_guidance=getattr(song,'_condition_guidance',None)
        self.reference_strength=getattr(args,'reference_strength',1.)
        self.recent_configuration_strength=getattr(args,'recent_configuration_strength',1.)
        self._reference_free=None
        self._layout_free=None
        if self.reference_strength!=1.:
            ref_end=self.prefix.index(self.codec.ref_id)+1
            if ref_end < len(self.prefix)-1 or self.reference['shift'] is not None:
                self._reference_free=self._without_reference(ref_end)
        if self.recent_configuration_strength!=1.:
            self._layout_free=self._without_recent_layout()
            if self._reference_free is not None:
                self._reference_free._layout_free=self._reference_free._without_recent_layout()

    def _reset_query_buffers(self):
        self._decoded_ids=();self._query_ids=()
        self._committed_query=None
        self._step_music=None
        self._clock_states=[];self._clocks=[]
        self._tiles=[];self._local_tiles=[];self._token_buffers=None
        if hasattr(self.model,'hand_memory') or getattr(self.dataset, 'levare_stream', False):
            from .hand_timeline import Timeline
            cursor = self.cursor if getattr(self.dataset, 'levare_stream', False) else None
            self._hand_timeline=Timeline(self.codec,self.song.clock,target_cursor=cursor)
            self._hand_buffer=None

    def _without_reference(self,ref_end):
        # Keep exactly the history/carry that survived the original token budget.
        # Both views read the same growing audio bank, with independent decoder KV.
        other=copy(self)
        other.prefix=[*self.prefix[:ref_end],self.codec.tgt_id]
        other.reference=dict(self.reference,shift=None,score=None)
        other.cache=ChainMap({'decode_state':None},self.cache)
        other.batch=dict(self.batch)
        if 'reference_trust' in other.batch:
            other.batch['reference_trust']=torch.zeros_like(other.batch['reference_trust'])
        for key in ('reference_evidence','paired_music_features'):
            if key in other.batch:
                other.batch[key]=torch.zeros_like(other.batch[key][:,:len(other.prefix)])
        other._reset_query_buffers()
        return other

    def _without_recent_layout(self):
        other = copy(self)
        other.cache = ChainMap({'decode_state':None}, self.cache)
        other._reference_free = other._layout_free = None
        start = self.prefix.index(self.codec.ctx_id) + 1
        stop = self.prefix.index(self.codec.ref_id, start)
        other._layout_prefix = frozenset(_layout_positions(self.codec, self.prefix, start, stop))
        other._layout_key = ()
        other._masked_layout = other._layout_prefix
        other._layout_mask = None
        other._reset_query_buffers()
        return other

    def _update_layout_mask(self, history):
        if history == self._layout_key:
            return
        start = len(self.prefix)
        positions = self._layout_prefix | frozenset(
            start + position for position in _layout_positions(self.codec, history, 0, len(history)))
        changed = self._masked_layout ^ positions
        if changed:
            # Earlier layers can already have read a newly masked event. Replay
            # from its first changed token and retain the still-valid KV prefix.
            boundary = min(changed)
            self.model.rewind_decode_cache(self.cache, boundary + 1)
            self._decoded_ids = self._decoded_ids[:boundary]
            if hasattr(self,'_hand_timeline'):
                del self._hand_timeline.states[boundary:]
            self._layout_mask = None
        self._masked_layout = positions
        self._layout_key = history

    def _configuration_logits(self, logits, target):
        reference = self._reference_free
        layout = self._layout_free
        history = tuple(target[:self.proposal_scope['target_prefix_length']]) if layout is not None else ()
        strength = self.recent_configuration_strength
        reference_strength = self.reference_strength
        apply_layout = layout is not None and (history or layout._layout_prefix)
        with_layout = logits
        if reference is not None:
            self.retry_stats['reference_action_queries'] = self.retry_stats.get('reference_action_queries', 0) + 1
            if not apply_layout or strength != 0.:
                with_layout = torch.lerp(reference._logits(target).float(), logits.float(), reference_strength)
        if not apply_layout:
            return with_layout

        # Blend both sources independently, skipping decodes with zero weight.
        if reference is None:
            masked = layout._logits(target, layout_history=history).float()
        else:
            masked = reference._layout_free._logits(target, layout_history=history).float()
            if reference_strength != 0.:
                masked = torch.lerp(masked, layout._logits(target, layout_history=history).float(), reference_strength)
        if strength == 0.:
            return masked
        return torch.lerp(masked, with_layout.float(), strength)

    def _forward_guard(self):
        guard=getattr(self,'_active_guard',None)
        policy=getattr(self.args,'forward_feasibility','balanced_v1') if hasattr(self,'args') else 'off'
        if guard is None or policy=='off' or not hasattr(guard,'prefix') or not hasattr(guard,'_markers'):
            return None
        tos_ms=getattr(self.args,'forward_tap_on_slide_ms',None)
        key=(id(guard),len(guard.prefix),guard.prefix[-1][0] if guard.prefix else None,policy,tos_ms)
        cached=getattr(self,'_forward_cache',None)
        if cached is not None and cached[0]==key:
            return cached[1]
        from .forward_feasibility import ForwardFeasibilityGuard
        fg=(ProvenTokenGuard(guard,self.codec,_check_window,self.retry_stats) if policy=='proven_v1' else
            ForwardFeasibilityGuard(guard,self.codec,song=self.song,policy=policy,forward_tap_on_slide_ms=tos_ms))
        self._forward_cache=(key,fg)
        return fg

    def _rewind(self,target):
        if self._at_committed_query(target):
            return
        self._committed_query=None
        for other in (getattr(self,'_reference_free',None), getattr(self,'_layout_free',None)):
            if other is not None:
                other._rewind(target)
        state=self.cache.get('decode_state') if self.cache is not None else None
        decoded=getattr(self,'_decoded_ids',())
        if state is None or not decoded:
            return super()._rewind(target)
        desired=(*self.prefix,*target)
        common=0
        for old,new in zip(decoded[:state['length']],desired):
            if old!=new:break
            common+=1
        # Retain all matching KV when new tokens follow. If the entire query
        # is already cached, replay its last token to obtain fresh logits.
        retained=min(common,max(0,len(desired)-1))
        self.model.rewind_decode_cache(self.cache,retained+1)
        self._decoded_ids=decoded[:self.cache['decode_state']['length']]

    def _at_committed_query(self,target):
        saved=getattr(self,'_committed_query',None)
        return (saved is not None and self.cache.get('decode_state') is saved[1]
                and saved[1]['length']==len(self.prefix)+len(target) and saved[0]==tuple(target))

    def committed_hands(self,target):
        self._rewind(target)
        logits=self._logits(target)
        # Closing this event also produced the raw distribution for opening
        # the next one. Its sampling temperature, grammar and RNG still apply.
        self._committed_query=(tuple(target),self.cache['decode_state'],logits)
        return self._read_committed_hands(len(self.prefix)+len(target)-1)
    def next(self,target,allowed,*,action=False,condition_greedy=False):
        if getattr(self,'progress',None) is not None:self.progress.pulse()
        if len(target)>=self.max_tokens//2:raise RefreshContext('Component budget reached inside next event')
        restart=getattr(self,'_restart_close',None)
        self._restart_close=None
        if not allowed and restart is None:
            scope=getattr(self,'proposal_scope',{})
            begin=scope.get('target_prefix_length',0)
            tokens=list(target[begin:])
            raise GrammarDeadEnd(dict(**scope,token_count=len(tokens),
                proposal_token_ids=tokens[-64:],proposal_tokens=[self.codec.tokens[i] for i in tokens[-64:]],
                allowed_token_count=0,context_cursor=str(self.cursor)))
        fixed_retry=bool(getattr(self,'_retry_offset',0))
        tree=self._fixed_retry_tree if fixed_retry else getattr(self,'_retry_tree',None)
        relative=target[len(self._retry_base):] if tree is not None else None
        capture_head=action and getattr(self,'_capture_hand',False) and target[-1] in self.codec.phases
        choices=allowed if fixed_retry else getattr(self,'_free_choices',allowed)
        if action:
            generator,temperature,top_p=self.action_generator,self.action_temperature,self.action_top_p
        else:
            generator,temperature,top_p=self.generator,self.temperature,self.top_p
        # Rank surviving complete timing branches even when the final draw is greedy.
        retry_temperature = 1. if condition_greedy and temperature == 0. else temperature
        if restart is not None:
            # Preserve the model's preference to stop adding notes. Route the
            # disallowed closure's mass to abandoning this proposal instead
            # of forcing additional fingers or denominator digits.
            allowed=(*allowed,restart)
            choices=allowed
        if (getattr(self,'_defer_forced_tokens',False) and getattr(self,'_retry_condition',False)
                and len(allowed)==1 and tuple(choices)==tuple(allowed) and not capture_head
                and restart is None and getattr(self,'_probability',None) is None):
            token=allowed[0]
            if tree is not None:
                tree.forced(relative,token,retry_temperature,self._retry_condition)
            # The next genuine choice processes the pending forced tokens in
            # one causal decode. No model probability or RNG draw is needed here.
            return token
        logits=tree.cached(relative) if tree is not None else None
        hand_key=(tree,tuple(relative)) if tree is not None and capture_head else None
        if (logits is None and fixed_retry and getattr(self,'_shared_time_prefix',None) is not None
                and getattr(self,'_reference_free',None) is None and getattr(self,'_layout_free',None) is None):
            # The layout scaffold changes allowed tokens and retry weights,
            # but the raw causal logits at an identical prefix are identical.
            source_prefix=(*self._shared_time_prefix,*relative)
            logits=self._retry_tree.cached(source_prefix)
            if logits is not None:
                if capture_head:hand_key=(self._retry_tree,source_prefix)
                self.retry_stats['shared_prefix_logits']=self.retry_stats.get('shared_prefix_logits',0)+1
        cache_miss=logits is None
        if logits is None:
            if getattr(self,'_retry_cache_dirty',False):self._rewind(target)
            logits=self._logits(target);self._retry_cache_dirty=False
            self.retry_stats['decoder_queries']=self.retry_stats.get('decoder_queries',0)+1
        else:
            self._retry_cache_dirty=True
            self.retry_stats['decoder_cache_hits']=self.retry_stats.get('decoder_cache_hits',0)+1
        if capture_head:
            # A retry tree stores logits only. Rebuild this one query if its
            # matching decoder state is absent, without consuming another draw.
            prior=getattr(self,'_proposal_hand',None)
            if not cache_miss and prior is not None and prior[0]==hand_key:
                self._current_hand_plan=prior[1]
            else:
                if not cache_miss:
                    self._rewind(target)
                    self._logits(target)
                self._current_hand_plan=self._read_hand_plan()
                self._proposal_hand=(hand_key,self._current_hand_plan)
        raw_logits=logits
        grammar=getattr(self,'_audit_grammar',None) or getattr(self,'_free_choices',allowed)
        if action and cache_miss and (getattr(self,'_reference_free',None) is not None
                                      or getattr(self,'_layout_free',None) is not None):
            logits=self._configuration_logits(logits,target)
        guidance=getattr(self,'condition_guidance',None)
        guided=guidance.apply(logits,choices,target[self.proposal_scope['target_prefix_length']:],
            action=action,temperature=temperature,nearby=getattr(self,'_peak_context',None)) if guidance is not None else logits
        if (getattr(getattr(self,'args',None),'eos_suppression',False)
                and self.codec.eos_id in allowed and self.codec.at_id in allowed):
            after = Fraction(self.proposal_scope['after'])
            elapsed = max(0., self.song.clock.at(after)) if after >= 0 else 0.
            remaining = self.song.audio.duration_sec - elapsed
            # Keep EOS legal and taper its logit bias to zero in the final 8 seconds.
            penalty = 5. * min(1., max(0., (remaining - 8.) / 16.))
            if penalty:
                guided = guided.float().clone()
                guided[self.codec.eos_id] -= penalty
        if tree is not None:
            logits=tree.remember(relative,choices,raw_logits,temperature=retry_temperature,guided_logits=guided)
            if self._retry_condition:
                logits,allowed,scaled=tree.condition(relative,allowed,retry_temperature)
                if scaled:
                    self.retry_stats['conditioned_draws']=self.retry_stats.get('conditioned_draws',0)+1
                    temperature=1. if temperature else 0.
        else:
            logits=guided
        if restart is not None and restart in allowed:
            retry_action=logits.numel()
            logits=torch.cat((logits,logits[restart:restart+1]))
            allowed=tuple(retry_action if t==restart else t for t in allowed)
            token=_sample(logits,allowed,generator,temperature,top_p)
            if token==retry_action:
                if tree is not None:tree.reject([*relative,restart])
                self.retry_stats['preclose_replans']=self.retry_stats.get('preclose_replans',0)+1
                raise GrammarDeadEnd(dict(**self.proposal_scope,reason='proven_conflict_replan'))
        else:
            token=_sample(logits,allowed,generator,temperature,top_p)
        if getattr(self,'_probability',None) is not None:
            self._probability.record(raw_logits,token,grammar,role='configuration' if action else 'timing',
                proposal_logits=logits,allowed=allowed,temperature=temperature,top_p=top_p)
        return token
    def _logits(self,target,*,all_new=False,layout_history=None):
        if not all_new and layout_history is None and self._at_committed_query(target):
            return self._committed_query[2]
        self._committed_query=None
        if layout_history is not None:
            self._update_layout_mask(layout_history)
        ids=(*self.prefix,*target)
        retained=min(len(ids),len(self._query_ids))
        # Input buffers follow the most recent query. The KV cache may have
        # rewound independently to an earlier prefix.
        if ids[:retained]!=self._query_ids[:retained]:
            retained=next(i for i in range(retained) if ids[i]!=self._query_ids[i])
        initial=self._clock_states[retained-1] if retained else (0.,'',False)
        new_states=list(self.codec.clock_states(ids[retained:],self.cursor,initial=initial))
        new_clocks=[state[0] for state in new_states]
        beats=[math.floor(t) for t in new_clocks]
        missing=sorted(set(beats)-self.anchor_ids.keys())
        shared_audio=getattr(self.dataset,'local_audio_block_beats',1)!=1
        if missing and not shared_audio:
            self._append_single_beat_tiles(missing)
        elif missing:
            local_missing = sorted({self.dataset.local_anchor(a) for a in missing} - self.local_anchor_ids.keys())
            if local_missing:
                tiles = [self.dataset.tile(self.song, a, include_beat_features=False) for a in local_missing]
                local_batch = {k: torch.stack([t[k] for t in tiles]).to(self.device) for k in tiles[0]}
                local_batch['tile_owner'] = torch.zeros(len(tiles), dtype=torch.long, device=self.device)
                keep = torch.ones(1, dtype=torch.bool, device=self.device)
                for key, value in self.model.encode_local_audio(local_batch, keep).items():
                    self.cache[key] = torch.cat((self.cache[key], value), dim=0)
                for anchor in local_missing:
                    self.local_anchor_ids[anchor] = len(self.local_anchor_ids)
            beat_batch = {k: v.to(self.device) for k, v in self.dataset.beat_features(self.song, missing).items()}
            beat_batch['onset_strength'] = self.batch['onset_strength']
            for key, value in self.model.encode_beat_features(beat_batch).items():
                self.cache[key] = torch.cat((self.cache[key], value), dim=0)
            self._append_writing_context(beat_batch,len(missing))
        for a in missing:
            self.anchor_ids[a] = len(self.anchors)
            self.anchors.append(a)
        self._clock_states[retained:]=new_states
        self._clocks[retained:]=new_clocks
        self._tiles[retained:]=[self.anchor_ids[beat] for beat in beats]
        if shared_audio:
            self._local_tiles[retained:]=[self.local_anchor_ids[self.dataset.local_anchor(t)] for t in new_clocks]
            local_tiles=self._local_tiles
        else:
            local_tiles=self._tiles
        if self._token_buffers is None or self._token_buffers[0].size(1)<len(ids):
            shape=(1,max(self.max_tokens,len(ids)))
            self._token_buffers=(torch.empty(shape,dtype=torch.long,device=self.device),
                torch.empty(shape,dtype=torch.float32,device=self.device),
                torch.ones(shape,dtype=torch.bool,device=self.device))
            if layout_history is not None:
                self._layout_mask = None
            upload_start=0
        else:
            upload_start=retained
        token_ids,token_beats,token_mask=self._token_buffers
        if layout_history is not None:
            if self._layout_mask is None:
                self._layout_mask = torch.ones_like(token_mask)
                indices = torch.tensor(sorted(self._masked_layout), device=self.device, dtype=torch.long)
                self._layout_mask.index_fill_(1, indices, False)
            token_mask = self._layout_mask
        clocks=self._clocks
        if upload_start+1==len(ids):
            token_ids[0,upload_start].fill_(ids[-1])
            token_beats[0,upload_start].fill_(clocks[-1])
        elif upload_start<len(ids):
            token_ids[0,upload_start:len(ids)]=torch.tensor(ids[upload_start:],device=self.device)
            token_beats[0,upload_start:len(ids)]=torch.tensor(clocks[upload_start:],dtype=torch.float32,device=self.device)
        self._query_ids=ids
        query={**self.batch,'input_ids':token_ids[:,:len(ids)],'token_beats':token_beats[:,:len(ids)],
            'token_mask':token_mask[:,:len(ids)],'tile_ids_cpu':[self._tiles],'local_tile_ids_cpu':[local_tiles]}
        state=self.cache.get('decode_state') if not self.model.training and not torch.is_grad_enabled() else None
        start=int(state['length']) if state and state['length']<len(ids) else 0
        if state and start>=len(self.prefix) and start+1==len(ids):
            query['single_step_token']=ids[-1]
            query['single_step_clock']=clocks[-1]
        if hasattr(self,'_hand_timeline'):
            retained_hand=min(retained,len(self._hand_timeline.states))
            if self._hand_buffer is None or self._hand_buffer.size(1)<len(ids):
                from .hand_timeline import WIDTH
                self._hand_buffer=torch.empty((1,max(self.max_tokens,len(ids)),WIDTH),dtype=torch.int32,device=self.device)
                retained_hand=0
            mask=self._masked_layout if layout_history is not None else frozenset()
            new_rows=self._hand_timeline.extend(ids,retained_hand,mask)
            if len(new_rows):
                self._hand_buffer[0,retained_hand:len(ids)].copy_(torch.from_numpy(new_rows),non_blocking=True)
            query['hand_timeline']=self._hand_buffer[:,start:len(ids)]
            query['hand_timeline_start']=start
        query.update(self._music_inputs(clocks,start,query.get('single_step_clock')))
        query.update(curve_query_start=start,reference_evidence_start=start,paired_music_start=start)
        if getattr(self.dataset,'onset_readout_policy','off') != 'off':
            phase_id=self.codec.ids['[PHASE]']
            query['phase_queries_cpu']=[(0,pos,self._tiles[pos]) for pos in range(start,len(ids)) if ids[pos]==phase_id]
        logits=self.model.decode(query,self.cache)[0]
        self._decoded_ids=ids
        return logits if all_new else logits[-1]

    def _music_inputs(self,clocks,start,step_clock):
        # The beat does not advance between the components of a note. Each
        # sampler owns its reference selection and its one reusable audio row.
        if step_clock is not None and self._step_music is not None and self._step_music[0]==step_clock:
            return self._step_music[1]
        result={}
        if getattr(self.dataset,'intensity_policy','off')!='off':
            from .intensity import query_indices
            result.update({k:v[None].to(self.device) for k,v in query_indices(self.song,clocks[start:],self.dataset.intensity_policy).items()})
        boundary=max(start,len(self.prefix))
        if self.dataset._evidence_v2():
            from .rhythm_structure import local_evidence
            pieces=[]
            if start<len(self.prefix):pieces.append(self.batch['reference_evidence'][:,start:len(self.prefix)])
            if boundary<len(clocks):
                values=local_evidence(self.dataset._profile(self.song),clocks[boundary:],self.reference['shift'],
                    start=math.floor(self.cursor)-4,end=self.reference_refresh_beat)
                pieces.append(torch.as_tensor(values,device=self.device)[None])
            result['reference_evidence']=torch.cat(pieces,1)
        if self.dataset._paired_music():
            from .music_evidence import paired_music_features
            pieces=[]
            if start<len(self.prefix):pieces.append(self.batch['paired_music_features'][:,start:len(self.prefix)])
            if boundary<len(clocks):
                values=paired_music_features(self.dataset._profile(self.song),clocks[boundary:],self.reference['shift'],
                    start=math.floor(self.cursor)-4,end=self.reference_refresh_beat)
                pieces.append(torch.as_tensor(values,device=self.device)[None])
            result['paired_music_features']=torch.cat(pieces,1)
        if step_clock is not None:
            self._step_music=(step_clock,result)
        return result

    def _read_hand_plan(self):
        state = self.cache['decode_state']
        return state['hand']['plan'][0, state['length']-1].detach().float().clone().add_(.5)

    def _read_committed_hands(self,index):
        from . import hand_timeline as tl
        state=self.cache['decode_state']
        snap=self._hand_timeline.states[index]
        facts=dict(holds=snap.row[tl.N_HOLD],pending_slides=snap.row[tl.WAIT],active_slides=snap.row[tl.TRACE],
                   sustains=[dict(pad=tl.PADS[pad-1] if pad else None,end_second=end,
                                  trace_second=None if pad else trace) for pad,trace,end,_,_ in snap.active])
        for name,col in (('previous_second',tl.PREVIOUS),('return_second',tl.RETURN)):
            if snap.row[col]:
                facts[name]=self._hand_timeline.states[snap.row[col]-1].second
        return (state['hand']['plan'][0,index].detach().float().clone().add_(.5),
                state['hand_memory']['logits'][0,index].detach().float().clone(),snap.row,facts)

    def _append_single_beat_tiles(self, missing):
        tiles = [self.dataset.tile(self.song, anchor) for anchor in missing]
        query = {
            key: torch.stack([tile[key] for tile in tiles]).to(self.device)
            for key in tiles[0] if not key.startswith('onset_')
        }
        query['tile_owner']=torch.zeros(len(missing),dtype=torch.long,device=self.device)
        query['onset_strength']=self.batch['onset_strength']
        if 'onset_audio' in tiles[0]:
            from .onset_readout import collate_tiles
            onset = collate_tiles([{k: v[None] for k, v in tile.items() if k.startswith('onset_')} for tile in tiles])
            query.update({k: v.to(self.device) for k, v in onset.items()})
        # Only these beat-local values are appended. The song memory,
        # conditions and intensity plan remain valid across the context.
        keep=torch.ones(1,dtype=torch.bool,device=self.device)
        encoded=self.model.encode_local_audio(query,keep)
        encoded.update(self.model.encode_beat_features(query))
        for key,value in encoded.items():
            self.cache[key]=torch.cat((self.cache[key],value),dim=0)
        self._append_writing_context(query,len(missing))

    def _append_writing_context(self,batch,count):
        if not hasattr(self.model,'local_writing'):
            return
        batch['writing_owner']=torch.zeros(count,dtype=torch.long,device=self.device)
        batch['condition']=self.batch['condition']
        for key,value in self.model.local_writing.plan(self.cache['song'],batch).items():
            self.cache[key]=torch.cat((self.cache[key],value),dim=0)
    def _forced_time_probability(self,target,tokens,after,end):
        if self._probability is None:return
        # _rewind leaves the last prefix token live. A single incremental pass
        # obtains every forced-time conditional, including the phase readout.
        values=self._logits(target+tokens[:-1],all_new=True)[-len(tokens):]
        if len(values)!=len(tokens):raise RuntimeError('Forced-time probability prefix is incomplete')
        for index,(token,logits) in enumerate(zip(tokens,values)):
            self._probability.record(logits,token,self.codec.time_choices(tokens[:index],after,end),
                role='timing',forced=True)
    def _finish_probability(self):
        self.last_probability_event=self._probability
    def reject_free(self,ids):
        tree=getattr(self,'_retry_tree',None)
        return tree.reject(ids) if tree is not None else False
    def reject(self,ids):
        offset=getattr(self,'_retry_offset',0)
        if not offset:return self.reject_free(ids)
        if list(ids[:offset])!=self._retry_base[-offset:]:return False
        return self._fixed_retry_tree.reject(ids[offset:])
    def _time_beat(self, time):
        split = time.index(self.codec.phase_id)
        whole = int(''.join(self.codec.digits[i] for i in time[1:split]))
        return self.codec.beat_at_phase(whole, time[-1])

    def _sample_time(self, target, after, end, bounds, fg, *, review_stop=False):
        lower, upper = bounds if bounds else (after, end)
        opening_floor = getattr(getattr(self, 'song', None), 'first_event_after', -1)
        aligned = self.codec.opening_onset
        at_silence_boundary = (bounds is None and 0 <= opening_floor == lower < upper
                               and (aligned is None or not lower < aligned[1] < upper))
        if at_silence_boundary:
            boundary_beat = math.floor(lower)
            boundary_prefix = self.codec._time(Fraction(boundary_beat))[:-1]
        else:
            boundary_prefix = None
        reselecting = False
        time = []
        while not time or time[-1] not in self.codec.phases:
            choices = self.codec.time_choices(time, lower, upper)
            self._audit_grammar = self.codec.time_choices(time, after, end) if bounds and self._probability else choices
            allowed = fg.filter_time_choices(choices,time,lower,upper) if fg is not None else choices
            if not time and not review_stop and (bounds or reselecting or not getattr(self,'retry_allow_eos',True)) and self.codec.at_id in choices:
                allowed = tuple(t for t in allowed if t != self.codec.eos_id)
            draw_choices = allowed
            if time == boundary_prefix:
                # The first audible beat may contain both silent and audible
                # phases. Let the model propose its usual phase first, so a
                # credible pickup survives. If there is nowhere else to put
                # the onset, sample directly among the legal phases.
                next_beat_floor = boundary_beat + self.codec._phase_order[-1]
                later = self.codec.time_choices([], next_beat_floor, upper)
                if fg is not None and self.codec.at_id in later:
                    later = fg.filter_time_choices(later, [], next_beat_floor, upper)
                if self.codec.at_id in later:
                    before_boundary = Fraction(boundary_beat - 1)
                    draw_choices = self.codec.time_choices(time, before_boundary, upper)
                    self._audit_grammar = draw_choices
                    if fg is not None:
                        draw_choices = fg.filter_time_choices(draw_choices, time, before_boundary, upper)
            self._free_choices = draw_choices
            if at_silence_boundary:
                token = self.next(target + time, draw_choices, condition_greedy=True)
            else:
                token = self.next(target + time, draw_choices)
            if token not in allowed and time == boundary_prefix:
                # Close only this integer beat. Its decimal extensions stay
                # available, with the original probability of reaching them.
                self._retry_tree.reject(time)
                self.retry_stats['opening_silence_replans'] = self.retry_stats.get('opening_silence_replans', 0) + 1
                self._rewind(target)
                if self._probability is not None:
                    self._probability = type(self._probability)()
                time = []
                reselecting = True
                continue
            time.append(token)
            if token == self.codec.eos_id:
                break
        return time

    def propose(self,target,after,end,fixed=None,*,review_bounds=None,review_stop=False):
        opening_floor=getattr(getattr(self,'song',None),'first_event_after',Fraction(-1))
        after=max(after,opening_floor)
        if review_bounds is not None and review_bounds[0]<opening_floor:
            review_bounds=opening_floor,review_bounds[1]
        if fixed is not None and fixed.beat<=opening_floor:
            raise ValueError('Fixed onset is inside leading digital silence')
        self._capture_hand = hasattr(getattr(self, 'model', None), 'hand_plan')
        self._current_hand_plan = None
        if getattr(self,'record_probabilities',False):
            from .probability_audit import EventProbability
            self._probability=EventProbability()
        else:self._probability=None
        self.last_probability_event=None
        self._audit_grammar=None
        self._restart_close=None
        self.proposal_scope=dict(after=str(after),audio_end_beat=str(end),target_prefix_length=len(target),
            fixed_beat=str(fixed.beat) if fixed is not None else None)
        scope=(tuple(target),after,end) if review_bounds is None else (tuple(target),after,end,review_bounds,review_stop)
        self._retry_offset=0;self._retry_base=list(target)
        self._retry_cache_dirty=False;self._retry_condition=True
        if fixed is not None:
            # An audited scaffold reads the final prefix token again along
            # with every forced timing token in a single multi-token query.
            self._committed_query=None
        self._rewind(target)
        fg=self._forward_guard()
        # A compact Tap such as "12" is one text atom but two note heads.
        wanted=None if fixed is None or getattr(fixed,'beat_only',False) else len(_atom_heads(fixed.note_text))
        if fixed is None:
            if scope!=getattr(self,'_retry_scope',None):
                self._retry_tree=RejectedEventTree();self._retry_scope=scope
                self._gap_bounds=None
            guidance=getattr(self,'condition_guidance',None)
            if guidance is not None:
                self._peak_context=guidance.timing(after,end)
            bounds = review_bounds if review_bounds is not None else getattr(self,'_gap_bounds',None)
            time = self._sample_time(target, after, end, bounds, fg, review_stop=review_stop)
            recovery = getattr(self, 'gap_recovery', None)
            if recovery is not None and bounds is None:
                proposed = None if time == [self.codec.eos_id] else self._time_beat(time)
                prefix = getattr(self._active_guard,'prefix', ())
                occupied = max((finish for _, _, finish, sustained in prefix if sustained), default=0.)
                bounds = recovery.window(after, proposed, end, occupied)
                if bounds:
                    choices = self.codec.time_choices([], *bounds)
                    available = fg.filter_time_choices(choices, [], *bounds) if fg is not None else choices
                    if self.codec.at_id in available:
                        recovery.record(after, proposed, bounds, end)
                        self._gap_bounds = bounds
                        self._retry_tree = RejectedEventTree()
                        self._rewind(target)
                        if self._probability is not None:
                            self._probability = EventProbability()
                        time = self._sample_time(target, after, end, bounds, fg)
            if time==[self.codec.eos_id]:
                self._finish_probability()
                return time
        else:
            time=self.codec._time(fixed.beat)
            self._shared_time_prefix=tuple(time) if scope==getattr(self,'_retry_scope',None) else None
            fixed_scope=(*scope,fixed.beat,wanted)
            if fixed_scope!=getattr(self,'_fixed_retry_scope',None):
                self._fixed_retry_tree=RejectedEventTree();self._fixed_retry_scope=fixed_scope
            self._retry_offset=len(time);self._retry_base.extend(time)
            self._forced_time_probability(target,time,after,end)
        event_beat=fixed.beat if fixed is not None else self._time_beat(time)
        proven=isinstance(fg,ProvenTokenGuard)
        out=_PlannedTokens(time) if self._capture_hand or proven else list(time)
        used=set();atom=[];count=0;completed_atoms=[]
        while True:
            rejected_closures=[]
            if not atom:
                if wanted is not None and count==wanted:
                    if proven and fg.transition(event_beat,completed_atoms) is None:
                        self.reject(out)
                        raise GrammarDeadEnd(dict(**self.proposal_scope,reason='proven_fixed_event_conflict'))
                    if self._probability is not None:
                        if getattr(self,'_retry_cache_dirty',False):self._rewind(target+out)
                        logits=self._logits(target+out)
                        self._retry_cache_dirty=False
                        self._probability.record(logits,self.codec.event_end_id,
                            (*self.codec.kind_ids,self.codec.event_end_id),role='configuration',forced=True)
                    self._finish_probability()
                    if self._capture_hand:out.hand_probabilities=self._current_hand_plan
                    out.append(self.codec.event_end_id)
                    if proven:self._bind_transition(out,fg,event_beat,completed_atoms)
                    return out
                uncond_free=tuple(self.codec.kind_ids)+((self.codec.event_end_id,) if count else ())
                uncond_allowed=tuple(self.codec.kind_ids)+((self.codec.event_end_id,) if count and wanted is None else ())
                self._audit_grammar=uncond_free
                if fg is not None:
                    atoms_tuple=tuple(completed_atoms)
                    if proven and wanted is not None:
                        free_filtered=allowed=uncond_allowed
                    else:
                        free_filtered=fg.filter_atom_start_choices(uncond_free,event_beat,atoms_tuple)
                        allowed=(free_filtered if uncond_free==uncond_allowed else
                                 fg.filter_atom_start_choices(uncond_allowed,event_beat,atoms_tuple))
                    if not proven and not allowed and wanted is None and count and self.codec.event_end_id in uncond_free:
                        allowed=(self.codec.event_end_id,)
                    if proven and wanted is None and count and self.codec.event_end_id not in allowed:
                        self._restart_close=self.codec.event_end_id
                    self._free_choices=free_filtered if free_filtered else uncond_free
                else:
                    allowed=uncond_allowed
                    self._free_choices=uncond_free
            else:
                uncond_next=self._head_choices(self.codec.allowed_atom_next(atom),atom,used)
                self._audit_grammar=uncond_next
                free_next=fg.filter_atom_next_choices(
                    uncond_next,atom,event_beat,tuple(completed_atoms),
                    rejected_closures=rejected_closures,
                ) if fg is not None else uncond_next
                # Sample an out-of-bounds close as a rejection. Masking it here
                # would transfer that probability to additional digits.
                if proven and rejected_closures:
                    self._restart_close=rejected_closures[0]
                else:
                    free_next=(*free_next,*rejected_closures)
                self._free_choices=free_next
                allowed=free_next
                if wanted is not None and self.codec.tokens[atom[0]]=='N:tap':
                    positions=sum(self.codec.tokens[t].startswith('P:') for t in atom)
                    if count+positions>=wanted:
                        allowed=tuple(t for t in allowed if not self.codec.tokens[t].startswith('P:'))
                    elif proven and count+positions+1==wanted:
                        allowed=fg.filter_last_tap(allowed,atom,event_beat,completed_atoms)
                if proven and wanted is not None and self.codec.end_note_id in allowed:
                    text=render_atom([self.codec.tokens[t] for t in atom])
                    if count+len(_atom_heads(text))==wanted and fg.transition(event_beat,(*completed_atoms,text)) is None:
                        allowed=tuple(t for t in allowed if t!=self.codec.end_note_id)
                        self._restart_close=self.codec.end_note_id
            if proven and not allowed and self._restart_close is None:
                self.reject(out)
            token=self.next(target+out,allowed,action=True);out.append(token)
            if token in rejected_closures:
                self.reject(out)
                self.retry_stats['grid_duration_rejections']=self.retry_stats.get('grid_duration_rejections',0)+1
                body=''.join(self.codec.tokens[t][2:] for t in atom if self.codec.tokens[t].startswith('V:'))
                raise GridDurationRejected(event_beat,body,completed_atoms=completed_atoms,
                                           pulse=_duration_head_pulse(self.codec,atom))
            if token==self.codec.event_end_id:
                self._finish_probability()
                if self._capture_hand:out.hand_probabilities=self._current_hand_plan
                if proven:self._bind_transition(out,fg,event_beat,completed_atoms)
                return out
            atom.append(token)
            if token==self.codec.end_note_id:
                rendered=render_atom([self.codec.tokens[t] for t in atom])
                completed_atoms.append(rendered)
                heads=_atom_heads(rendered)
                used.update(heads);atom=[];count+=len(heads)

    @staticmethod
    def _bind_transition(ids,fg,beat,atoms):
        from .phrase_search import CheckedEvent
        point=EventPoint(beat,'/'.join(atoms))
        ids.checked_transition=CheckedEvent(point,tuple(ids),expected_guard=fg.guard,checked_guard=fg.transition(beat,atoms))


def restore_prefix(points,tempo,clock,duration,failed_beat,conflict_sources=(),*,rejected=(),guard_options=None):
    """Restore committed state, checking any changed suffix with a fresh trial."""
    from maichart.generation.sustain_state import SustainStateIndex
    confirmed=set(map(Fraction,conflict_sources)) & {p.beat for p in points}
    if confirmed:source=max(confirmed);reason='latest_native_conflicting_event'
    else:
        state=SustainStateIndex(points,tempo,clock.seconds[0]);second=clock.at(failed_beat)
        sources=[Fraction(m['source_beat']) for m in state._candidate_markers(second)
            if m['source_beat']<=failed_beat and float(m['end_second'])>second
            and m.get('type') in ('hold','touch_hold','slide','wifi')]
        if not sources:return None
        source=min(sources);reason='active_sustained_event'
    # Native reports identify a judged note, not every contributing action.
    # Before revoking that old source, see whether removing a later event alone
    # resolves an actual failed continuation while retaining the other events.
    # The bounded suffix probes share one prefix replay, never re-run the model.
    lower=max(next(i for i,p in enumerate(points) if p.beat==source)+1,len(points)-8)
    witnesses=[];seen=set()
    for point,details in rejected:
        key=(point.beat,point.note_text)
        if details and point.beat>points[-1].beat and key not in seen:
            witnesses.append(point);seen.add(key)
        if len(witnesses)==4:break
    if lower<len(points) and witnesses:
        base=_new_guard(tempo,clock.seconds[0],duration,guard_options=guard_options);states={}
        for i,point in enumerate(points):
            if i>=lower:states[i]=deepcopy(base)
            # Report mode can have committed physical conflicts in this history.
            base.commit(point)
        checks=0
        for i in range(len(points)-1,lower-1,-1):
            for witness in witnesses:
                checks+=1
                trial,_=_check_window(states[i],[*points[i+1:],witness])
                if trial is not None:
                    return points[:i],states[i],dict(source_beat=str(points[i].beat),
                        revoked_events=len(points)-i,reason='latest_verified_conflict_contributor',
                        reported_source_beats=[str(b) for b in sorted(confirmed)],
                        witness=dict(beat=str(witness.beat),note_text=witness.note_text),
                        native_counterfactual_checks=checks,
                        removed_points=[dict(beat=str(p.beat),note_text=p.note_text) for p in points[i:]])
    kept=[p for p in points if p.beat<source]
    if len(kept)==len(points):return None
    guard=_new_guard(tempo,clock.seconds[0],duration,guard_options=guard_options)
    for point in kept:
        guard.commit(point)
    return kept,guard,dict(source_beat=str(source),revoked_events=len(points)-len(kept),reason=reason,
        removed_points=[dict(beat=str(p.beat),note_text=p.note_text) for p in points[len(kept):]])


def generate_continuous(model,audio,audio_path,tempo,first,timing_report,condition,known,condition_report,args,rng,device,end,*,checkpoint_info=None):
    from .data import ComposerV2Song,_beats_at_seconds
    from maichart.tempo_clock import TempoClock
    config=model.config;clock=TempoClock(tempo,first)
    levare = getattr(config, 'family', None) == 'levare_v1'
    raw_difficulty=getattr(args,'difficulty',None)
    chart_meta=resolve_chart_metadata(audio_path,level=args.level,
        title=getattr(args,'title',None),artist=getattr(args,'artist',None),
        designer=getattr(args,'designer',None),difficulty=5 if raw_difficulty is None else raw_difficulty,
        default_designer='ChroMAI Levare' if levare else 'Composer v2 continuous')
    from .generation_progress import get_progress
    progress=get_progress(args)
    progress.update(force=True,stage='encoding_audio',audio_duration_sec=float(audio.duration_sec))
    from .phrase_search import settings as phrase_settings,trial_search,attach_candidate_content,checked_event_guard,rank,rank_policy
    from .configuration_recovery import ConfigurationRecovery
    phrase_mode,phrase_beats,phrase_commit_beats=phrase_settings(args)
    event_rank_policy=rank_policy(args)
    if getattr(args,'record_candidate_probabilities',False):
        audit_path=Path(args.output).resolve().with_suffix('.candidate_audit.jsonl')
        audit_path.parent.mkdir(parents=True,exist_ok=True);audit_path.write_text('',encoding='utf-8')
    from .exhaustion import (
        resolve_policy, admit_physical_conflict, conflict_assessment, downgrade_or_skip_conflict,
        recover_grid_duration,
    )
    exhaustion_policy=resolve_policy(getattr(args,'exhaustion_policy','auto'),config.sequence_policy)
    song=ComposerV2Song(audio_path.stem,audio_path,audio_path,5,args.level,[],clock,end,condition,audio=audio,condition_known=known)
    from .leading_silence import first_event_after, opening_onset
    codec = model.codec
    silence = timing_report.get('leading_silence', {})
    song.first_event_after = first_event_after(silence, clock, end, codec)
    if timing_report.get('tempo_detection') != 'legacy':
        alignment = opening_onset(clock, silence, audio, codec)
        if alignment is not None:
            nominal, audible, attack = alignment
            if song.first_event_after < audible < end:
                codec = codec.with_opening_onset(nominal, audible)
                aligned_sec = clock.at(audible)
                # This is the first audible pulse. Earlier slots on its beat
                # cannot become a separate event ahead of the downbeat token.
                song.first_event_after = first_event_after(dict(silence, seconds=aligned_sec), clock, end, codec)
                timing_report = dict(timing_report, opening_alignment=dict(
                    nominal_beat=str(nominal), beat=str(audible), nominal_sec=clock.at(nominal),
                    attack_sec=attack, aligned_sec=aligned_sec))
    guidance_requested=getattr(args,'radar_style_guidance',False)
    if guidance_requested:
        from .condition_guidance import ConditionGuidance, KEYS
        overrides=condition_report['overrides']
        if any(key in overrides for key in KEYS):
            song._condition_guidance=ConditionGuidance(overrides,song,codec,device)
    song.summary=dict(audio.summary(160));song.summary['beats']=_beats_at_seconds(clock,song.summary['times_sec'])
    dataset_type = StreamDataset
    if levare:
        from maichart.levare.data import LevareDataset
        from .stream_data import _song_cache_key
        dataset_type = LevareDataset
        song.stream_cache_key = _song_cache_key(song)
    dataset=dataset_type.__new__(dataset_type)
    if levare:
        dataset.cache_dir = getattr(args, 'cache_dir', None)
    dataset.codec=codec;dataset.max_tokens=config.max_tokens;dataset.history_beats=config.history_beats
    dataset.window_beats=config.window_beats;dataset.future_beats=config.future_beats
    dataset.local_audio_block_beats=getattr(config,'local_audio_block_beats',1)
    from .onset_readout import effective_strength,phase_values
    onset_strength=effective_strength(getattr(args,'onset_strength',None),getattr(config,'onset_readout_policy','off'))
    dataset.onset_readout_policy=getattr(config,'onset_readout_policy','off') if onset_strength else 'off'
    dataset.onset_phases=phase_values(codec) if onset_strength else None
    # Same aligned reference and phase inputs as training, never the training-only
    # reference augmentation.
    dataset.structure_policy=getattr(config,'structure_policy','off')
    dataset.intensity_policy=getattr(config,'intensity_policy','off')
    dataset.music_context_policy=getattr(config,'music_context_policy','off')
    dataset.future_configuration_policy=getattr(config,'future_configuration_policy','off')
    dataset.spatial_policy=getattr(config,'spatial_policy','off')
    if getattr(args,'intensity_curve',None):
        from .intensity import CurveEdit, check_profile_for_song
        raw_profile=Path(args.intensity_curve).read_bytes()
        profile=json.loads(raw_profile.decode('utf-8'))
        strength = getattr(args, 'intensity_strength', 1.)
        if strength:
            song.curve_edit = CurveEdit(profile, song, dataset.intensity_policy, strength,
                                        hashlib.sha256(raw_profile).hexdigest())
        else:
            check_profile_for_song(profile, song)
    dataset.reference_augmentation=False;dataset.refresh_events=config.refresh_events
    requested_selection=getattr(args,'reference_selection','auto') or 'auto'
    # Older checkpoints keep their REF layout; 'aligned' only changes which
    # earlier passage fills it and omits it when nothing repeats.
    dataset.reference_selection='aligned' if requested_selection=='aligned' and dataset.structure_policy=='off' else 'model'
    references=[]
    from .tail_guard import playability_options
    tail_settings=playability_options(args)
    guard=_new_guard(tempo,first,audio.duration_sec,guard_options=tail_settings)
    points=[];target=[];sampler=None;committed_in_context=0;refreshes=0;rollbacks=[];repairs=[];done=False
    duration_repairs=[];release_trials=set();bypassed_events=[];downgraded_or_skipped=[]
    after_floor=song.first_event_after
    retry_stats={};native_memo={};pending_phrase=[];phrase_trials=[];phrase_count=0
    levare_motion_cache = OrderedDict() if levare else None
    event_rank_count=0;event_candidates_scored=0;event_rankings=[]
    phrase_compute=dict(proposal_calls=0,native_window_checks=0,rank_calls=0,
        proposal_sec=0.,native_window_sec=0.,rank_sec=0.,speculative_events=0,
        incomplete_searches=0,skipped_candidates=0)
    recovery=RecoveryBudget(args.rollback_windows)
    hold_release_repair=args.rollback_windows>0
    sampling_policy=_sampling_policy(args)
    attempts=sampling_policy['effective_retries']
    candidate_count=sampling_policy['effective_candidates']
    configuration_recovery=ConfigurationRecovery()
    enable_configuration_recovery=(getattr(args,'configuration_recovery',False)
        and not sampling_policy['fully_greedy'])
    args._candidate_audit_active=candidate_count>1
    sampler_options={}
    from .intent_policy import POLICY as INTENT_POLICY
    intent_mode = getattr(args, 'intent_mode', 'auto')
    intent_strength = getattr(args, 'intent_strength', 1.)
    intent_temperature = getattr(args, 'intent_temperature', None)
    intent_top_p = getattr(args, 'intent_top_p', None)
    intent_seed = rng.initial_seed() ^ 0xA0761D6478BD642F
    checkpoint_intent = getattr(config, 'intent_policy', 'off')
    if levare:
        sampler_options['intent_options'] = dict(intent_mode=intent_mode, intent_seed=intent_seed,
            intent_strength=intent_strength, intent_temperature=intent_temperature, intent_top_p=intent_top_p,
            intent_song_keys=[audio.identity.get('audio_sha256') or ''])
    elif intent_mode == 'auto' and checkpoint_intent == INTENT_POLICY:
        # This mapping caches the first plan across all samplers in this run.
        # Intent sampling derives its own stream without advancing timing or action RNG.
        sampler_options['intent_options'] = dict(
            intent_mode='soft', intent_seed=intent_seed, intent_strength=intent_strength,
            intent_song_keys=[audio.identity.get('audio_sha256') or ''],
            intent_track_execution=True)
    if sampling_policy['rng_policy']=='separate_timing_action_v1':
        # Keep both streams alive across context refreshes and conflict retries.
        action_seed=rng.initial_seed() ^ 0x9E3779B97F4A7C15
        sampler_options['action_generator']=torch.Generator(device=device).manual_seed(action_seed)
    omitted_history=frozenset()
    gap_recovery = None
    if getattr(args,'recover_music_gaps',False):
        from .gap_recovery import MusicGapRecovery
        gap_recovery = MusicGapRecovery(song)

    def make_sampler(history, *, trial_rng=None, extra_omissions=frozenset()):
        boundary=history[-1].beat-dataset.history_beats if history else Fraction(0)
        omissions=frozenset(beat for beat in omitted_history | extra_omissions if beat>=boundary)
        options=dict(sampler_options)
        if trial_rng is not None:
            options.pop('action_generator', None)
        if omissions:
            options['history_exclude']=omissions
        value=EventSampler(model,dataset,song,history,device,rng if trial_rng is None else trial_rng,args,**options)
        if gap_recovery is not None and gap_recovery.curve is None and getattr(getattr(model,'intensity',None),'enhanced',False):
            gap_recovery.set_curve(dataset.intensity_profile)
        value.gap_recovery = gap_recovery
        if event_rank_policy=='music_plan_v1' and (args.candidates>1 or getattr(args,'self_refine','off')!='off'
                                                 or enable_configuration_recovery):
            from .music_rank import prepare_song
            prepare_song(value,dataset,song)
        value.retry_stats=retry_stats
        return value

    hand_records = {} if hasattr(model, 'hand_plan') else None
    committed_hands = {} if hasattr(model,'hand_memory') else None
    levare_plan = None
    def record_hand(point, encoded):
        values = getattr(encoded, 'hand_probabilities', None)
        if values is not None:
            hand_records[point.beat] = (point, point.note_text, values)

    while not done:
        progress.position(clock,points[-1].beat if points else Fraction(0),audio.duration_sec,events=len(points))
        if sampler is None:
            sampler=make_sampler(points);target=[];committed_in_context=0;refreshes+=1
            if levare and levare_plan is None:
                levare_plan = getattr(sampler, 'cache', {}).get('levare_plan')
            if dataset.structure_policy!='off' or dataset.reference_selection=='aligned':references.append(sampler.reference)
            elif levare and hasattr(sampler, 'reference'):
                references.append(sampler.reference)
        after=max(points[-1].beat if points else Fraction(-1),after_floor)
        selected=None;failed_beat=after;need_refresh=False;conflict_sources=set();rejected=[];history_edited=False
        duration_failures=[];accepted_omissions=frozenset()
        prefix_key=tuple((p.beat,p.note_text) for p in points) if native_memo else None
        known_failed=native_memo.get(prefix_key,{}) if prefix_key is not None else {}
        failed_any=False
        sampler._active_guard=guard
        for attempt in range(attempts):
            if attempt:progress.update(stage='retrying')
            try:
                sampler._active_guard=guard
                sampler.retry_allow_eos=not failed_any and not known_failed and recovery.used==0
                queued=pending_phrase.pop(0) if pending_phrase and attempt==0 else None
                if attempt:pending_phrase.clear()
                ids=queued[1] if queued else sampler.propose(target,after,end)
                if ids==[codec.eos_id]:
                    root_choices=codec.time_choices([],after,end)
                    if not sampler.retry_allow_eos and codec.at_id in root_choices:
                        repairs.append(dict(reason='eos_is_not_physical_recovery',after=str(after)));continue
                    done=True;break
                proposal=codec.decode_points(ids)[0];failed_beat=proposal.beat
                candidates=[queued if queued is not None else (proposal,ids)]
                candidate_probabilities=[getattr(sampler,'last_probability_event',None)]
                used_phrase=False
                opportunity=(configuration_recovery.opportunity(points,proposal,dataset,song)
                    if queued is None and attempt==0 and enable_configuration_recovery else None)
                normal_phrase=phrase_mode!='event' and candidate_count>1
                if queued is None and (normal_phrase or opportunity):
                    progress.update(stage='comparing')
                    recovery_options={}
                    rng_states=[]
                    if opportunity:
                        tap,excluded,change=opportunity
                        trial_rng=torch.Generator(device=device).manual_seed(
                            (rng.initial_seed() ^ proposal.beat.numerator ^ 0xD1B54A32D192ED03) % (1<<64))
                        def make_recovery_sampler(history):
                            return make_sampler(history,trial_rng=trial_rng,extra_omissions=excluded)
                        recovery_options=dict(recovery_sampler=make_recovery_sampler,repeated_tap=tap)
                        if not normal_phrase:
                            generators={rng,sampler_options.get('action_generator',rng)}
                            rng_states=[(generator,generator.get_state()) for generator in generators]
                    try:
                        planned,evidence,trials=trial_search(sampler,target,points,guard,(proposal,ids),
                            args=args,song=song,tempo=tempo,end=end,count=candidate_count if normal_phrase else 1,
                            make_sampler=make_sampler,check_window=_check_window,after_floor=after_floor,
                            **recovery_options)
                    finally:
                        for generator,state in rng_states:generator.set_state(state)
                    if opportunity:
                        evidence['configuration_recovery'].update(beat=str(proposal.beat),audio_change=change,
                            omitted_tap_count=len(excluded))
                        configuration_recovery.record(evidence['configuration_recovery'])
                    phrase_count+=1;phrase_trials.append(evidence);phrase_trials=phrase_trials[-16:]
                    for key,value in evidence.get('compute',{}).items():
                        phrase_compute[key]=phrase_compute.get(key,0)+value
                    phrase_compute['incomplete_searches']+=not bool(planned)
                    phrase_compute['skipped_candidates']+=evidence.get('skipped_candidates',0)
                    if getattr(args,'record_candidate_probabilities',False):
                        attach_candidate_content(evidence,points,trials,tempo=tempo,first=first)
                        path=Path(args.output).resolve().with_suffix('.candidate_audit.jsonl')
                        path.parent.mkdir(parents=True,exist_ok=True)
                        evidence.update(pool_index=phrase_count,
                            audio_sha256=audio.identity.get('audio_sha256'),checkpoint_info=checkpoint_info,
                            generation_settings=_generation_settings(args,device),
                            selection_scope='trial_decision_not_final_chart_commit')
                        record=dict(schema='composer-v2-candidate-pool-v1',**evidence)
                        with path.open('w' if phrase_count==1 else 'a',encoding='utf-8') as handle:
                            handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                    if planned and (normal_phrase or evidence['configuration_recovery']['used_alternative']):
                        candidates=planned[:1];pending_phrase=planned[1:];used_phrase=True
                        if opportunity and evidence['configuration_recovery']['used_alternative']:
                            accepted_omissions=excluded
                for _ in range(candidate_count-1 if not used_phrase and queued is None else 0):
                    try:
                        alternative=sampler.propose(target,after,end,fixed=proposal)
                    except GridDurationRejected as error:
                        duration_failures.append(error)
                        repairs.append(error.diagnostic())
                        continue
                    except RetrySpaceExhausted:
                        retry_stats['exhausted_subtrees']=retry_stats.get('exhausted_subtrees',0)+1
                        break
                    except GrammarDeadEnd:
                        if getattr(args,'forward_feasibility',None)!='proven_v1':raise
                        continue
                    candidates.append((codec.decode_points(alternative)[0],alternative))
                    candidate_probabilities.append(getattr(sampler,'last_probability_event',None))
                feasible=[];event_rank_rows=[]
                for candidate_index,candidate in enumerate(candidates):
                    point,encoded=candidate
                    event_key=(point.beat,point.note_text)
                    cached=event_key in known_failed
                    if cached:
                        trial=None;reason,details=known_failed[event_key]
                        retry_stats['native_cache_hits']=retry_stats.get('native_cache_hits',0)+1
                    else:
                        trial=checked_event_guard(candidate,guard)
                        details=[];reason=None
                        if trial is None:
                            trial,reason=_check_window(guard,[point],details)
                            retry_stats['native_checks']=retry_stats.get('native_checks',0)+1
                        else:
                            retry_stats['native_trial_reuse']=retry_stats.get('native_trial_reuse',0)+1
                    if trial is None:
                        pending_phrase.clear();accepted_omissions=frozenset()
                        failed_any=True
                        if prefix_key is None:prefix_key=tuple((p.beat,p.note_text) for p in points)
                        native_memo.setdefault(prefix_key,known_failed)
                        known_failed[event_key]=(reason,details)
                        if candidate_index==0 and hasattr(sampler,'reject'):
                            getattr(sampler,'reject_free',sampler.reject)(encoded)
                        conflict_sources.update(Fraction(b) for issue in details for b in issue['note_beats'])
                        if reason=='new_miacode_runtime_hard_conflict':rejected.append((point,details))
                        repairs.append(dict(beat=str(point.beat),note_text=point.note_text,reason=reason,
                            conflicts=details,cached_rejection=cached));continue
                    if candidate_count==1 or used_phrase or queued is not None:
                        score=.5
                    else:
                        start=max(Fraction(0),after);stop=min(end,point.beat+1)
                        if event_rank_policy=='comfort_v1':
                            score,components=_comfort(points,[point],tempo,clock,start,stop,audio.duration_sec)
                        else:
                            score,components=rank(points,[point],song,tempo,start,stop,
                                policy=event_rank_policy,score_scope='configuration',
                                rows=[(point,encoded)],probabilities=[candidate_probabilities[candidate_index]],
                                complete_span=False)
                        event_candidates_scored+=1
                        if levare:
                            from maichart.levare.review import rank_motion
                            penalty = rank_motion(points, [point], tempo, song, start, point.beat, levare_motion_cache)
                            components = {**components, 'levare_hand_path_penalty': penalty}
                            score -= penalty
                        event_rank_rows.append(dict(beat=str(point.beat),note_text=point.note_text,
                            score=float(score),components=components))
                    feasible.append((score,point,encoded,trial))
                if feasible:
                    selected=max(feasible,key=lambda row:row[0])
                    if event_rank_policy in ('music_flow_v1','music_plan_v1') and selected[0] < feasible[0][0] + .02:
                        selected=feasible[0]
                    if event_rank_rows:
                        event_rank_count+=1
                        event_rankings.append(dict(after=str(after),selected_beat=str(selected[1].beat),
                            selected_note_text=selected[1].note_text,candidates=event_rank_rows))
                        event_rankings=event_rankings[-16:]
                    break
            except RetrySpaceExhausted:
                retry_stats['exhausted_subtrees']=retry_stats.get('exhausted_subtrees',0)+1;break
            except GridDurationRejected as error:
                failed_any=True
                failed_beat=error.beat
                duration_failures.append(error)
                repairs.append(error.diagnostic())
            except RefreshContext:
                if not committed_in_context:
                    repairs.append(dict(reason='event_component_budget_exhausted',after=str(after)))
                    continue
                need_refresh=True;break
            except ValueError as error:
                repairs.append(dict(reason=str(error),after=str(after),
                    **({'grammar':error.diagnostic} if isinstance(error,GrammarDeadEnd) else {})))
        if done:break
        if need_refresh:sampler=None;continue
        if selected is None and points and getattr(args,'forward_feasibility',None)=='proven_v1':
            from maichart.generation.muri.model import TPS
            if audio.duration_sec-clock.at(points[-1].beat)<=1./TPS:
                # Candidates were tried. The retained chart already reaches
                # the last native judgement tick; export that intact prefix.
                retry_stats['finished_in_last_judge_tick']=1
                break
        if selected is None:
            budget_left=recovery.available
            if points and rejected and budget_left and hold_release_repair:
                from .release_repair import repair_hold_conflict
                audit={}
                repaired=repair_hold_conflict(points,rejected,tempo,clock,audio.duration_sec,codec,
                    attempted=release_trials,audit=audit,guard_options=tail_settings)
                if repaired:
                    pending_phrase.clear()
                    points,witness,trial,report=repaired
                    recovery.spend()
                    report['recovery_state_before_commit']=recovery.report()
                    duration_repairs.append(report);history_edited=True
                    selected=(.5,witness,codec.encode_points([witness]),trial)
                    print('composer_v2_hold_release_repair '+json.dumps(report),flush=True)
                elif audit['native_checks'] or audit['duplicate_trials']:
                    repairs.append(dict(reason='hold_duration_repair_unresolved',after=str(after),**audit))
        if selected is None:
            replay=restore_prefix(points,tempo,clock,audio.duration_sec,failed_beat,conflict_sources,
                rejected=rejected,guard_options=tail_settings) if points and budget_left and not sampling_policy['fully_greedy'] else None
            if replay:
                pending_phrase.clear()
                recovery.spend()
                points,guard,report=replay;report['recovery_state']=recovery.report();rollbacks.append(report);sampler=None
                omitted_history=frozenset()
                after_floor=points[-1].beat if points else song.first_event_after
                print('composer_v2_rollback '+json.dumps(report),flush=True);continue
            elif exhaustion_policy=='downgrade_or_skip':
                resolved=downgrade_or_skip_conflict(guard,rejected,after)
                if duration_failures and (resolved is None or resolved['kind']=='skipped_beat'):
                    duration_result=recover_grid_duration(guard,codec,duration_failures,after,end)
                    if duration_result is not None and (
                        resolved is None or duration_result['kind']=='downgraded'
                        or duration_result['skip_until_beat']<resolved['skip_until_beat']
                    ):
                        resolved=duration_result
                if resolved is not None:
                    pending_phrase.clear()
                    if resolved['kind']=='downgraded':
                        point=resolved['point']
                        trial=resolved['guard']
                        entry=dict(kind='downgraded',beat=str(point.beat),original=resolved['original'],
                            replacement=resolved['replacement'],operation=resolved['operation'],after=str(after))
                        if 'duration_failure' in resolved:
                            entry['duration_failure']=resolved['duration_failure']
                        downgraded_or_skipped.append(entry)
                        encoded=resolved.get('encoded')
                        selected=(.5,point,codec.encode_points([point]) if encoded is None else encoded,trial)
                        print('composer_v2_conflict_downgraded '+json.dumps(entry,ensure_ascii=False),flush=True)
                    elif resolved['kind']=='skipped_beat':
                        skip_to=resolved['skip_until_beat']
                        entry=dict(kind='skipped_beat',skipped_until_beat=str(skip_to),after=str(after))
                        downgraded_or_skipped.append(entry)
                        repairs.append(dict(reason=resolved.get('reason','exhaustion_skipped_locked_beat'),
                                            after=str(after),skipped_until=str(skip_to)))
                        after_floor=max(after_floor,skip_to)
                        print('composer_v2_conflict_beat_skipped '+json.dumps(entry,ensure_ascii=False),flush=True)
                        continue
            # The explicit proof-only mode must not re-admit a known
            # rejected completion when its recovery budget runs out.
            if exhaustion_policy=='report' and getattr(args,'forward_feasibility',None)!='proven_v1':
                admitted=admit_physical_conflict(guard,rejected,after)
                if admitted:
                    pending_phrase.clear()
                    point,trial,details=admitted
                    warning=dict(beat=str(point.beat),note_text=point.note_text,after=str(after),
                        reason='recovery_budget_exhausted' if not recovery.available else 'recovery_unavailable',
                        conflicts=details,**recovery.report())
                    bypassed_events.append(warning)
                    selected=(.5,point,codec.encode_points([point]),trial)
                    print('composer_v2_conflict_admitted '+json.dumps(warning,ensure_ascii=False),flush=True)
        if selected is None:
            from .diagnostics import write_failure_snapshot
            diagnostic=write_failure_snapshot(args.output,dict(after=str(after),checkpoint=str(args.checkpoint),seed=args.seed,
                temperature=args.temperature,top_p=args.top_p,sampling_policy=sampling_policy,
                timing=timing_report,audio=str(audio_path),
                audio_end_beat=str(end),context_cursor=str(sampler.cursor),committed_in_context=committed_in_context,
                checkpoint_info=checkpoint_info,condition=condition_report,generation_settings=_generation_settings(args,device),
                rollbacks=rollbacks,duration_repairs=duration_repairs,**recovery.report(),
                hold_release_repair=hold_release_repair,repair_count=len(repairs),
                hold_repair_policy='native_hold_conflict_repair_v3',
                retry_policy='native_rejected_completion_conditioning_v1',retry_stats=retry_stats,
                exhaustion_policy=exhaustion_policy,bypassed_events=bypassed_events,
                configuration_recovery=configuration_recovery.report(),
                repairs=repairs[-64:],points=[dict(beat=str(p.beat),note_text=p.note_text) for p in points]))
            detail='; no complete structurally valid physical-conflict candidate was available to admit' if exhaustion_policy=='report' else ''
            raise RuntimeError(f'Continuous event recovery exhausted after beat {after}{detail}; see {diagnostic}')
        _,point,encoded,guard=selected
        if args.max_events and len(points)>=args.max_events:raise ValueError('max_events would truncate the chart; increase the limit')
        # Alternatives may have changed decoder KV: retain only the unchanged prefix.
        points.append(point)
        if hand_records is not None:record_hand(point,encoded)
        if committed_hands is not None and not (history_edited or accepted_omissions):
            actual=[*target,*encoded]
            previous=points[-2] if len(points)>1 else None
            committed_hands[point.beat]=(point,point.note_text,previous,sampler.committed_hands(actual))
        progress.position(clock,point.beat,audio.duration_sec,events=len(points))
        if recovery.commit(point.beat):release_trials.clear();native_memo.clear()
        if history_edited or accepted_omissions:
            # Discard symbolic KV, REF/CARRY, and clock queries together. The
            # committed chart remains authoritative for carry and native checks.
            # For an accepted configuration trial, let redundant input age out.
            boundary=point.beat-dataset.history_beats
            omitted_history=frozenset() if history_edited else frozenset(
                beat for beat in omitted_history | accepted_omissions if beat>=boundary)
            sampler=None
        else:
            target.extend(encoded);sampler._rewind(target);committed_in_context+=1
        if len(points)%16==0:
            print('composer_v2_event '+json.dumps(dict(events=len(points),beat=str(point.beat),context_refreshes=refreshes,repairs=len(repairs))),flush=True)
        refresh_due=committed_in_context>=config.refresh_events
        if sampler is not None and dataset._evidence_v2():refresh_due|=point.beat>=sampler.reference_refresh_beat
        if refresh_due:sampler=None
    from .self_refine import refine_worst_spans
    def _refine_sampler(history):
        value=EventSampler(model,dataset,song,history,device,rng,args,**sampler_options)
        value.gap_recovery = gap_recovery
        value.retry_stats=retry_stats
        return value
    if getattr(args,'self_refine','off')!='off':
        progress.update(force=True,stage='refining')
    if levare:
        self_refine_report = dict(policy='levare_draft_review_v1', status='see_levare_review')
    else:
        points,guard,self_refine_report=refine_worst_spans(points,guard,args=args,song=song,tempo=tempo,
            first=first,end=end,make_sampler=_refine_sampler,new_guard_fn=_new_guard,
            check_window=_check_window,guard_options=tail_settings,bypassed_events=bypassed_events,
            **({'record_hand':record_hand} if hand_records is not None else {}))
    levare_review_report = None
    if levare:
        levare_review_report = {'policy': 'levare_draft_review_v1', 'status': 'disabled'}
        if getattr(args, 'levare_review', True):
            from maichart.levare.review import review
            progress.update(force=True,stage='refining')
            review_rng = torch.Generator(device=device).manual_seed(rng.initial_seed() ^ 0xB4F32CCDA693CD99)

            def review_guard():
                return _new_guard(tempo, first, audio.duration_sec, guard_options=tail_settings)

            def inspect(draft):
                progress.pulse()
                return model.review_draft(draft, song)

            def infill(draft, scopes, retained_context, *, free):
                candidate = []
                checked_guard = review_guard()
                cursor = 0
                context = None
                if retained_context is not None:
                    context = {key: retained_context[key] for key in ('context', 'beats', 'mask')
                               if key in retained_context}
                options = {key: value for key, value in sampler_options.items() if key != 'action_generator'}
                for group, left, right in scopes:
                    for point in draft[cursor:group[0]]:
                        checked_guard.commit(point)
                        candidate.append(point)
                    editor = EventSampler(model, dataset, song, candidate, device, review_rng, args,
                                          review_context=context, **options)
                    editor.retry_stats = retry_stats
                    target_ids = []
                    after = candidate[-1].beat if candidate else Fraction(-1)
                    count = len(group) + int(free)
                    for step in range(count):
                        fixed = None if free else draft[group[step]]
                        bounds = (max(left, after), right) if free else None
                        if bounds is not None and bounds[0] >= bounds[1]:
                            break
                        accepted = None
                        complete = False
                        for _ in range(3):
                            try:
                                editor._active_guard = checked_guard
                                if free:
                                    ids = editor.propose(target_ids, after, end, review_bounds=bounds, review_stop=True)
                                else:
                                    ids = editor.propose(target_ids, after, end, fixed=fixed)
                            except (GridDurationRejected, GrammarDeadEnd, RetrySpaceExhausted):
                                continue
                            except RefreshContext:
                                return None
                            finally:
                                editor._active_guard = None
                            if ids == [editor.codec.eos_id]:
                                complete = True
                                break
                            point, = editor.codec.decode_points(ids)
                            trial, _ = _check_window(checked_guard, [point])
                            if trial is not None:
                                accepted = point, ids, trial
                                break
                            editor.reject(ids)
                        if complete:
                            break
                        if accepted is None:
                            return None
                        point, ids, checked_guard = accepted
                        candidate.append(point)
                        target_ids.extend(ids)
                        after = point.beat
                    cursor = group[-1] + 1
                candidate.extend(draft[cursor:])
                if args.max_events and len(candidate) > args.max_events:
                    return None
                return candidate

            points,guard,levare_review_report=review(points,guard,codec=codec,song=song,tempo=tempo,
                end_beat=end,new_guard=review_guard,inspect=inspect,infill=infill,bypassed_events=bypassed_events)
    progress.update(force=True,stage='exporting',events=len(points))
    from .tail_guard import cleanup
    points,tail_report=cleanup(points,tempo,first,guard)
    if codec.opening_onset is not None:
        timing_report['opening_alignment']['used'] = bool(points and points[0].beat == codec.opening_onset[1])
    export_end=Fraction(math.ceil(end*config.ticks_per_beat),config.ticks_per_beat)
    output=write_playable_chart(args.output,points,tempo_changes=[t for t in tempo if t.beat<=end],bpm=tempo[0].bpm,
        first=first,end_beat=export_end,title=chart_meta['title'],artist=chart_meta['artist'],
        designer=chart_meta['designer'],difficulty=chart_meta['difficulty'],
        level=chart_meta['level_label'],strict_notes=False,explicit_taps=True)
    report=dict(family='levare_v1' if levare else 'chart_composer_v2',sequence_policy=config.sequence_policy,eos_policy='actual_chart_end_only',
        checkpoint=str(args.checkpoint),audio=str(audio_path),output=str(output),seed=args.seed,
        level=args.level,level_label=chart_meta['level_label'],title=chart_meta['title'],
        artist=chart_meta['artist'],designer=chart_meta['designer'],difficulty=chart_meta['difficulty'],
        events=len(points),
        context_refreshes=refreshes,refresh_events=config.refresh_events,history_beats=config.history_beats,
        timing=timing_report,condition=condition_report,first=first,end_beat=str(export_end),duration_sec=audio.duration_sec,
        checkpoint_info=checkpoint_info,generation_settings=_generation_settings(args,device),
        sampling_policy=sampling_policy,tap_on_slide=tail_report,
        touch_reachability=dict(policy=tail_settings['touch_reachability_policy'],
                                cohold_radius=tail_settings['touch_cohold_radius'],
                                intercept_slide_head_tap=tail_settings['intercept_slide_head_tap']),
        forward_feasibility=dict(policy=getattr(args,'forward_feasibility','balanced_v1'),
                                 forward_tap_on_slide_ms=getattr(args,'forward_tap_on_slide_ms',None)),
        self_refine=self_refine_report,
        repairs=repairs[-128:],repair_count=len(repairs),rollbacks=rollbacks,candidates=candidate_count,
        duration_repairs=duration_repairs,hold_release_repair=hold_release_repair,**recovery.report(),
        hold_repair_policy='native_hold_conflict_repair_v3',
        retry_policy='native_rejected_completion_conditioning_v1',retry_stats=retry_stats,
        exhaustion_policy=exhaustion_policy,bypassed_events=bypassed_events,
        downgraded_or_skipped_events=downgraded_or_skipped,
        accepted_with_conflicts_count=len(bypassed_events),
        physics_status='unresolved_conflicts' if bypassed_events else 'no_bypassed_conflicts',
        candidate_policy='next_complete_event_same_onset_atom_count',temperature=args.temperature,top_p=args.top_p,
        audio_identity=audio.identity,hard_guard='runtime_hard_v2',
        onset_readout=dict(policy=getattr(config,'onset_readout_policy','off'),strength=onset_strength,
                           scope='conditional_phase_only',phase_mass_preserved=True),
        rhythm_structure=_reference_report(dataset.structure_policy,references,
                                           requested=requested_selection,selection=dataset.reference_selection))
    report['cpu_runtime']=getattr(args,'cpu_runtime',None)
    if levare:
        report['levare_review'] = levare_review_report
        report['rhythm_structure'] = dict(policy='levare_acoustic_reference_v1',
            reference_selection=requested_selection, context_refreshes=len(references),
            refreshes_with_reference=sum(row.get('start_beat') is not None for row in references),
            recent=references[-64:])
    if hand_records is not None:
        from .hand_plan import trace
        post=_committed_readouts(points,committed_hands,_refine_sampler) if committed_hands is not None else None
        vectors=[];origins=[]
        for index, point in enumerate(points):
            if post is not None:
                vectors.append(post[index][0])
                origins.append(post[index][-1])
                continue
            saved = hand_records.get(point.beat)
            if saved is not None and saved[0] is point and saved[1] == point.note_text:
                vectors.append(saved[2]);origins.append('sampled')
            else:
                # Native repair/cleanup may synthesize an event. Identify this
                # forced beat explicitly; its notes never enter the prediction.
                replay = make_sampler(points[:index])
                replay._logits(codec._time(point.beat))
                vectors.append(replay._read_hand_plan());origins.append('repair_replay')
        values = torch.stack(vectors).cpu().tolist() if vectors else []
        # The first weak teacher was measured on short rim episodes clear of
        # sustained actions. Do not report its side estimate under a live hold
        # (or a pending/active slide) as though it had the same coverage.
        from bisect import bisect_left, bisect_right
        from maichart.generation.event_compile import expand_compact_taps, _split_top_level_slashes
        from maichart.generation.sustain_state import SustainStateIndex
        markers = (SustainStateIndex(points,tempo,first).markers
                   if any('[' in pt.note_text for pt in points) else [])
        starts = sorted(m['second'] for m in markers)
        ends = sorted(m['end_second'] for m in markers)
        events = []
        for point,origin,vector in zip(points,origins,values,strict=True):
            second = clock.at(point.beat)
            clear = bisect_right(starts,second+1e-7) == bisect_left(ends,second-1e-7)
            notes = '/'.join(token for atom in _split_top_level_slashes(point.note_text)
                             for token in expand_compact_taps(atom))
            events.append(dict(beat=str(point.beat),second=second,notes=notes,origin=origin,
                               prediction=trace(vector,notes,supported_context=clear)))
        report['hand_predictions'] = dict(policy=config.hand_plan_policy,
            chart_file_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            source='model_before_layout', confidence_basis='agreement_with_algorithmic_training_targets',
            events=events)
        if post is not None:
            from .hand_memory import FEEDBACK, report as describe_readout
            host=torch.stack([entry[1] for entry in post]).cpu() if post else []
            for event,logits,(_,_,row,facts,origin) in zip(events,host,post,strict=True):
                event['after_layout']=dict(origin=origin,actions=describe_readout(logits,torch.tensor(row),getattr(model,'hand_qualified',())),
                    **facts)
            report['hand_predictions'].update(source='model_before_and_after_layout',after_layout_basis='ordinal_weak_teacher_uncalibrated',
                after_layout_scope='tap_hold_touch_heads_and_joint_edges',qualified_fields=list(getattr(model,'hand_qualified',())),
                feedback_enabled=config.hand_plan_policy==FEEDBACK and not getattr(args,'no_hand_memory_feedback',False))
    if levare:
        operations = []
        music_beats = []
        if levare_plan is not None:
            fields = ('seconds', 'beats', 'subject', 'operation', 'code', 'active', 'strength')
            values = [levare_plan[key][0].detach().cpu().tolist() for key in fields]
            if 'planned_end' in levare_plan:
                fields += ('planned_release_beat',)
                ends = levare_plan['planned_end'][0].masked_fill(~levare_plan['active'][0], float('inf'))
                values.append([v if math.isfinite(v) else None for v in ends.tolist()])
            operations = sorted((dict(zip(fields, row, strict=True)) for row in zip(*values, strict=True)),
                                key=lambda event: (event['beats'], event['subject']))
            music_beats = levare_plan['music_beats'][0].detach().cpu().tolist()
        active = sum(event['active'] for event in operations)
        enabled = intent_mode != 'off' and intent_strength > 0.
        report['phrase_intent'] = dict(requested=intent_mode, policy='levare_sparse_intentions_v1',
            status='off' if not enabled else 'selected' if active else 'abstained',
            strength=intent_strength if enabled else 0., seed=intent_seed,
            active_operations=active, operations=operations, music_beats=music_beats,
            feedback_inputs=['held_pad', 'hold_count', 'pending_slide', 'active_slide'],
            spatial_policy=dataset.spatial_policy)
        if intent_temperature is not None or intent_top_p is not None:
            report['phrase_intent'].update(temperature=intent_temperature, top_p=intent_top_p)
        if levare_plan is not None and 'section_profile' in levare_plan:
            from maichart.levare.sections import PROFILE
            ids = levare_plan['section_id'][0]
            starts = torch.cat((torch.ones_like(ids[:1], dtype=torch.bool), ids[1:] != ids[:-1]))
            times = levare_plan['music_seconds'][0, starts].tolist()
            rates = levare_plan['section_profile'][0, starts].float().expm1().tolist()
            report['phrase_intent']['policy'] = 'levare_section_landmark_intentions_v1'
            report['phrase_intent']['sections'] = [
                dict(start_sec=a, end_sec=b, expected_per_sec=dict(zip(PROFILE, r, strict=True)))
                for a,b,r in zip(times, times[1:]+[audio.duration_sec], rates, strict=True)]
        if intent_mode == 'learned':
            from maichart.levare.phrase_codes import FIRST_CODE
            learned = []
            proposals = levare_plan.get('free_phrases') if levare_plan is not None else None
            if proposals is not None:
                fields = ('code', 'seconds', 'beats', 'expires', 'strength')
                active_slots = proposals['active'][0]
                values = [proposals[key][0, active_slots].tolist() for key in fields]
                values[0] = [code + FIRST_CODE for code in values[0]]
                learned = sorted((dict(zip(fields, row, strict=True)) for row in zip(*values, strict=True)),
                                 key=lambda operation: operation['seconds'])
            report['phrase_intent'].update(learned_operations=learned,
                active_operations=active + len(learned),
                learned_status='off' if not enabled else 'selected' if learned else 'abstained',
                status='off' if not enabled else 'selected' if active or learned else 'abstained')
    else:
        intent_plan = sampler_options.get('intent_options', {}).get('intent_plan')
        report['phrase_intent'] = dict(requested=intent_mode, policy=checkpoint_intent,
            status='off' if intent_plan is None else 'selected' if intent_plan.strength > 0 else 'abstained')
        if intent_plan is not None:
            report['phrase_intent'].update(intent_plan.diagnostics)
            report['phrase_intent'].update(intent_plan.execution_diagnostics())
    report['reference_strength']=getattr(args,'reference_strength',1.)
    report['recent_configuration_strength']=getattr(args,'recent_configuration_strength',1.)
    guidance=getattr(song,'_condition_guidance',None)
    report['radar_style_guidance']=dict(requested=guidance_requested,**(
        guidance.report() if guidance is not None else dict(policy='off',manual={})))
    if report['cpu_runtime'] is not None:report['cpu_runtime']['actual_threads']=torch.get_num_threads()
    report['acceleration']=getattr(getattr(model,'_decoder_runtime',None),'report',None)
    if gap_recovery is not None:
        report['music_gap_recovery'] = dict(policy='active_music_v1', count=len(gap_recovery.corrections),
            candidate_retries=gap_recovery.corrections)
    report['candidate_probability_audit']=dict(requested=bool(getattr(args,'record_candidate_probabilities',False)),
        status='recorded' if getattr(args,'record_candidate_probabilities',False) and phrase_count else
            'no_trial_competition' if getattr(args,'record_candidate_probabilities',False) else 'disabled',
        pools=phrase_count if getattr(args,'record_candidate_probabilities',False) else 0,
        path=str(Path(args.output).resolve().with_suffix('.candidate_audit.jsonl'))
            if getattr(args,'record_candidate_probabilities',False) and phrase_count else None,
        scope='trial_search_only; last 16 pools embedded, complete pool history in JSONL',
        ranking_changed=False)
    report['event_fallback_ranking']=dict(policy=event_rank_policy,decisions=event_rank_count,
        candidates_scored=event_candidates_scored,recent_decisions=event_rankings,
        score_scope='configuration',source='single_event_selection_after_native_checks')
    report['configuration_recovery']=dict(enabled=enable_configuration_recovery,**configuration_recovery.report())
    from .phrase_search import rank_policy as resolve_rank_policy
    rank_mode = resolve_rank_policy(args)
    report['phrase_search']=dict(mode=phrase_mode,ranking_policy=rank_mode,lookahead_beats=float(phrase_beats),
        commit_beats=float(phrase_commit_beats),decisions=phrase_count,trials=phrase_trials,compute=phrase_compute,
        scoring=('selected_attacks_and_relative_accents' if rank_mode=='music_flow_v1'
                 else 'selected_attacks_relative_accents_and_local_motion' if rank_mode=='music_plan_v1'
                 else 'grammar_likelihood_and_attack_support_with_comfort_veto'
                 if rank_mode=='likelihood_veto_v1'
                 else 'chirality_hand_flow_grammar_likelihood_and_attack_support'
                 if rank_mode=='comfort_v2'
                 else 'native_trajectory_and_selected_attack_support_no_density_reward'),
        speculative_suffix_is_committed=False)
    if levare:
        report['phrase_search'].update(lookahead_beats=None, commit_beats=None,
                                       boundary_policy='acoustic_landmarks')
    if phrase_mode!='event':report['candidate_policy']='continuous_phrase_'+phrase_mode
    report['intensity_curve']=dict(policy=dataset.intensity_policy,
        source='off' if dataset.intensity_policy=='off' else 'edited' if getattr(args,'intensity_curve',None) else 'model',
        strength=getattr(args,'intensity_strength',1.),profile=getattr(dataset,'intensity_profile',None))
    if getattr(args, 'intensity_curve', None):
        report['intensity_curve']['blend_policy'] = 'bounded_log_edit_v1'
    if bypassed_events:
        from .diagnostics import write_conflict_snapshot
        assessment=conflict_assessment(points,tempo,first,guard)
        conflict_path=write_conflict_snapshot(output,dict(checkpoint_info=checkpoint_info,
            checkpoint=str(args.checkpoint),audio=str(audio_path),output=str(output),
            timing=timing_report,first=first,tempo_map=[dict(beat=str(t.beat),bpm=t.bpm) for t in tempo],
            condition=condition_report,duration_sec=audio.duration_sec,
            points=[dict(beat=str(p.beat),note_text=p.note_text) for p in points],
            exhaustion_policy=exhaustion_policy,bypassed_events=bypassed_events,
            accepted_with_conflicts_count=len(bypassed_events),assessment=assessment,
            generation_settings=_generation_settings(args,device)))
        report.update(conflict_report=str(conflict_path),conflict_assessment_status=assessment['status'],
            final_enforced_conflict_count=assessment['enforced_conflict_count'])
    output.with_suffix('.composer_v2.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('composer_v2_done '+json.dumps(dict(output=str(output),events=len(points),context_refreshes=refreshes,
        accepted_with_conflicts_count=len(bypassed_events),conflict_report=report.get('conflict_report'))),flush=True)
    progress.update(force=True,stage='completed',status='completed',progress=1.,events=len(points))
    return report


def _reference_report(policy,references,*,requested='auto',selection='model'):
    if policy=='off' and selection!='aligned':
        return dict(policy='off',reference_selection=requested,reference='checkpoint_trained_mean_pooled_v1')
    from .rhythm_structure import REF_MIN_SCORE
    used=[r for r in references if r['shift'] is not None]
    scores=[r['score'] for r in used]
    layout=('per_beat_evidence_full_coverage_v2' if policy=='aligned_rhythm_v2' else 'aligned_integer_beat_shift_trust_v1') if policy!='off' else 'aligned_choice_legacy_layout_training_free_v1'
    return dict(policy=policy,reference_selection=requested,reference=layout,min_score=REF_MIN_SCORE,
        context_refreshes=len(references),refreshes_with_reference=len(used),
        mean_reference_score=float(np.mean(scores)) if scores else None,
        recent=references[-64:])


def _generation_settings(args,device):
    keys=('level','seed','temperature','top_p','action_temperature','action_top_p','onset_strength','reference_selection','reference_strength','recent_configuration_strength','intensity_curve','intensity_strength','intercept_tap_on_slide','tap_on_slide_threshold_ms','intercept_slide_head_tap','touch_reachability_policy','touch_cohold_radius','forward_feasibility','forward_tap_on_slide_ms','self_refine','candidates','phrase_search','phrase_rank_policy','phrase_beats','phrase_commit_beats','cpu_threads','device','cache_dir',
        'window_retries','rollback_windows','exhaustion_policy','max_events','condition','radar_style_guidance','eos_suppression','recover_music_gaps','bpm','first','tempo_map','meter_map','tempo_detection','tempo_octave_policy','downbeat_alignment','record_candidate_probabilities','configuration_recovery','audio_device','inference_backend','intent_mode','intent_strength','intent_temperature','intent_top_p')
    return {**{key:getattr(args,key,None) for key in keys},'effective_device':str(device)}
