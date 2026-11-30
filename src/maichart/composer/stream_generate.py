"""Generate exact NOTE/WAIT streams using the same causal training inputs."""
from __future__ import annotations
import argparse,json,math,time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from maichart.event_timing import EventPoint,EventTempo
from maichart.form.data import organize_song
from maichart.form.rational_audio import extract_rational_audio
from maichart.form.timing import normalize_meter_map
from maichart.generation.conditions import GenerationCondition,GENERATION_DEFAULTS
from maichart.generation.timeline import normalize_tempo_map
from maichart.generation.event_compile import compile_event_points
from maichart.generation.post_process import process_chart_points
from maichart.tempo_clock import TempoClock
from .stream_data import NOTE,WAIT,EOS,StreamStep,StreamInferenceContext,DeltaVocabulary,beat_at_second,second_at_beat
from .stream_model import to_device_batch
from .stream_checkpoint import load,PROFILE
from .guard import EventGuard
from .events import event_metadata
from .stream_sampling import kind_logits_for_audio,note_delta_logits_for_audio
from .stream_proposal import sample_timed_event
from .stream_timing import current_timing_deltas
from .stream_phrase_runtime import execution_options,execution_metadata,execution_report,attach_draft_runtime
from .stream_song_profile import resolve_song_profile

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('audio','checkpoint','output'):p.add_argument('--'+key,required=True)
    for key in ('condition-file','tempo-map','meter-map','intensity-curve-file'):p.add_argument('--'+key)
    p.add_argument('--bpm',type=float);p.add_argument('--first',type=float,default=0.)
    p.add_argument('--level',type=float,default=13.3);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='auto');p.add_argument('--max-events',type=int,default=0)
    for key,default in [('temperature',.65),('pointer-temperature',None),('action-temperature',None),('min-same-head-ms',50.),('intensity-curve-strength',.65)]:p.add_argument('--'+key,type=float,default=default)
    p.add_argument('--touch-layout-policy',choices=('open','legacy_two_heads'),default='open')
    p.add_argument('--intensity-curve-mode',choices=('soft','follow','hard','strict'),default='follow')
    p.add_argument('--search-policy',choices=('legacy','phrase_v1'),default='phrase_v1')
    p.add_argument('--phrase-candidates',type=int,choices=(1,2,4),default=1)
    p.add_argument('--phrase-write-beats',type=float,default=8.)
    p.add_argument('--phrase-commit-beats',type=float,default=4.)
    p.add_argument('--phrase-step-budget',type=int,default=256)
    p.add_argument('--phrase-repair-budget',type=int,default=8)
    p.add_argument('--phrase-rollback-budget',type=int,default=4)
    p.add_argument('--phrase-time-budget-sec',type=float,default=30.)
    p.add_argument('--softcomfort-strength',type=float,default=1.)
    p.add_argument('--audio-tracking-strength',type=float,default=0.)
    p.add_argument('--phrase-mode-temperature',type=float,default=1.)
    p.add_argument('--condition-file-defaults',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--song-style-source',choices=('auto','checkpoint','manual'),default='auto')
    p.add_argument('--song-style-seed',type=int)
    p.add_argument('--song-style-locks',help='JSON object of exact control locks')
    p.add_argument('--song-response-mode',type=int,default=-1)
    p.add_argument('--physical-policy',choices=('legacy','runtime_hard_v2'),default='runtime_hard_v2')
    return p


def resolve_temperatures(args):
    """Explicit stage temperatures override the common sampling temperature."""
    temperature=float(getattr(args,'temperature',.65))
    for key in ('temperature','pointer_temperature','action_temperature','phrase_mode_temperature'):
        raw=temperature if key=='temperature' else getattr(args,key,1. if key=='phrase_mode_temperature' else None)
        value=temperature if raw is None else float(raw)
        if not math.isfinite(value) or value<0:
            raise ValueError(f'{key} must be finite and nonnegative')
        setattr(args,key,value)
    return args

def _sample(logits,temperature,generator):
    if not bool(torch.isfinite(logits).any()):raise ValueError('No legal stream decision')
    if temperature<=0:return int(logits.argmax())
    return int(torch.multinomial((logits.float()/temperature).softmax(-1),1,generator=generator))


def record_sampling_trace(observation,trace):
    """Bounded CPU-only evidence for how legal sampling changes proposals."""
    if not trace:return
    counts=observation.setdefault('counts',Counter())
    counts['decisions']+=1
    counts['changed_time']+=bool(trace.get('changed_time'))
    counts['changed_configuration']+=bool(trace.get('configuration_changed'))
    first,last=trace.get('first_proposal'),trace.get('final_proposal')
    if first:observation.setdefault('first_family_counts',Counter())[str(first.get('family'))]+=1
    if last:observation.setdefault('accepted_family_counts',Counter())[str(last.get('family'))]+=1
    if first and last:counts['changed_family']+=first.get('family')!=last.get('family')
    counts['failed_decisions']+=last is None
    for onset in trace.get('onsets',()):
        counts['onsets_tried']+=1
        for trial in onset.get('trials',()):
            counts['proposals']+=1
            if not trial.get('accepted'):
                counts['rejected_proposals']+=1
                observation.setdefault('rejection_reasons',Counter())[trial.get('rejection_reason') or 'unknown']+=1
    examples=observation.setdefault('examples',[])
    if (trace.get('changed_time') or trace.get('configuration_changed') or last is None) and len(examples)<12:
        examples.append(trace)


def physical_policy_report(result,guard):
    """Keep native findings visible while reporting the actual execution policy."""
    report=result.to_dict()
    def details(issues):
        rows=[]
        for issue in issues:
            row=issue.to_dict()
            row['engine_action']=row.get('action')
            row['action']='enforce' if guard.enforced(issue) else 'report'
            row['source']='native_runtime' if issue.evidence.startswith('miacode_runtime:') else 'static_reference'
            rows.append(row)
        return rows
    report['details']=details(result.conflicts_detected)
    report['remaining_details']=details(result.remaining_conflicts)
    report['remaining_actionable_hard']=sum(guard.enforced(issue) for issue in result.remaining_conflicts)
    report['remaining_report_only_hard']=sum(issue.severity=='hard' and not guard.enforced(issue)
                                            for issue in result.remaining_conflicts)
    report['physical_policy']=guard.physical_policy
    report['conflict_kind_modes']=dict(guard.config.conflict_kind_modes or {})
    report['scope']='native_findings_preserved_actions_follow_actual_generation_guard'
    return report

def _condition(args,payload):
    if getattr(args,'condition_file',None):return GenerationCondition.from_json(args.condition_file)
    d=payload.get('condition_defaults')
    c=GenerationCondition.from_dict(d) if d else GenerationCondition(level=args.level,
        radar={k:GENERATION_DEFAULTS[k] for k in ('note_density','peak','sweep','slide_tricky','slide_sequence','jack','chord')},
        style={k:GENERATION_DEFAULTS[k] for k in ('tap_bias','slide_bias','hold_bias','touch_bias','chord_bias','melody_following','pattern_reuse','directionality')})
    c.level=float(args.level)
    return c

class _Curve:
    """User edits affect real event odds and completed head budgets, not labels."""
    def __init__(self,args,song,model,cache,condition):
        from .curve import apply_curve_to_composer
        self.seconds=cache['seconds'][0].detach().cpu().numpy();self.counts=Counter()
        if getattr(model.config,'plan_kind_policy','off') in ('unified_first_arrival_v5','unified_first_arrival_v6'):
            self._init_final_rate_edits(args,song)
            return
        control=condition.to_vector(device=cache['local'].device)[None]
        logits=model.plan_head(cache['local'])[0]+F.linear(model.condition(control),model.plan_head.weight)[0]
        values=F.softplus(logits[:,1:]).float()
        widths=np.diff(np.r_[self.seconds,float(song.audio.duration_sec)])
        exposure=torch.as_tensor(widths,device=values.device).clamp_min(1e-5)[:,None]
        rates=values if model.config.plan_target_units=='rates_per_second_v2' else values/exposure
        counts=rates*exposure
        baseline=float((counts[:,0].sum()/float(song.audio.duration_sec)).clamp_min(.1))
        raw=getattr(args,'intensity_curve_file',None)
        if isinstance(raw,(str,Path)) and str(raw):raw=json.loads(Path(raw).read_text(encoding='utf-8-sig'))
        self.controller=apply_curve_to_composer(raw,
            duration_sec=float(song.audio.duration_sec),effective_start_sec=0.,effective_end_sec=float(song.audio.duration_sec),
            mode=getattr(args,'intensity_curve_mode','follow'),span_mode='full',
            strength=getattr(args,'intensity_curve_strength',.65),baseline_head_rate=baseline)
        self.reference_rebased=False
        self.reference_rebase_reason='not_required'
        self.unified_arrival=getattr(model.config,'plan_kind_policy','off') in ('unified_first_arrival_v5','unified_first_arrival_v6')
        if self.controller.reference_times.size and isinstance(raw,dict) and isinstance(raw.get('condition'),dict):
            reference=GenerationCondition.from_dict(raw['condition']).to_dict()
            effective=condition.to_dict()
            def same(left,right):
                if isinstance(left,dict):return left.keys()==right.keys() and all(same(left[k],right[k]) for k in left)
                return bool(np.isclose(float(left),float(right),atol=1e-5,rtol=0.))
            if not same(reference,effective):
                self.controller.reference_times=np.empty(0,dtype=np.float64)
                self.controller.reference_values=np.empty(0,dtype=np.float64)
                self.reference_rebased=True
                self.reference_rebase_reason='saved_curve_condition_differs_from_effective_condition'
        self.active=self.controller.active and not self.controller._neutral()
        self.preview_only=(self.unified_arrival
            and isinstance(raw,dict) and str(raw.get('method','')).startswith('learned_')
            and raw.get('edited') is not True)
        if self.preview_only:self.active=False
        # The curve describes a seconds-scale envelope, whereas the plan grid
        # retains sharp music-aligned peaks. Edit the exact time-weighted mean
        # per curve bin, then apply that bin's ratio to every fine cell. Rest
        # boundaries are integrated separately below, not used as bin edges.
        native=rates[:,[1,0]]
        self.duration=float(song.audio.duration_sec)
        self.native_event_rate=native[:,0].detach().cpu().numpy().astype(np.float64)
        native_values=native.detach().cpu().numpy().astype(np.float64)
        supplied_edges=raw.get('interval_edges_sec') if isinstance(raw,dict) else None
        if supplied_edges is not None:
            curve_edges=np.asarray(supplied_edges,dtype=np.float64)
            if curve_edges.ndim!=1 or len(curve_edges)<2 or not np.isfinite(curve_edges).all() or np.any(np.diff(curve_edges)<=0):
                raise ValueError('interval_edges_sec must contain increasing finite times')
            if curve_edges[0]>0 or curve_edges[-1]<self.duration:
                raise ValueError('interval_edges_sec must cover the audio duration')
            curve_edges=np.unique(np.clip(curve_edges,0.,self.duration))
            self.curve_scale_source='interval_edges_sec'
            self.curve_bin_seconds=None
        else:
            width=float(raw.get('curve_bin_seconds',2.) if isinstance(raw,dict) else 2.)
            if not math.isfinite(width) or width<=0:raise ValueError('curve_bin_seconds must be positive and finite')
            curve_edges=np.r_[np.arange(0.,self.duration,width),self.duration]
            self.curve_scale_source='curve_bin_seconds'
            self.curve_bin_seconds=width
        # Integrate piecewise-constant native plan cells exactly at all bin edges.
        cell_edges=np.unique(np.clip(np.r_[0.,self.seconds,self.duration],0.,self.duration))
        owners=(np.searchsorted(self.seconds,cell_edges[:-1],side='right')-1).clip(0,len(self.seconds)-1)
        widths=np.diff(cell_edges)
        prefix=np.vstack((np.zeros((1,2)),np.cumsum(native_values[owners]*widths[:,None],axis=0)))
        edge_owners=(np.searchsorted(cell_edges,curve_edges,side='right')-1).clip(0,len(widths)-1)
        integrals=prefix[edge_owners]+native_values[owners[edge_owners]]*(curve_edges-cell_edges[edge_owners])[:,None]
        means=np.diff(integrals,axis=0)/np.diff(curve_edges)[:,None]
        centers=(curve_edges[:-1]+curve_edges[1:])*.5
        if self.active:
            mean_tensor=torch.as_tensor(means,device=native.device,dtype=native.dtype)
            adjusted_means=self.controller._adjust_rates(mean_tensor,centers).detach().cpu().numpy().astype(np.float64)
            ratios=np.divide(adjusted_means,means,out=np.ones_like(means),where=means>0.)
            bins=(np.searchsorted(curve_edges,self.seconds,side='right')-1).clip(0,len(means)-1)
            adjusted=native_values*ratios[bins]
        else:
            ratios=np.ones_like(means)
            adjusted=native_values
        self.curve_edges=curve_edges
        self.event_bin_ratios=ratios[:,0]
        self._arrival_curve_tensors={}
        self.adjusted_event_rate=adjusted[:,0]
        self.head_rate=adjusted[:,1]
        self.head_counts=counts[:,0].detach().cpu().numpy()
        # Constant plan cells, with explicit rest edges, give exact cached
        # cumulative hazards and avoid another model/audio read per candidate.
        edges=np.r_[0.,self.seconds,self.duration,curve_edges]
        if self.active:
            for low,high in self.controller.rest_regions:edges=np.r_[edges,low,high]
        self.hazard_edges=np.unique(np.clip(edges,0.,self.duration))
        starts=self.hazard_edges[:-1]
        owners=np.searchsorted(self.seconds,starts,side='right')-1
        owners=owners.clip(0,len(self.seconds)-1)
        self.native_hazard=self.native_event_rate[owners]
        hazard_bins=(np.searchsorted(curve_edges,starts,side='right')-1).clip(0,len(means)-1)
        self.adjusted_hazard=self.native_hazard*ratios[hazard_bins,0]
        if self.active:
            midpoint=(self.hazard_edges[:-1]+self.hazard_edges[1:])*.5
            self.adjusted_hazard[self.controller.rest_mask(midpoint)]=0.
        widths=np.diff(self.hazard_edges)
        self.native_prefix=np.r_[0.,np.cumsum(self.native_hazard*widths)]
        self.adjusted_prefix=np.r_[0.,np.cumsum(self.adjusted_hazard*widths)]

    def _init_final_rate_edits(self,args,song):
        """Portable relative edits of the final law; no raw plan calibration.

        A v5 plan channel is only one feature of the final intensity. Neither
        its other untrained channels nor that partial feature define heads/s.
        Saved reference knots remain the reference across condition changes.
        """
        from .curve import apply_curve_to_composer
        raw=getattr(args,'intensity_curve_file',None)
        if isinstance(raw,(str,Path)) and str(raw):raw=json.loads(Path(raw).read_text(encoding='utf-8-sig'))
        self.duration=float(song.audio.duration_sec)
        baseline=float(raw.get('baseline_head_rate',1.)) if isinstance(raw,dict) else 1.
        if not math.isfinite(baseline) or baseline<=0:baseline=1.
        self.controller=apply_curve_to_composer(raw,duration_sec=self.duration,
            effective_start_sec=0.,effective_end_sec=self.duration,
            mode=getattr(args,'intensity_curve_mode','follow'),span_mode='full',
            strength=getattr(args,'intensity_curve_strength',.65),baseline_head_rate=baseline)
        self.unified_arrival=True;self.relative_final_rate=True
        self.reference_rebased=False;self.reference_rebase_reason='relative_edits_preserve_saved_reference'
        automatic=(isinstance(raw,dict) and (str(raw.get('method','')).startswith('learned_') or raw.get('preview_only') is True))
        # Old UI saves incorrectly set edited=true even when every knot was
        # unchanged. Actual identity takes precedence over that stale flag.
        identity=bool(self.controller._neutral())
        self.preview_only=bool(automatic and (identity or
            (not self.controller.reference_times.size and raw.get('edited') is not True)))
        self.active=bool(self.controller.active and not identity and not self.preview_only)
        width=float(raw.get('curve_bin_seconds',2.)) if isinstance(raw,dict) else 2.
        if not math.isfinite(width) or width<=0:raise ValueError('curve_bin_seconds must be positive and finite')
        self.curve_edges=np.r_[np.arange(0.,self.duration,width),self.duration]
        self.curve_scale_source='relative_editor_bins';self.curve_bin_seconds=width
        centers=(self.curve_edges[:-1]+self.curve_edges[1:])*.5
        # Unit event/head rates obtain only a dimensionless edit ratio. With
        # no reference, intensity .5 means neutral, rather than a fake Hz target.
        unit=torch.ones(len(centers),2,dtype=torch.float32)
        if self.active:
            if not self.controller.reference_times.size:
                self.controller.reference_times=self.controller.point_times.copy()
                self.controller.reference_values=np.full_like(self.controller.point_values,.5)
            self.event_bin_ratios=self.controller._adjust_rates(unit,centers)[:,0].numpy().astype(np.float64)
        else:self.event_bin_ratios=np.ones(len(centers))
        self._arrival_curve_tensors={}

    def _integral(self,seconds,adjusted=False):
        query=np.clip(np.asarray(seconds,dtype=np.float64),0.,self.duration)
        index=np.searchsorted(self.hazard_edges,query,side='right')-1
        index=index.clip(0,len(self.native_hazard)-1)
        rates=self.adjusted_hazard if adjusted else self.native_hazard
        prefix=self.adjusted_prefix if adjusted else self.native_prefix
        return prefix[index]+rates[index]*(query-self.hazard_edges[index])

    def _arranged_integral(self,start,seconds,adjusted=False,*,arrangement_gain=1.,arrangement_end_second=None):
        total=self._integral(seconds,adjusted)-self._integral(start,adjusted)
        if arrangement_end_second is None:return total
        middle=np.maximum(start,np.minimum(seconds,arrangement_end_second))
        local=self._integral(middle,adjusted)-self._integral(start,adjusted)
        return total+(arrangement_gain-1)*local

    def timing_bias(self,start,seconds,**arrangement):
        seconds=np.asarray(seconds,dtype=np.float64)
        if not self.active:return np.zeros_like(seconds)
        index=(np.searchsorted(self.hazard_edges,seconds,side='right')-1).clip(0,len(self.native_hazard)-1)
        # The floor only defines finite likelihood ratios at zero-rate cells;
        # explicit rest support is still masked by the generation caller.
        ratio=np.log(self.adjusted_hazard[index].clip(1e-12)/self.native_hazard[index].clip(1e-12))
        extra=(self._arranged_integral(start,seconds,True,**arrangement)
               -self._arranged_integral(start,seconds,False,**arrangement))
        return ratio-extra

    def kind_bias(self,start,end,**arrangement):
        if not self.active:return 0.,0.
        old=max(0.,float(self._arranged_integral(start,end,False,**arrangement)))
        new=max(0.,float(self._arranged_integral(start,end,True,**arrangement)))
        note=float(np.log(max(-np.expm1(-new),1e-12))-np.log(max(-np.expm1(-old),1e-12)))
        return note,old-new

    def first_arrival(self,result,mode=None):
        """Explicit curve edits transform ONE final law, including its tail.

        No independent kind bias/timing bias is applied to this contract.
        Device lookup tables are built once; candidate rates never visit CPU.
        """
        if not self.active:
            kinds=(result['execution_kind_logits'][0,-1,int(mode)] if mode is not None
                   else result['kind_logits'][0,-1])
            timing=(result['execution_delta_logits'][0,-1,int(mode)] if mode is not None
                    else result['delta_logits'][0,-1])
            return kinds,timing
        from .stream_arrival import first_arrival
        rates=result['arrival_log_rates'][0,-1]
        seconds=result['arrival_seconds'][0,-1]
        allowed=result['arrival_allowed'][0,-1].bool()
        start=result['arrival_start'][0,-1]
        stop=result['arrival_stop'][0,-1]
        if mode is not None:rates=rates[int(mode)]
        if self.active:
            key=(str(rates.device),rates.dtype)
            if key not in self._arrival_curve_tensors:
                self._arrival_curve_tensors[key]=(
                    torch.as_tensor(self.curve_edges,device=rates.device,dtype=seconds.dtype),
                    torch.as_tensor(self.event_bin_ratios,device=rates.device,dtype=rates.dtype),
                    torch.as_tensor(self.controller.rest_regions,device=rates.device,dtype=seconds.dtype).reshape(-1,2))
            edges,ratios,rests=self._arrival_curve_tensors[key]
            index=(torch.searchsorted(edges,seconds.contiguous(),right=True)-1).clamp(0,ratios.numel()-1)
            factor=ratios[index]
            if rests.numel():
                in_rest=((seconds[:,None]>=rests[:,0])&(seconds[:,None]<rests[:,1])).any(-1)
                factor=factor.masked_fill(in_rest,0.)
            values=F.softplus(rates.float())*factor
            # Stable inverse softplus, including exact zero rate for user rests.
            rates=values+(-torch.expm1(-values)).log()
        count=rates.size(0) if rates.ndim==2 else None
        if count is not None:
            law=first_arrival(rates,seconds[None],start.expand(count),stop.expand(count),allowed[None])
            joint=law['joint'].masked_fill(~allowed[None] | torch.isneginf(rates),-torch.inf)
            mode_note=joint.logsumexp(-1)
            prior=result.get('execution_prior_logits')
            log_prior=(prior[0,-1].float().log_softmax(-1) if prior is not None
                       else rates.new_full((count,),-math.log(count)))
            note=torch.logsumexp(log_prior+mode_note,-1)
            tail=torch.logsumexp(log_prior+law['log_tail'],-1)
            joint=torch.logsumexp(log_prior[:,None]+joint,-2)
            conditional=(joint-note).masked_fill(~torch.isfinite(note),-torch.inf)
        else:
            law=first_arrival(rates,seconds,start,stop,allowed)
            joint=law['joint'].masked_fill(~allowed | torch.isneginf(rates),-torch.inf)
            note=joint.logsumexp(-1);tail=law['log_tail']
            conditional=(joint-note).masked_fill(~torch.isfinite(note),-torch.inf)
        kinds=result['kind_logits'][0,-1].new_full((5,),-torch.inf)
        kinds[NOTE]=note
        # EOS and WAIT share the same censored mass; support masking is external.
        kinds[WAIT]=tail;kinds[EOS]=tail
        return kinds,conditional

    def report(self):
        if getattr(self,'relative_final_rate',False):
            return dict(active=self.active,preview_only=self.preview_only,mode=self.controller.mode,
                strength=self.controller.strength,reference_rebased=False,
                reference_rebase_reason=self.reference_rebase_reason,
                curve_application='relative_edit_of_final_rate_v2',
                rate_integration='disjoint_candidate_cells_final_rate',
                timing_transform='shared_first_arrival_reintegration',
                curve_scale_source=self.curve_scale_source,curve_bin_seconds=self.curve_bin_seconds,
                final_rate_multiplier=dict(min=float(self.event_bin_ratios.min()),
                    max=float(self.event_bin_ratios.max()),mean=float(self.event_bin_ratios.mean())),
                head_budget='not_inferred_from_partial_or_untrained_plan_channels')
        width=np.diff(self.hazard_edges)
        def summary(rate):
            return dict(mean_per_second=float(np.dot(rate,width)/max(self.duration,1e-12)),
                        min_per_second=float(np.min(rate)),max_per_second=float(np.max(rate)))
        target=(self.controller._rates_at(self.hazard_edges[:-1]) if self.controller.active else
                np.interp(self.hazard_edges[:-1],self.seconds,self.head_rate))
        return dict(active=self.active,preview_only=getattr(self,'preview_only',False),mode=self.controller.mode,strength=self.controller.strength,
            reference_rebased=self.reference_rebased,reference_rebase_reason=self.reference_rebase_reason,
            rate_integration=('disjoint_candidate_cells_final_rate' if self.unified_arrival else 'exact_piecewise_constant_plan_cells'),
            timing_transform=('shared_first_arrival_reintegration' if self.unified_arrival else 'first_arrival_likelihood_ratio'),
            curve_application='bin_mean_multiplicative_v1',curve_scale_source=self.curve_scale_source,
            curve_bin_seconds=self.curve_bin_seconds,
            target_head_rate=summary(target),native_event_rate=summary(self.native_hazard),
            adjusted_event_rate=summary(self.adjusted_hazard))
    def allows(self,second,heads):
        if not self.active:return True
        if self.controller.is_in_rest_region(second):return False
        if getattr(self,'relative_final_rate',False):return True
        if self.controller.mode not in ('hard','strict'):return True
        region=int(second//2);a=region*2;b=min(self.duration,a+2)
        times=np.r_[a,self.seconds[(self.seconds>a)&(self.seconds<b)],b]
        rate=np.interp(times,self.seconds,self.head_rate)
        limit=int(math.ceil(float(np.trapezoid(rate,times))))
        return self.counts[region]+heads<=limit
    def commit(self,second,heads):self.counts[int(second//2)]+=heads


def replay_stream_prefix(prefix,context_factory,guard_factory,base_curve,clock):
    """Rebuild every prefix-dependent state without sharing branch mutations."""
    from copy import copy
    context=context_factory();guard=guard_factory();curve=copy(base_curve);curve.counts=Counter()
    points=[]
    for step in prefix:
        context.commit(step)
        if step.kind==NOTE:
            point=EventPoint(step.end,step.text);points.append(point);guard.commit(point)
            curve.commit(second_at_beat(clock,step.end),len(event_metadata(step.text).heads))
    return context,guard,curve,points

@torch.no_grad()
def continuation_observation(steps):
    """Describe committed runs without a musical-quality label or rejection."""
    from .stream_continuation import ContinuationState,typed_event
    state=ContinuationState('pattern_runs_v2')
    names=('same_configuration_run','button_fast_run','exact_period2_run','motion_pattern_run',
           'template_run','type_set_run','touch_only_run','same_gap_run')
    result={name:dict(count=0) for name in names}
    notes=[];buttons={}
    def record(name,count,first,last,**extra):
        if count<=result[name]['count']:return
        result[name]=dict(count=int(count),start_event=first[0],end_event=last[0],
            start_beat=str(first[1].end),end_beat=str(last[1].end),
            start_second=float(first[1].end_second),end_second=float(last[1].end_second),
            elapsed_seconds=float(last[1].end_second-first[1].end_second),**extra)
    for step in steps:
        state.append(step)
        if step.kind!=NOTE:
            buttons={};continue
        notes.append((len(notes)+1,step));last=notes[-1]
        for name,count in (('same_configuration_run',state.exact_count),('exact_period2_run',state.period2_count),
            ('template_run',state.template_count),('type_set_run',state.type_count),('touch_only_run',state.touch_count),
            ('same_gap_run',state.gap_count)):
            if count:
                extra={}
                if name=='same_configuration_run':extra['configuration']=step.text
                if name=='same_gap_run':extra.update(gap_beats=str(step.end-step.start),elapsed_beats=float(state.gap_elapsed))
                record(name,count,notes[-count],last,**extra)
        if state.motion_count:
            record('motion_pattern_run',state.motion_count,notes[-state.motion_count-1],last,
                   count_unit='transitions',rotation_steps=list(state.motion_relation))
        members=typed_event(step.text)[1]
        buttons={key:(buttons[key][0]+1,buttons[key][1])
                 if key in buttons and step.end-step.start<=Fraction(1,2) else (1,last) for key in members}
        for key,(count,first) in buttons.items():record('button_fast_run',count,first,last,button=key,max_gap_beats='1/2')
    return dict(schema='composer_continuation_observation_v2',event_count=len(notes),
        scope='descriptive_runs_not_bad_chart_labels; actual_committed_WAIT_resets_runs',**result)


@torch.no_grad()
def generate(args,*,song_override=None,model_override=None,payload_override=None):
    resolve_temperatures(args)
    started=time.perf_counter();device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    torch.set_num_threads(2)
    model,payload=load(args.checkpoint,device) if model_override is None else (model_override,payload_override)
    model.eval();condition=_condition(args,payload)
    tracking=float(getattr(args,'audio_tracking_strength',0.))
    if not math.isfinite(tracking) or not 0<=tracking<=1:raise ValueError('audio_tracking_strength must be in [0,1]')
    if tracking>0 and getattr(model.config,'phrase_context_policy','off')=='off':
        raise ValueError('This checkpoint has no trained phrase context; audio_tracking_strength must be 0')
    if hasattr(model,'set_audio_tracking_strength'):model.set_audio_tracking_strength(tracking)
    elif tracking:raise ValueError('model does not support audio tracking')
    vocab=DeltaVocabulary.from_dict(payload['delta_vocab'])
    checkpoint_epoch=payload.get('epoch');optimizer_steps=payload.get('optimizer_steps')
    # Do not retain mapped checkpoint tensors while a trainer replaces its file.
    if model_override is None:
        payload.pop('model_state_dict',None);payload.pop('optimizer_state_dict',None);payload.pop('training_state',None)
    if song_override is None:
        audio=extract_rational_audio(args.audio,cache_dir=Path(args.checkpoint).parent/'audio_cache',evidence_profile='balanced_evidence_v1')
        tempo=normalize_tempo_map(json.loads(Path(args.tempo_map).read_text(encoding='utf-8-sig'))) if getattr(args,'tempo_map',None) else [EventTempo(Fraction(0),args.bpm or audio.tempo_bpm)]
        meters=normalize_meter_map(json.loads(Path(args.meter_map).read_text(encoding='utf-8-sig'))) if getattr(args,'meter_map',None) else None
        song=organize_song(audio,tempo,args.first,meters=meters,max_seconds=999.,quality_profile='musical_evidence_v1')
    else:song=song_override
    clock=TempoClock(song.tempo,song.first);duration=float(song.audio.duration_sec);end=beat_at_second(clock,duration)
    context=StreamInferenceContext(song,model.codec,vocab,condition,lead_in=model.config.history_events,
        audio_grid_seconds=model.config.audio_grid_seconds,
        history_window_policy=model.config.history_window_policy,rollout_steps=model.config.rollout_steps,
        continuation_policy=model.config.continuation_policy,timing_output_policy=model.config.timing_output_policy,
        phrase_context_policy=getattr(model.config,'phrase_context_policy','off'),
        candidate_state_policy=getattr(model.config,'candidate_state_policy','cursor_v1'),
        training_window_policy=getattr(model.config,'training_window_policy','block_v1'),
        max_phrase_events=getattr(model.config,'max_phrase_events',64))
    context.set_draft_policy(getattr(model.config,'draft_policy','off'))
    batch=to_device_batch(context.current_batch(),device)
    cache=model.encode_audio(batch['song_audio'],batch['song_mask'],batch['song_seconds'],batch['song_beats'])
    condition,song_profile_report=resolve_song_profile(model,cache,condition,args,payload)
    context.condition=condition.to_vector()
    batch['condition']=condition.to_vector(device=device)[None]
    song_response_choice=None
    response=getattr(model,'song_response',None)
    if getattr(model.config,'song_response_policy','off')=='unified_profile_response_v2':
        song_response_choice=int(cache['unified_style']['choice'])
    elif response is not None:
        scores=response.song_prior(cache['global'],cache['global_mask'],batch['condition'])
        mode=int(getattr(args,'song_response_mode',-1))
        if mode < -1 or mode >= scores.shape[-1]:raise ValueError('Invalid song_response_mode')
        response_seed=int(song_profile_report['seed']) ^ 0x5A17C9
        response_generator=torch.Generator(device=device).manual_seed(response_seed)
        song_profile_report['response_seed']=response_seed
        song_response_choice=(int(torch.multinomial(scores.softmax(-1),1,generator=response_generator)[0,0]) if mode==-1 else mode)
    elif int(getattr(args,'song_response_mode',-1))!=-1:
        raise ValueError('This checkpoint has no trained whole-song response modes')
    context.song_response_choice=song_response_choice
    if model.config.plan_kind_policy!='off':
        cache=model.prepare_plan_cache(cache,batch['condition'],batch['song_inverse'],batch['audio_end_sec'])
    curve=_Curve(args,song,model,cache,condition)
    generator=torch.Generator(device=device).manual_seed(int(args.seed))
    guard=EventGuard(song.tempo,song.first,duration,min_same_head_sec=args.min_same_head_ms/1000.,
        touch_layout_policy=args.touch_layout_policy,intercept_tap_on_slide=True,
        physical_policy=getattr(args,'physical_policy','runtime_hard_v2'))
    points=[];cursor=Fraction(0);waits=0;retries=0;timing_retries=0;forced_waits=0;reason='budget'
    model_diagnostic_sums=None;model_diagnostic_count=0
    timing_observation=dict(total=None,samples=0,decisions=0)
    sampling_observation=dict(retry_policy='joint_event_rejection_v2',
        scope='all_trial_rollouts_including_rejected_candidates_not_only_exported_notes')
    diagnostic_fields=('phrase_residual_rms','phrase_ordered_anchor_residual_rms',
                       'phrase_ordered_reference_residual_rms','phrase_ordered_actor_residual_rms')
    def model_diagnostics():
        if model_diagnostic_sums is None:return None
        means=(model_diagnostic_sums/max(1,model_diagnostic_count)).cpu().tolist()
        return dict(forward_queries=model_diagnostic_count,mean_reference_weights=means[:5],
                    **dict(zip(diagnostic_fields,means[5:])))
    maximum=args.max_events or 100000
    deltas=[Fraction(x) for x in model.config.delta_beats]
    step_index=0
    def advance(stop_beat,step_budget,deadline=None):
        nonlocal points,cursor,waits,retries,timing_retries,forced_waits,reason,step_index,context,guard,curve,generator,model_diagnostic_sums,model_diagnostic_count
        for step_index in range(step_index,step_index+step_budget):
            if getattr(args,'search_policy','phrase_v1')=='legacy' and len(points)>=maximum:reason='max_events';break
            if cursor>=stop_beat:reason='audio_end' if getattr(args,'search_policy','phrase_v1')=='legacy' else 'span_complete';break
            if deadline is not None and time.perf_counter()>=deadline:reason='time_budget';break
            if len(points)>=maximum:reason='max_events';break
            if cursor>=end:reason='audio_end';break
            source_batch=attach_draft_runtime(context,context.current_batch(),model)
            batch=to_device_batch({k:v for k,v in source_batch.items()
                if k not in ('song_audio','song_mask','song_seconds','song_beats')},device)
            result=model(batch,audio_cache=cache)
            if 'phrase_reference_weights' in result:
                reference=result['phrase_reference_weights'][0,-1].detach().float()
                values=torch.cat((reference,*[(result[field][0,-1].detach().float().reshape(1)
                    if field in result else reference.new_zeros(1)) for field in diagnostic_fields]))
                model_diagnostic_sums=(values.clone() if model_diagnostic_sums is None else model_diagnostic_sums+values)
                model_diagnostic_count+=1
            selected_mode=None
            if getattr(model.config,'phrase_execution_policy','off')=='component_modes_v2':
                from .stream_phrase_runtime import ensure_phrase_mode
                selected_mode=ensure_phrase_mode(model,context,result,batch,generator,temperature=args.phrase_mode_temperature)
            unified_arrival=None
            if getattr(model.config,'plan_kind_policy','off') in ('unified_first_arrival_v5','unified_first_arrival_v6'):
                kind_values,unified_arrival=curve.first_arrival(result,selected_mode)
            else:
                kind_values=result['execution_kind_logits'][0,-1,selected_mode] if selected_mode is not None else result['kind_logits'][0,-1]
            kinds=kind_logits_for_audio(kind_values,cursor,end)
            start_second=second_at_beat(clock,cursor)
            horizon_second=second_at_beat(clock,min(cursor+2,end))
            arrangement={}
            if curve.active and 'occurrence_arrangement_gain' in result:
                gain,boundary=torch.stack((result['occurrence_arrangement_gain'][0,-1].double(),
                    result['occurrence_arrangement_end_second'][0,-1])).detach().cpu().tolist()
                arrangement=dict(arrangement_gain=gain,arrangement_end_second=boundary)
            if unified_arrival is None:
                note_bias,tail_bias=curve.kind_bias(start_second,horizon_second,**arrangement)
                kinds[NOTE]+=note_bias
                kinds[WAIT]+=tail_bias
                kinds[EOS]+=tail_bias
            kind=_sample(kinds,args.pointer_temperature,generator)
            if kind==EOS:
                reason='learned_eos'
                if getattr(args,'search_policy','phrase_v1')!='legacy':cursor=end
                break
            if kind==WAIT:
                nxt=cursor+2
                meta=dict(phrase_mode=selected_mode,phrase_mode_start=float(batch['phrase_start_beat'][0,-1])) if selected_mode is not None else {}
                context.commit(StreamStep(WAIT,cursor,nxt,max(0.,second_at_beat(clock,cursor)),second_at_beat(clock,nxt),**meta))
                cursor=nxt;waits+=1;continue
            deltas=current_timing_deltas(model,result,cursor)
            delta_values=(unified_arrival if unified_arrival is not None else
                result['execution_delta_logits'][0,-1,selected_mode] if selected_mode is not None else result['delta_logits'][0,-1])
            timing=note_delta_logits_for_audio(delta_values,deltas,cursor,end,
                clock,duration,first_step=step_index==0)
            seconds=np.asarray([second_at_beat(clock,cursor+d) for d in deltas])
            if curve.active and unified_arrival is None:
                timing+=torch.as_tensor(curve.timing_bias(start_second,seconds,**arrangement),device=device)
                timing=timing.masked_fill(torch.as_tensor(curve.controller.rest_mask(seconds),device=device),-torch.inf)
            if not bool(torch.isfinite(timing).any()):
                if end-cursor<=2:
                    reason='tail_no_legal_onset'
                    if getattr(args,'search_policy','phrase_v1')!='legacy':cursor=end
                    break
                kind=WAIT;nxt=cursor+2;forced_waits+=1
            else:
                def at_time(delta_id,beat):
                    from .stream_proposal import prepare_selected_candidate
                    selected_batch,selected_result=prepare_selected_candidate(model,context,batch,result,beat,cache)
                    actual_seconds=torch.full_like(selected_batch['step_second'],second_at_beat(clock,beat))
                    ids=torch.full_like(selected_batch['history_delta'],delta_id)
                    if model.config.event_family_policy in ('shared_continuation_v1','shared_music_mixture_v2'):
                        if hasattr(model,'lane_load_projection'):
                            ctx,load,selected_result=model.candidate_action_state(selected_result,selected_batch,cache,
                                actual_seconds,return_button_load=True)
                            proposal=dict(context=ctx[0,-1],button_load=load[0,-1])
                        else:
                            ctx,selected_result=model.candidate_action_state(selected_result,selected_batch,cache,actual_seconds)
                            proposal=dict(context=ctx[0,-1])
                        proposal['family_logits']=model.family_logits_for_action(proposal['context'],
                            **({'audio_logits':selected_result['_execution_audio_family_logits'][0,-1]}
                               if model.config.event_family_policy=='shared_music_mixture_v2' and not hasattr(model,'phrase_execution') else {}))
                    elif hasattr(model,'lane_load_projection'):
                        ctx,load=model.action_context_for_delta(selected_result,selected_batch,ids,cache,event_seconds=actual_seconds,return_button_load=True)
                        proposal=dict(context=ctx[0,-1],button_load=load[0,-1])
                    else:
                        proposal=dict(context=model.action_context_for_delta(selected_result,selected_batch,ids,cache,event_seconds=actual_seconds)[0,-1])
                    duration_context=(model.duration_context_at(selected_result,selected_batch,actual_seconds,cache)
                                      if hasattr(model,'duration_context_at') else None)
                    if duration_context is not None:
                        from .stream_duration import select_duration_context
                        proposal['duration_context']=select_duration_context(duration_context,
                            torch.tensor([selected_batch['step_second'].numel()-1],device=device))
                    if model.config.event_family_policy in ('audio_semantic_v2','audio_prior_transition_v3','audio_state_phrase_v4'):
                        families=model.family_context_at(cache,actual_seconds,selected_batch['song_inverse'],selected_batch,**({'phrase_output':selected_result} if model.config.event_family_policy=='audio_state_phrase_v4' else {}))
                        proposal['family_context']=families['full'][0,-1]
                        if 'full_logits' in families:proposal['family_logits']=families['full_logits'][0,-1]
                    if getattr(model.config,'transition_policy','off') in ('music_exit_v1','music_exit_v2','music_exit_v3'):
                        transition=model.transition_logits_at(cache,actual_seconds,selected_batch['song_inverse'],selected_batch)[0,-1]
                        proposal['motion_keep_logit']=transition[1]
                        proposal['motion_reference_shape']=selected_result['motion_reference_shape'][0,-1]
                        proposal['template_keep_logit']=transition[2]
                        proposal['template_reference_shape']=torch.where(selected_batch['history_kind'][0,-1].eq(NOTE),
                            selected_batch['history_shape'][0,-1],selected_batch['history_shape'].new_tensor(-1))
                    proposal.update(execution_options(model,context,selected_result,selected_batch,
                        proposal['context'],generator,temperature=getattr(args,'phrase_mode_temperature',1.),beat=beat))
                    return proposal
                if 'timing_grid_ids' in result:
                    if timing_observation['decisions']%16==0:
                        from .stream_timing import ternary_probability_stages
                        ids=result['timing_grid_ids']
                        if ids.ndim==3:ids=ids[0,-1]
                        values=ternary_probability_stages(result['delta_logits'][0,-1],delta_values,timing,
                            ids)
                        timing_observation['total']=(values if timing_observation['total'] is None else timing_observation['total']+values)
                        timing_observation['samples']+=1
                    timing_observation['decisions']+=1
                accepted,delta_id,failed,failed_times=sample_timed_event(model,timing,deltas,cursor,at_time,
                    int(result['reference_phase'][0,-1]),result.get('reference_phase_mask',None)[0,-1]
                        if 'reference_phase_mask' in result else None,guard,generator,
                    pointer_temperature=args.pointer_temperature,action_temperature=args.action_temperature,
                    timing_grid_ids=result.get('timing_grid_ids'),
                    timing_group_count=result.get('timing_group_count'),
                    timing_keep_mask=result.get('timing_keep_mask'),
                    repeat_delta_id=int(result['repeat_delta_id'][0,-1]) if 'repeat_delta_id' in result else -1,
                    motion_phase_distribution=result['motion_phase_distribution'][0,-1]
                        if 'motion_phase_distribution' in result else None,
                    accepts_extra=lambda pt:curve.allows(
                        second_at_beat(clock,pt.beat),len(event_metadata(pt.note_text).heads)))
                retries+=failed;timing_retries+=failed_times
                record_sampling_trace(sampling_observation,getattr(guard,'last_timed_sampling_trace',None))
                if accepted is not None:
                    nxt=accepted.beat
                    heads=len(event_metadata(accepted.note_text).heads)
                    points.append(accepted);curve.commit(second_at_beat(clock,nxt),heads)
                    context.commit(StreamStep(NOTE,cursor,nxt,max(0.,second_at_beat(clock,cursor)),second_at_beat(clock,nxt),accepted.note_text,
                        **execution_metadata(context,nxt)))
                    cursor=nxt
                    if len(points)%100==0:print('composer_generation_progress '+json.dumps(dict(events=len(points),beat=float(cursor),duration_sec=duration)),flush=True)
                    continue
                if end-cursor<=2 and getattr(args,'search_policy','phrase_v1')=='legacy':reason='tail_rejected_configurations';break
                if getattr(args,'search_policy','phrase_v1')!='legacy':
                    reason='physical_dead_end';break
                kind=WAIT;nxt=cursor+2;forced_waits+=1
            meta=dict(phrase_mode=selected_mode,phrase_mode_start=float(batch['phrase_start_beat'][0,-1])) if selected_mode is not None else {}
            context.commit(StreamStep(WAIT,cursor,nxt,max(0.,second_at_beat(clock,cursor)),second_at_beat(clock,nxt),**meta))
            cursor=nxt;waits+=1
    search_report={'policy':'legacy','candidate_count':1}
    if getattr(args,'search_policy','phrase_v1')=='legacy':
        advance(end,maximum+max(100,math.ceil(float(end)*2)))
    else:
        from copy import copy
        from .stream_search import search_stream
        base_curve=curve
        audio_bank=context.bank
        def rollout(prefix,seed,stop_beat,deadline=None):
            nonlocal points,cursor,waits,retries,timing_retries,forced_waits,reason,step_index,context,guard,curve,generator,model_diagnostic_sums,model_diagnostic_count
            def context_factory():
                rebuilt=StreamInferenceContext(song,model.codec,vocab,condition,lead_in=model.config.history_events,
                    audio_bank=audio_bank,audio_grid_seconds=model.config.audio_grid_seconds,
                    history_window_policy=model.config.history_window_policy,rollout_steps=model.config.rollout_steps,
                    continuation_policy=model.config.continuation_policy,timing_output_policy=model.config.timing_output_policy,
                    phrase_context_policy=getattr(model.config,'phrase_context_policy','off'),
        candidate_state_policy=getattr(model.config,'candidate_state_policy','cursor_v1'),
        training_window_policy=getattr(model.config,'training_window_policy','block_v1'),
        max_phrase_events=getattr(model.config,'max_phrase_events',64))
                rebuilt.set_draft_policy(getattr(model.config,'draft_policy','off'))
                rebuilt.song_response_choice=song_response_choice
                return rebuilt
            def guard_factory():
                return EventGuard(song.tempo,song.first,duration,min_same_head_sec=args.min_same_head_ms/1000.,
                    touch_layout_policy=args.touch_layout_policy,intercept_tap_on_slide=True,
                    physical_policy=getattr(args,'physical_policy','runtime_hard_v2'))
            context,guard,curve,points=replay_stream_prefix(prefix,context_factory,guard_factory,base_curve,clock)
            cursor=prefix[-1].end if prefix else Fraction(0)
            anchor_second=second_at_beat(clock,cursor)
            waits=sum(s.kind==WAIT for s in prefix);retries=timing_retries=forced_waits=0
            step_index=len(prefix);reason='step_budget'
            model_diagnostic_sums=None;model_diagnostic_count=0
            generator=torch.Generator(device=device).manual_seed(seed)
            advance(stop_beat,int(getattr(args,'phrase_step_budget',256)),deadline)
            return dict(steps=list(context._committed),points=list(points),cursor=cursor,reason=reason,
                retries=retries,timing_retries=timing_retries,forced_waits=forced_waits,guard=guard,
                anchor_second=anchor_second,model_diagnostics=model_diagnostics())
        try:
            selected,search_report=search_stream(rollout,song,condition,args,end,clock,base_curve,audio_bank=audio_bank,codec=model.codec)
        except ValueError as exc:
            if getattr(exc,'diagnostics',None) is not None:
                exc.diagnostics.update(checkpoint_epoch=checkpoint_epoch,optimizer_steps=optimizer_steps)
            raise
        rollout(selected,int(args.seed),selected[-1].end if selected else Fraction(0))
        reason=search_report['stop_reason']
        totals=search_report['search_totals']
        retries=totals['configuration_retries'];timing_retries=totals['rejected_onset_attempts'];forced_waits=totals['forced_waits']
        guard.checks=totals['guard_checks'];guard.rejections=totals['guard_rejections'];guard.reason_counts=Counter(totals['guard_reasons'])
        search_report['retry_counter_scope']='all_searched_candidates'
    text,_=compile_event_points(points,tempo_changes=song.tempo,first=song.first,
        end_beat=Fraction(math.ceil(float(end)*4),4),level=str(condition.level),difficulty=condition.difficulty,
        strict_notes=True,player_compatible=True,build_ir=False)
    physical=process_chart_points(points,song.tempo,song.first,guard.config)
    if getattr(args,'search_policy','phrase_v1')!='legacy':
        if physical.coverage.get('parse_errors') or any(guard.enforced(x) for x in physical.conflicts_detected):
            raise ValueError('final physical validation failed; chart not exported')
        search_report['final_physical_gate']='passed'
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(text,encoding='utf-8')
    from .configuration_observation import configuration_observation
    from .structure_metrics import structure_metrics
    from .stream_continuation import continuation_dim
    from .stream_rhythm_metrics import conditioned_rhythm_summary
    phrase_index=getattr(context,'_phrase',None)
    strata=(np.searchsorted(phrase_index.boundaries,[float(p.beat) for p in points],side='right')-1
            if phrase_index is not None else None)
    report=dict(schema='maichart-chart-composer-generation-v2',family='chart_composer_v1',architecture_profile=PROFILE,
        checkpoint=str(Path(args.checkpoint).resolve()),checkpoint_epoch=checkpoint_epoch,optimizer_steps=optimizer_steps,
        history_window_policy=model.config.history_window_policy,continuation_policy=model.config.continuation_policy,
        timing_output_policy=model.config.timing_output_policy,
        timing_group_policy=model.config.timing_group_policy,
        transition_policy=getattr(model.config,'transition_policy','off'),
        timing_phase_count=len(model.timing_grid.phase_catalog) if hasattr(model,'timing_grid') else 0,
        event_family_policy=model.config.event_family_policy,
        event_family_audio_weight=getattr(model.config,'event_family_audio_weight',0.),
        timing_grid_audio_policy=getattr(model.config,'timing_grid_audio_policy','off'),
        configuration_retry_semantics='joint_event_rejection_v2',sampling_observation=sampling_observation,
        training_objective_recipe=(payload.get('args') or {}).get('training_objective_recipe','legacy_joint_event_objective'),
        plan_kind_policy=model.config.plan_kind_policy,
        occurrence_source=('unified_first_arrival_with_ordered_draft' if model.config.plan_kind_policy in ('unified_first_arrival_v5','unified_first_arrival_v6') else
            'music_and_NOTE_only_phrase_arrangement' if model.config.plan_kind_policy=='phrase_arranged_hazard_v4' else
            'audio_condition_interval_survival' if model.config.plan_kind_policy=='audio_hazard_v3' else 'legacy_decoder_plus_plan'),
        gap_continuation_policy=model.config.gap_continuation_policy,sensor_load_policy=model.config.sensor_load_policy,
        lane_load_policy=model.config.lane_load_policy,
        motion_continuation_policy=model.config.motion_continuation_policy,
        recovery_policy=getattr(model.config,'recovery_policy','persistent_v1'),
        prefix_augmentation_rate=getattr(model.config,'prefix_augmentation_rate',0.),
        training_prefix_input_policy=(payload.get('args') or {}).get('prefix_augmentation_input_policy','off'),
        continuation_feature_dim=continuation_dim(model.config.continuation_policy),
        transition_exit_weight=getattr(model.config,'transition_exit_weight',0.),
        history_events=model.config.history_events,rollout_steps=model.config.rollout_steps,
        event_count=len(points),seed=args.seed,condition=condition.to_dict(),song_profile=song_profile_report,song_response_choice=song_response_choice,stop_reason=reason,device=device,
        temperature=args.temperature,pointer_temperature=args.pointer_temperature,action_temperature=args.action_temperature,
        stream_steps=(step_index+1 if search_report['policy']=='legacy' else len(context._committed)),wait_steps=waits,forced_waits=forced_waits,configuration_retries=retries,
        rejected_onset_attempts=timing_retries,
        audio_duration_sec=duration,last_head_sec=second_at_beat(clock,points[-1].beat) if points else None,
        elapsed_sec=time.perf_counter()-started,codec_coverage=model.codec.coverage,
        guard=dict(checks=guard.checks,rejections=guard.rejections,reasons=dict(guard.reason_counts)),
        configuration_observation=configuration_observation(points),
        structure_metrics=structure_metrics(points),
        rhythm_detail=conditioned_rhythm_summary([p.beat for p in points],strata),
        continuation_observation=continuation_observation(context._committed),
        phrase_search=search_report,audio_tracking_strength=tracking,
        phrase_context_policy=getattr(model.config,'phrase_context_policy','off'),
        phrase_execution_policy=getattr(model.config,'phrase_execution_policy','off'),
        draft_policy=getattr(model.config,'draft_policy','off'),
        phrase_mode_temperature=getattr(args,'phrase_mode_temperature',1.),
        phrase_execution=execution_report(context._committed),
        duration_audio_policy=getattr(model.config,'duration_audio_policy','off'),
        duration_audio_coverage=(model.duration_audio.coverage() if hasattr(model,'duration_audio') else None),
        duration_objective_policy=model.config.duration_objective_policy,
        duration_calibration_coverage=(model.hold_duration_calibration.coverage() if hasattr(model,'hold_duration_calibration') else None),
        physical_policy=guard.physical_policy,
        curve=curve.report(),
        playability=physical_policy_report(physical,guard),
        timing_probability_stages=dict(fields=['raw','phrase_mode','curve'],
            ternary_mean=((timing_observation['total']/timing_observation['samples']).cpu().tolist() if timing_observation['samples'] else None),
            samples=timing_observation['samples'],scope='every_16_legal_time_decisions_including_trial_rollouts_before_temperature'),
        clock_settings=dict(bpm=float(song.tempo[0].bpm),first=float(song.first),
            bpm_source='explicit_map' if getattr(args,'tempo_map',None) else 'explicit' if args.bpm else 'audio_estimate',
            first_source='supplied_seconds_not_inferred_from_onset_phase'),
        quality_scope='generated_stream_requires_listening_and_playtest')
    output.with_suffix('.composer.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report

def evaluate_panel(checkpoint_path,dataset,directory,*,count=2,seeds=(0,1),device='cpu',temperature=.65,generation_settings=None):
    from .stream_evaluation_settings import validate
    settings=validate(generation_settings or {})
    directory=Path(directory);reports=[];model,payload=load(checkpoint_path,device)
    selected=[];seen=set()
    for i,record in enumerate(dataset.base.songs):
        audio=record[0].audio
        identity=str(getattr(audio,'path',None) or getattr(audio,'source',None) or ('object',id(audio)))
        if identity in seen:continue
        seen.add(identity);selected.append(i)
        if len(selected)>=count:break
    if count<=0:selected=[]
    for i in selected:
        record=dataset.base.songs[i];song=record[0]
        for seed in seeds:
            arguments=['--audio','unused','--checkpoint',str(checkpoint_path),
                '--output',str(directory/f'song_{i}_seed_{seed}'/'maidata.txt'),'--device',str(device),'--seed',str(seed),
                '--temperature',str(temperature)]
            for name,value in settings.items():
                if value is not None:arguments.extend(('--'+name.replace('_','-'),str(value)))
            args=resolve_temperatures(parser().parse_args(arguments))
            condition=record[5];args.level=float(condition.level)
            output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
            condfile=output.parent/'condition.json';condfile.write_text(json.dumps(condition.to_dict()),encoding='utf-8');args.condition_file=str(condfile)
            try:
                report=generate(args,song_override=song,model_override=model,payload_override=payload)
                from .stream_rhythm_metrics import conditioned_rhythm_summary
                from .stream_phrase import phrase_boundaries
                if record[1] is not None:
                    reference_beats=sorted({p.beat for p in record[1] if p.note_text})
                    boundaries=phrase_boundaries(dataset._bank(i),dataset._end_beats[i])
                    labels=np.searchsorted(boundaries,[float(b) for b in reference_beats],side='right')-1
                    report['reference_rhythm_detail']=conditioned_rhythm_summary(reference_beats,labels)
                    report['rhythm_comparison_scope']='same_song_audio_phrases_reference_controls_not_density_quality_score'
                else:report['rhythm_comparison_scope']='reference_points_unavailable'
                output.with_suffix('.composer.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
                reports.append(report)
            except ValueError as exc:
                # An invalid validation artifact is a failed quality check,
                # not a reason to discard the remaining training epochs.
                failure=dict(status='failed',song_index=i,seed=seed,error=str(exc),output=str(output))
                (output.parent/'generation_failure.json').write_text(
                    json.dumps(failure,ensure_ascii=False,indent=2),encoding='utf-8')
                reports.append(failure)
    directory.mkdir(parents=True,exist_ok=True);path=directory/'summary.json'
    failed=sum(run.get('status')=='failed' for run in reports)
    result=dict(status='completed_with_failures' if failed else 'completed',failed_runs=failed,
        report_path=str(path),runs=reports,condition_scope='reference-derived controls',
        temperature=float(temperature),
        pointer_temperature=float(temperature if settings['pointer_temperature'] is None else settings['pointer_temperature']),
        action_temperature=float(temperature if settings['action_temperature'] is None else settings['action_temperature']),
        generation_settings=settings,selected_song_indices=selected,
        selection_scope='first_distinct_audio_sources_with_reference_conditions_no_external_intensity_curve')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

def main(argv=None):
    args=parser().parse_args(argv)
    try:report=generate(args)
    except ValueError as exc:
        diagnostics=getattr(exc,'diagnostics',None)
        if diagnostics is not None:
            path=Path(args.output).with_suffix('.failure.json')
            write_error=None
            try:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(dict(status='failed',error=str(exc),
                    checkpoint=str(args.checkpoint),seed=args.seed,settings=vars(args),
                    diagnostics=diagnostics),ensure_ascii=False,indent=2),encoding='utf-8')
            except OSError as error:write_error=str(error)
            print('composer_generation_failure '+json.dumps(dict(error=str(exc),report_path=str(path),
                report_write_error=write_error,
                beat=diagnostics.get('start_beat'),deadline_exhausted=diagnostics.get('deadline_exhausted'),
                repairs_used=diagnostics.get('repairs_used'),rollbacks_used=diagnostics.get('rollbacks_used')),
                ensure_ascii=False),flush=True)
        raise
    print(json.dumps(report,ensure_ascii=False));return 0

if __name__=='__main__':raise SystemExit(main())
