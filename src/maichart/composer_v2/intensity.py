"""Low-frequency chart workload as learned, optional decoding context.

Rates describe authored event onsets and extra simultaneous note heads. They
are not difficulty labels, hard event budgets or a second timing sampler.
"""
from __future__ import annotations
import json
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

POLICY = 'rate_curve_v1'
SCHEMA = 'composer-v2-intensity-v1'
ENHANCED = 'rate_curve_enhanced_v1'
POLICIES = (POLICY, ENHANCED)
CHOICES = ('auto', 'off', *POLICIES)
LOOKAHEAD_SEC = (0., 2., 4.)
AUX_WEIGHT = .05
BIN_SECONDS = 2.


def edit_strength(value):
    try:
        strength = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('编辑曲线影响强度须在 0 到 2 之间') from error
    if isinstance(value, bool) or not math.isfinite(strength) or not 0 <= strength <= 2:
        raise ValueError('编辑曲线影响强度须在 0 到 2 之间')
    return strength


@lru_cache(maxsize=65536)
def note_heads(text):
    from maichart.notes import parse_timing_point_notes
    from maichart.timing import RawTimingPoint
    from fractions import Fraction
    point=RawTimingPoint(index=0,raw=text,note_text=text,beat=Fraction(0),tick=0,time_sec=0.,division=4,bpm=120.)
    return len(parse_timing_point_notes(point).notes)


def resolve_policy(requested, parent=None, *, resume=False):
    previous=(parent or {}).get('intensity_policy','off')
    policy=requested
    if requested=='auto':
        policy=previous if resume or previous==ENHANCED else POLICY
    if requested=='auto' and parent and parent.get('sequence_policy','window_v1')!='continuous_events_v1':policy='off'
    if policy not in ('off',*POLICIES):raise ValueError('Unknown intensity curve policy')
    if resume and policy!=previous:raise ValueError('Changing intensity policy requires finetune in a new directory')
    return policy, parent is not None and policy!=previous


def curve_grid(song, policy=POLICY):
    cached=song.descriptor_cache.get(policy+'_grid')
    if cached is not None:return cached
    duration=float(song.audio.duration_sec)
    # Long mixes must still round-trip through the curve editor's 2048 points.
    step=max(1,math.ceil(duration/2048)) if policy==ENHANCED else BIN_SECONDS
    edges=np.r_[np.arange(0,duration,step),duration]
    times=(edges[:-1]+edges[1:])/2
    source=np.asarray(song.summary['times_sec'],dtype=np.float64)
    right=np.clip(np.searchsorted(source,times,side='right'),0,len(source)-1)
    left=np.maximum(0,right-1)
    mix=np.clip((times-source[left])/np.maximum(source[right]-source[left],1e-8),0,1).astype(np.float32)
    result=dict(edges=edges,times=times,widths=np.diff(edges).astype(np.float32),
                curve_memory_left=torch.as_tensor(left),curve_memory_right=torch.as_tensor(right),
                curve_memory_mix=torch.as_tensor(mix))
    song.descriptor_cache[policy+'_grid']=result
    return result


def authored_targets(song, policy=POLICY):
    """Fixed-duration coverage, including silent and deliberately empty bins."""
    cached=song.descriptor_cache.get(policy)
    if cached is not None:return cached
    grid=curve_grid(song,policy);edges=grid['edges'];duration=float(song.audio.duration_sec)
    seconds=song.clock.at_floats(np.asarray([float(p.beat) for p in song.points]))
    # Zero-length simultaneous representations are grouped into one event.
    events={}
    for point,second in zip(song.points,seconds):
        if 0<=second<=duration:
            events[float(second)]=events.get(float(second),0)+note_heads(point.note_text)
    stamps=np.asarray(list(events),dtype=np.float64)
    count=np.histogram(stamps,bins=edges)[0]
    extra=np.histogram(stamps,bins=edges,weights=np.asarray([max(0,n-1) for n in events.values()]))[0]
    counts=np.stack((count,extra),-1).astype(np.float32)
    result=dict(counts=counts,widths=grid['widths'],times=grid['times'])
    song.descriptor_cache[policy]=result
    return result


def query_indices(song, clocks, policy=POLICY):
    edit = getattr(song, 'curve_edit', None)
    times = edit.times if edit is not None else curve_grid(song,policy)['times']
    seconds=song.clock.at_floats(np.asarray(clocks,dtype=np.float64))
    queries=seconds[:,None]+np.asarray(LOOKAHEAD_SEC)
    right=np.clip(np.searchsorted(times,queries,side='right'),0,len(times)-1)
    left=np.maximum(0,right-1)
    weight=np.clip((queries-times[left])/np.maximum(times[right]-times[left],1e-8),0.,1.)
    result=dict(curve_left=torch.as_tensor(left),curve_right=torch.as_tensor(right),
                curve_mix=torch.as_tensor(weight,dtype=torch.float32))
    edited=getattr(song,'intensity_input_profile',None)
    if edit is not None and edit.direct > 0:
        result['curve_override_queries'] = torch.from_numpy(edit.requested_at(queries).astype(np.float32))
    elif edited is not None:
        points=edited['points'];stamps=[p['time_sec'] for p in points]
        event=np.interp(queries,stamps,[p['event_rate'] for p in points])
        extra=np.interp(queries,stamps,[p['object_rate']-p['event_rate'] for p in points])
        result['curve_override_queries']=torch.as_tensor(np.stack((event,extra),-1),dtype=torch.float32)
    return result


def validate_profile(profile):
    if not isinstance(profile,dict) or profile.get('schema')!=SCHEMA:
        raise ValueError('请选择 Composer v2 新版强度曲线')
    duration=profile.get('duration_sec')
    if isinstance(duration,bool) or not isinstance(duration,(float,int)) or not math.isfinite(duration) or duration<=0:
        raise ValueError('曲线时长必须是正的有限数值')
    points=profile.get('points')
    if not isinstance(points,list) or not 1<=len(points)<=2048:raise ValueError('曲线需包含1–2048个控制点')
    previous=-1.
    for point in points:
        if not isinstance(point,dict):raise ValueError('曲线控制点格式无效')
        for key in ('time_sec','event_rate','object_rate'):
            value=point.get(key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError('曲线时间和物量须为非负有限数值')
            if key!='time_sec' and value>1e6:raise ValueError('曲线物量数值超出可表示范围')
        if not previous<point['time_sec']<=duration:raise ValueError('曲线控制点时间必须递增且位于歌曲内')
        if point['object_rate']<point['event_rate']:raise ValueError('每秒物量不能少于每秒出音次数')
        if point['event_rate']==0 and point['object_rate']>0:raise ValueError('出音频率为0时物量也必须为0')
        previous=point['time_sec']
    return profile


def check_profile_for_song(profile, song):
    validate_profile(profile)
    identity=getattr(song.audio,'identity',{})
    if profile.get('audio_sha256')!=identity.get('audio_sha256'):
        raise ValueError('强度曲线对应的音频已变化，请重新预测或导入匹配曲线')
    if abs(profile['duration_sec']-song.audio.duration_sec)>.05:raise ValueError('强度曲线与音频时长不符')


def profile_rates(profile,song,policy=POLICY):
    check_profile_for_song(profile, song)
    points=profile['points'];times=[p['time_sec'] for p in points]
    events=np.interp(curve_grid(song,policy)['times'],times,[p['event_rate'] for p in points])
    extra=np.interp(curve_grid(song,policy)['times'],times,[p['object_rate']-p['event_rate'] for p in points])
    return torch.as_tensor(np.stack((events,extra),-1),dtype=torch.float32)


class CurveEdit:
    """Resolve an edit once against this recording's prediction, before planning and decoding."""

    def __init__(self, profile, song, policy, strength, digest):
        check_profile_for_song(profile, song)
        self.strength = edit_strength(strength)
        self.direct = max(0., self.strength - 1.)
        self.key = (digest, self.strength)
        self.policy = policy
        self.audio_sha256 = song.audio.identity['audio_sha256']
        self.duration = float(song.audio.duration_sec)
        self.native_times = curve_grid(song, policy)['times']
        points = profile['points']
        self.requested_times = np.array([p['time_sec'] for p in points])
        self.requested = np.array([(p['event_rate'], p['object_rate'] - p['event_rate']) for p in points], dtype=np.float64)
        self.times = np.union1d(self.native_times, self.requested_times)
        self.context = None
        self.section_events = None
        self.profile = None

    @staticmethod
    def _interpolate(query, times, values):
        return np.stack([np.interp(query, times, channel) for channel in values.T], axis=-1)

    def requested_at(self, query):
        return self._interpolate(query, self.requested_times, self.requested)

    def resolve(self, rates, context):
        if self.context is not None:
            return self.context
        predicted = rates[0].detach().float().cpu().numpy()
        native = predicted.astype(np.float64)
        base = self._interpolate(self.times, self.native_times, np.log1p(native))
        # The editor stores total heads as a float32 sum. Compare its extra
        # heads to the same published representation so an export/import round
        # trip has exactly zero residual, including on an untouched channel.
        displayed_extra = predicted.sum(axis=1).astype(np.float64) - native[:, 0]
        displayed = base.copy()
        displayed[:, 1] = np.interp(self.times, self.native_times, np.log1p(displayed_extra))
        target = self._interpolate(self.times, self.requested_times, np.log1p(self.requested))
        # In the decoder's log(1 + rate) units, small edits have unit slope.
        # At standard strength an extreme edit can change 1 + rate by up to
        # a factor of two in either direction. The prediction itself is intact.
        span = math.log(2.)
        delta = min(self.strength, 1.) * span * np.tanh((target - displayed) / span)
        if np.array_equal(self.times, self.native_times):
            base_context = context
        else:
            native_context = context[0].detach().float().cpu().numpy()
            expanded = self._interpolate(self.times, self.native_times, native_context)
            base_context = torch.from_numpy(expanded).to(context).unsqueeze(0)
        resolved = base_context + torch.from_numpy(delta).to(context).unsqueeze(0)
        effective = np.expm1(base + delta).clip(0.)
        if self.direct > 0:
            effective = effective * (1. - self.direct) + self.requested_at(self.times) * self.direct
        native_rows = np.searchsorted(self.times, self.native_times)
        self.section_events = torch.from_numpy(effective[native_rows, 0]).to(rates).unsqueeze(0)
        self.profile = dict(schema=SCHEMA, policy=self.policy, duration_sec=self.duration,
                            audio_sha256=self.audio_sha256, units='onsets_and_note_heads_per_second',
                            points=[dict(time_sec=float(t), event_rate=float(e), object_rate=float(e + x))
                                    for t, (e, x) in zip(self.times, effective)])
        self.context = resolved
        return resolved


def add_item(item,song,clocks,*,training,policy=POLICY):
    item.update(query_indices(song,clocks,policy))
    grid=curve_grid(song,policy)
    item.update({k:grid[k] for k in ('curve_memory_left','curve_memory_right','curve_memory_mix')})
    if policy==ENHANCED:
        item['curve_widths']=torch.as_tensor(grid['widths'])
        if getattr(song,'intensity_input_profile',None) is not None:
            edited=song.descriptor_cache.get('edited_section_rates')
            item['curve_section_override']=edited if edited is not None else profile_rates(song.intensity_input_profile,song,policy)
    if training:
        targets=authored_targets(song,policy)
        item['curve_counts']=torch.as_tensor(targets['counts'])
        item['curve_widths']=torch.as_tensor(targets['widths'])
        # Never turn an untrusted chart span into an observed zero-count rest.
        # A boundary bin is masked conservatively rather than estimating its
        # partial event count; genuine unannotated rests remain supervised.
        from maichart.training.quality_annotations import region_component_weights, zero_unmarked_region_weights
        unmarked=float((song.quality or {}).get('unmarked_weight',1.))
        weight_fn = (
            zero_unmarked_region_weights
            if unmarked == 0 and not getattr(song, '_legacy_zero_unmarked_resume', False)
            else region_component_weights
        )
        exposure = np.full((len(grid['times']), 2), unmarked, dtype=np.float32)
        for region in (song.quality or {}).get('regions', []):
            overlap = (grid['edges'][:-1] < float(region['end_sec'])) & (grid['edges'][1:] > float(region['start_sec']))
            timing, components = weight_fn(region)
            if unmarked == 0:
                # Full counts are known only for bins contained in the approval.
                inside=(grid['edges'][:-1] >= float(region['start_sec'])) & (grid['edges'][1:] <= float(region['end_sec']))
                exposure[inside, 0] = timing
                exposure[inside, 1] = min(timing, components)
            else:
                exposure[overlap, 0] *= timing
                exposure[overlap, 1] *= min(timing, components)
        item['curve_quality_weights'] = torch.as_tensor(exposure)
    override=getattr(song,'intensity_override',None)
    if override is not None:item['curve_override']=override


def collate(items,out):
    for key in ('curve_left','curve_right','curve_mix','curve_counts','curve_widths','curve_override',
                'curve_memory_left','curve_memory_right','curve_memory_mix','curve_override_queries','curve_quality_weights','curve_section_override'):
        if key in items[0]:
            out[key]=nn.utils.rnn.pad_sequence([item[key] for item in items],batch_first=True)


class IntensityContext(nn.Module):
    def __init__(self,width,policy=POLICY):
        super().__init__()
        self.enhanced = policy == ENHANCED
        self.predictor=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,max(16,width//4)),nn.SiLU(),
                                     nn.Linear(max(16,width//4),2))
        self.level=nn.Linear(1,width,bias=False)
        self.projection=nn.Linear(2*len(LOOKAHEAD_SEC),width,bias=False)
        nn.init.zeros_(self.projection.weight)

    def plan(self,memory,batch,*,training):
        left=torch.gather(memory,1,batch['curve_memory_left'][...,None].expand(-1,-1,memory.size(-1)))
        right=torch.gather(memory,1,batch['curve_memory_right'][...,None].expand(-1,-1,memory.size(-1)))
        mix=batch['curve_memory_mix'][...,None]
        memory=left*(1-mix)+right*mix
        # Do not teach the automatic predictor to copy chart-derived Radar or
        # Style statistics that are unknown for a new song.
        condition=self.level(batch['condition'][:,:1].float())
        rates=F.softplus(self.predictor(memory+condition[:,None]).float())+1e-6
        context=rates.detach()
        if training and 'curve_counts' in batch:
            # Coarse, slightly noisy hints are present for half the examples.
            # No exact beat/grid labels or chart-derived hints in validation.
            quality = batch.get('curve_quality_weights', torch.ones_like(batch['curve_counts']))
            widths=batch['curve_widths'].float()[:,None] * quality.transpose(1,2)
            # Pool counts and exposure separately: a 40ms tail with one note
            # must not contribute an equal-weight 25 notes/s spike.
            smooth=(F.avg_pool1d((batch['curve_counts'].float()*quality).transpose(1,2),3,1,1)/
                    F.avg_pool1d(widths,3,1,1).clamp_min(1e-6)).transpose(1,2)
            scale=torch.exp(torch.randn((rates.size(0),1,2),device=rates.device)*.15)
            if self.enhanced:
                # Trust a full second of counts; shrink a partial tail toward its neighbours.
                confidence=batch['curve_widths'].clamp(0,1)[...,None]
                local=batch['curve_counts'].float()/batch['curve_widths'].clamp_min(1e-6)[...,None]
                smooth=torch.lerp(smooth,local,confidence)
                scale=scale.sqrt()
            use=torch.rand((rates.size(0),1,1),device=rates.device)<.5
            teacher_allowed=batch.get('curve_teacher_allowed')
            if teacher_allowed is not None:
                use=use & teacher_allowed.to(device=rates.device,dtype=torch.bool)[:,None,None]
            context=torch.where(use & (quality > 0),smooth*scale,context)
        elif 'curve_override' in batch:
            strength=float(batch.get('intensity_strength',1.))
            context=context*(1-strength)+batch['curve_override']*strength
        return rates,torch.log1p(context)

    def forward(self,context,batch,*,start):
        offset=int(batch.get('curve_query_start',0))
        values=[]
        for name in ('curve_left','curve_right'):
            indices=batch[name][:,start-offset:]
            values.append(torch.gather(context,1,indices.flatten(1)[...,None].expand(-1,-1,2))
                          .reshape(*indices.shape,2))
        mix=batch['curve_mix'][:,start-offset:, :,None]
        sampled=values[0]*(1-mix)+values[1]*mix
        strength=float(batch.get('intensity_strength',1.))
        if 'curve_override_queries' in batch and strength>0:
            edited=batch['curve_override_queries'][:,start-offset:]
            sampled=torch.log1p(sampled.expm1()*(1-strength)+edited*strength)
        return self.projection(sampled.flatten(-2))


def blend_profile(automatic,edited,strength):
    """Record the same rate-space blend used at actual decoding query times."""
    if not edited or strength==0:return automatic
    auto=automatic['points'];manual=edited['points']
    times=sorted({p['time_sec'] for p in auto+manual})
    def values(points,key,*,log=False):
        raw=np.asarray([p[key] if key=='event_rate' else p['object_rate']-p['event_rate'] for p in points])
        value=np.interp(times,[p['time_sec'] for p in points],np.log1p(raw) if log else raw)
        return np.expm1(value) if log else value
    event=values(auto,'event_rate',log=True)*(1-strength)+values(manual,'event_rate')*strength
    extra=values(auto,'extra',log=True)*(1-strength)+values(manual,'extra')*strength
    return {**automatic,'points':[dict(time_sec=t,event_rate=float(e),object_rate=float(e+x)) for t,e,x in zip(times,event,extra)]}


def curve_loss(rates,batch,*,enhanced=False):
    """Poisson deviance per second; zero-count intervals supply actual supervision."""
    if 'curve_counts' not in batch:return rates.sum()*0
    widths=batch['curve_widths'].float()
    target=batch['curve_counts'].float()
    expected=rates*widths[...,None]
    dev=expected-target+target*(torch.log(target.clamp_min(1e-8))-torch.log(expected.clamp_min(1e-8)))
    valid=widths>0
    region_quality=batch.get('curve_quality_weights',torch.ones_like(target))
    exposure=widths[...,None]*region_quality*valid[...,None]
    per_sample=(dev*region_quality*valid[...,None]).sum((1,2))/exposure.sum((1,2)).clamp_min(1e-6)*2
    if enhanced:
        # Keep absolute units. Extra penalties vanish at the actual target, even for a flat song.
        actual=target/widths.clamp_min(1e-6)[...,None]
        reliable=exposure*widths.clamp(0,1)[...,None]
        amplitude=F.smooth_l1_loss(rates.float(),actual,reduction='none')
        per_sample=per_sample+(amplitude*reliable).sum((1,2))/reliable.sum((1,2)).clamp_min(1)
        # A brief burst otherwise contributes fewer training seconds than a
        # long ordinary passage. Balance its shortfall within each recording.
        mean=(actual*reliable).sum(1,keepdim=True)/reliable.sum(1,keepdim=True).clamp_min(1e-6)
        peak_weight=reliable*((actual-mean)/(1.+mean)).clamp(0,2)
        quiet_weight=reliable*((mean-actual)/(1.+mean)).clamp(0,1)
        shortfall=amplitude*(rates<actual)
        excess=amplitude*(rates>actual)
        per_sample=per_sample+.7*(shortfall*peak_weight).sum((1,2))/peak_weight.sum((1,2)).clamp_min(1)
        per_sample=per_sample+.5*(excess*quiet_weight).sum((1,2))/quiet_weight.sum((1,2)).clamp_min(1)
        paired=torch.minimum(reliable[:,1:],reliable[:,:-1])
        change=F.smooth_l1_loss(rates.float().diff(dim=1),actual.diff(dim=1),reduction='none')
        per_sample=per_sample+.5*(change*paired).sum((1,2))/paired.sum((1,2)).clamp_min(1)
    observed=exposure.sum((1,2))>0
    quality=batch.get('sample_weight',torch.ones_like(per_sample))
    quality=quality*observed
    if 'curve_loss_scale' in batch:
        active=batch['labels'].ne(-100)
        token_weights=batch.get('token_weights',active.float())*active
        token_weights=token_weights*batch.get('sample_weight',torch.ones_like(per_sample))[:,None]
        return (per_sample*quality*batch['curve_loss_scale']).sum()/token_weights.sum().clamp_min(1)
    return (per_sample*quality).sum()/quality.sum().clamp_min(1e-6)


def serialize(rates,song,policy=POLICY,**metadata):
    values=rates.detach().float().cpu().numpy()
    return dict(schema=SCHEMA,policy=policy,duration_sec=float(song.audio.duration_sec),
        audio_sha256=song.audio.identity.get('audio_sha256'),units='onsets_and_note_heads_per_second',
        points=[dict(time_sec=float(t),event_rate=float(v[0]),object_rate=float(v.sum()))
                for t,v in zip(curve_grid(song,policy)['times'],values)],**metadata)


@torch.inference_mode()
def predict(args):
    from .checkpoint import inspect_payload, read
    from .codec import ComponentCodec
    from .model import ComposerV2Config, build_model
    from .generate import prepare_inputs
    from .data import ComposerV2Song,_beats_at_seconds
    from .conditions import resolve_generation_condition
    from .stream_data import collate_stream
    from maichart.levare.family import dataset_type
    from maichart.tempo_clock import TempoClock
    from fractions import Fraction
    if args.device not in ('auto','cuda','cpu'):raise ValueError('Invalid curve prediction device')
    payload = read(args.checkpoint)
    inspection = inspect_payload(payload)
    if not inspection['can_generate']:
        raise ValueError(inspection['error'])
    family = inspection['family']
    if getattr(args, 'family', None) not in (None, family):
        raise ValueError('预测强度曲线时选择的模型族与检查点不同')
    config = ComposerV2Config.from_dict(inspection['model_config'])
    if config.intensity_policy not in POLICIES:raise ValueError('此检查点尚未训练强度曲线，请新建训练或在新目录微调')
    device=args.device if args.device!='auto' else 'cuda' if torch.cuda.is_available() else 'cpu'
    from .inference_runtime import configure_threads
    cpu_runtime=configure_threads(args.cpu_threads,device)
    model = build_model(config, ComponentCodec.from_dict(payload['codec']))
    model.load_state_dict(payload['model_state_dict'], strict=True)
    model=model.to(device).eval()
    tempo,first,timing,audio=prepare_inputs(args,config,device)
    clock=TempoClock(tempo,first)
    condition,known,report=resolve_generation_condition(args.level,args.condition,config.condition_policy)
    song=ComposerV2Song('curve',Path(args.audio),Path(args.audio),5,args.level,[],clock,
        Fraction(str(float(_beats_at_seconds(clock,[audio.duration_sec])[0]))),condition,audio=audio,condition_known=known)
    song.summary=dict(audio.summary(160));song.summary['beats']=_beats_at_seconds(clock,song.summary['times_sec'])
    # Reuse precisely the normal generator's audio encoding and condition path.
    dataset = dataset_type(family)
    data = dataset.__new__(dataset)
    data.cache_dir=args.cache_dir
    data.future_configuration_policy=getattr(model.config,'future_configuration_policy','off')
    data.codec=model.codec;data.max_tokens=config.max_tokens;data.history_beats=config.history_beats
    data.window_beats=config.window_beats;data.future_beats=config.future_beats;data.intensity_policy=config.intensity_policy
    data.local_audio_block_beats=config.local_audio_block_beats
    data.onset_readout_policy='off';data.structure_policy=config.structure_policy
    data.reference_augmentation=False;data.refresh_events=config.refresh_events
    data.music_context_policy=config.music_context_policy
    item=data.build_stream(song,[],Fraction(0))
    batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in collate_stream([item]).items()}
    # Curve prediction itself does not need the phase-readout branch.
    batch['onset_strength']=0.
    rates=model.encode_audio(batch)['curve_rates'][0]
    profile=serialize(rates,song,config.intensity_policy,checkpoint=str(args.checkpoint),model_family=family,condition=report,timing=timing,cpu_runtime=cpu_runtime,
                      checkpoint_epoch=(payload.get('training_state') or {}).get('epoch'))
    validate_profile(profile)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf-8')
    print('composer_v2_curve '+json.dumps(dict(output=str(output)),ensure_ascii=False),flush=True)
    return profile


def main(argv=None):
    from .generate import parser
    return predict(parser().parse_args(argv))


if __name__=='__main__':main()
