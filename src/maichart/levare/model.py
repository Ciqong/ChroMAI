"""Music, prospective movement and retrospective editing in one composer."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from maichart.composer_v2.hand_timeline import HOLD_PAD, N_HOLD, WAIT, TRACE
from maichart.composer_v2.model import ComposerV2, positions
from .data import ACTION_ROLES, LIFT, MUSIC_DIM, RELATION_DIM, MAX_CHANGES, audio_evidence
from .training_gru import TrainingGRU
from .selection import ActionSelector, choose_actions
from .sections import anchor_profile, edited_section_density, section_event_density
from .family import PHRASE_SELECTOR, PHRASE_WRITER
from .phrase_codes import CODE_COUNT, PhraseCodes, nucleus


def _gather(values, indices):
    rows = torch.arange(len(values), device=values.device)
    return values[rows[:, None], indices]


def _nearest(beats, mask, query):
    grid = beats.masked_fill(~mask, float('inf')).contiguous()
    right = torch.searchsorted(grid, query.contiguous()).minimum(mask.sum(1, keepdim=True) - 1)
    left = (right - 1).clamp_min(0)
    return torch.where((query - grid.gather(1, left)).abs() <=
                       (query - grid.gather(1, right)).abs(), left, right)


class Levare(ComposerV2):
    def __init__(self, config, codec):
        super().__init__(config, codec)
        for layer in self.decoder:
            layer.local_attention.efficient_fp32_bias = True
            if layer.song_attention is not None:
                layer.song_attention.efficient_fp32_bias = True
        width = config.d_model
        self.levare_evidence = nn.Linear(MUSIC_DIM - 98, width)
        self.levare_repeat = nn.Linear(width, width, bias=False)
        self.levare_summary = nn.Parameter(torch.randn(4, width) / math.sqrt(width))
        self.levare_input = nn.Linear(width, 32)
        if config.levare_action_grounding:
            self.levare_local_action = nn.Linear(width, 32, bias=False)
            nn.init.zeros_(self.levare_local_action.weight)
            self.register_buffer('levare_action_roles', torch.tensor(ACTION_ROLES), persistent=False)
        if config.levare_action_selection:
            self.levare_selector = ActionSelector()
        self.levare_planner = nn.GRU(32, 32, batch_first=True)
        self._training_gru = TrainingGRU()
        self.levare_code_scores = nn.Linear(32, 64)
        self.levare_codes = nn.Embedding(64, 32, padding_idx=0)
        self.levare_object = nn.Embedding(4, 32)
        self.levare_operation = nn.Embedding(3, 32)
        self.levare_operations = nn.Linear(32, 4 * 4)  # continue, establish, change, release per object
        self.levare_relation = nn.Linear(32, RELATION_DIM)
        self.levare_sound_readout = nn.Linear(width, 9)
        self.levare_query = nn.Linear(width, 32)
        self.levare_fact_query = nn.Linear(4, 32, bias=False)
        self.levare_feedback = nn.Linear(32 + 4, 32)
        self.levare_write = nn.Linear(32, width, bias=False)
        self.levare_global = nn.Linear(width, width, bias=False)
        self.levare_review_score = nn.Linear(width, 1)
        self.levare_preference_score = nn.Linear(width, 1)
        self.register_buffer('levare_human_evidence', torch.zeros((), dtype=torch.bool))
        self.levare_edit_read = nn.Linear(width, width, bias=False)
        self.levare_edit_query = nn.Linear(width, width)
        self.levare_mask_note = nn.Parameter(torch.zeros(width))
        if config.levare_phrase_codes:
            self.levare_phrase = PhraseCodes(width)
            self.register_buffer('levare_phrase_components', torch.tensor([
                i for i, value in enumerate(codec.tokens)
                if value.startswith(('N:', 'S:')) or i == codec.event_end_id], dtype=torch.long), persistent=False)
            self.register_buffer('levare_phrase_choices', torch.tensor([
                1. if value.startswith(('N:', 'S:')) else .55 if value.startswith('P:')
                else .35 if i == codec.event_end_id else 0. for i, value in enumerate(codec.tokens)]), persistent=False)
        self.levare_phrase_scope = None
        self._levare_cache = {}

    def _clear_inference_caches(self):
        super()._clear_inference_caches()
        if hasattr(self, '_levare_cache'):
            self._levare_cache.clear()

    def _apply(self, fn, recurse=True):
        self._training_gru = TrainingGRU()
        return super()._apply(fn, recurse)

    def _think(self, summary, valid):
        # The writing stack's actual weights read an entire permitted scene.
        # Four song queries or one summary per draft block make this affordable.
        # This mode has no access to a token-generation KV cache.
        for layer in self.decoder:
            value = layer.norms[0](summary)
            # Save the normal attention intermediates for tiny summaries.
            # Longer scenes keep the bounded-memory backward used by the writer.
            if self.training and summary.size(1) == 1:
                # One summary has exactly one possible attention destination.
                # The final validity mask discards empty draft rows.
                attention = layer.self_attention
                read = attention.out(attention.v(value))
            else:
                read = layer.self_attention(value, value, key_mask=valid,
                                            recompute_normalization=summary.size(1) > 4)
            summary = summary + layer.drop(read)
            summary = summary + layer.drop(layer.ff(layer.norms[3](summary)))
        return summary * valid[..., None]

    def _music(self, batch, *, hide=False):
        mask = batch['levare_music_mask']
        raw = batch['levare_music'].float()
        # Reconstruction reads other positions. Hide both frozen representations and
        # the matched-position features, which otherwise give the held-out answer away.
        hidden = (torch.rand_like(raw[..., 0]) < .1) & mask if hide else torch.zeros_like(mask)
        audible = mask & ~hidden
        vectors = self.mel(raw[..., :98]) + self.levare_evidence(raw[..., 98:])
        semantic = self.semantic(batch['levare_music_semantic'].float())
        vectors = vectors + semantic * batch['levare_music_semantic_mask'][..., None]
        vectors = vectors * audible[..., None]
        repeated = _gather(vectors, batch['levare_music_repeat'])
        similarity = batch['levare_music_repeat_score'] * audible
        vectors = vectors + self.levare_repeat(vectors - repeated) * similarity[..., None]
        vectors = vectors + positions(batch['levare_music_seconds'], self.config.d_model)
        edit_rows = batch.get('levare_edit_example', ())
        heavy = (edit_rows and edit_rows[0]) or batch.get('levare_preferences') or batch.get('levare_preference_writer')
        checkpoint_music = (heavy and self.training and torch.is_grad_enabled()
                            and getattr(self, 'activation_checkpointing', False)
                            and getattr(self, 'activation_checkpointing_scope', 'all') == 'decoder')
        for layer in self.song_blocks:
            if checkpoint_music:
                from torch.utils.checkpoint import checkpoint
                vectors = checkpoint(layer, vectors, mask, use_reentrant=False, preserve_rng_state=True)
            else:
                vectors = self._training_block(layer, vectors, mask)
        scores = self.levare_summary @ vectors.transpose(1, 2) / math.sqrt(self.config.d_model)
        global_music = scores.masked_fill(~mask[:, None], -1.e4).softmax(-1) @ vectors
        return vectors, global_music, hidden

    def _plan(self, batch, vectors, global_music, seed):
        # A recurrent proposal depends on the preceding ideas and also hears the
        # rest of the song through bidirectional acoustic memory from the outset.
        condition = self.condition_context(batch)[:, None]
        global_music = self._think(global_music + condition,
            torch.ones(global_music.shape[:2], device=global_music.device, dtype=torch.bool))
        inputs = vectors + global_music.mean(1, keepdim=True) + condition
        recurrent_input = torch.tanh(self.levare_input(inputs))
        if batch.get('levare_preferences') or batch.get('levare_preference_writer'):
            # Several encodings can share the same AMP parameter casts in one
            # preference loss. Preserve their joint bias-gradient accumulation.
            states = self.levare_planner(recurrent_input)[0]
        else:
            states = self._training_gru(self.levare_planner, recurrent_input)
        mask = batch['levare_music_mask']
        if self.config.levare_action_grounding:
            # Local acoustic contrast survives even when the old recurrent
            # state has learnt a near-constant song-wide prior.
            mean = (vectors * mask[..., None]).sum(1, keepdim=True) / mask.sum(1)[:, None, None].clamp_min(1)
            states = states + self.levare_local_action(F.layer_norm(vectors - mean, (vectors.size(-1),)))
        ops = self.levare_operations(states).reshape(*states.shape[:2], 4, 4)
        scores = self.levare_code_scores(states).float()
        clean_scores = scores
        temperature = batch.get('intent_temperature')
        top_p = batch.get('intent_top_p')
        if seed is not None and temperature != 0.:
            generator = torch.Generator(device=scores.device).manual_seed(seed)
            uniform = torch.rand(scores.shape, device=scores.device, generator=generator)
            scale = .4 if temperature is None else .4 * temperature
            scores = scores - scale * (-uniform.clamp_min(1.e-6).log()).clamp_min(1.e-6).log()
        row = torch.arange(len(mask), device=mask.device)[:, None]
        evidence = None
        if self.config.levare_action_selection:
            lift, occurrence, profile, durations = self.levare_selector(states, batch)
            # Compare square-root occurrence rates here and at an arbitrary
            # point of this song. This gives rare actions room while requiring
            # absolute evidence, even for a highly distinctive sound.
            evidence = occurrence.sigmoid().sqrt() * (-torch.expm1(-.5 * lift.clamp(-15., 15.)))
            # A seeded run can choose another supported idea before roles
            # and the song-wide budget are decided. Share that preference
            # throughout one musical passage. A draw never creates support.
            preferences = None
            if seed is not None:
                preferences = (scores - clean_scores)[..., 1:1+len(ACTION_ROLES)]
            elif self.training:
                draw = torch.rand_like(evidence).clamp(1e-6, 1.-1e-6)
                preferences = -.4 * (-draw.log()).log()
            proposed = evidence
            if top_p is not None and top_p < 1.:
                # Unrelated roles can still propose independent actions on the
                # same beat. Preserve the release evidence for duration prediction.
                logits = evidence.clamp_min(1.e-8).log() / max(temperature or 1., 1.e-6)
                for subject_id in range(4):
                    options = (self.levare_action_roles[:, 0] == subject_id) & (self.levare_action_roles[:, 1] != 2)
                    keep = nucleus(logits, (evidence > 0) & options, top_p)
                    proposed = proposed.masked_fill(options & ~keep, 0.)
            if preferences is not None:
                style = _gather(preferences, batch['levare_music_section']).clamp(-2., 2.)
                proposed = torch.where(proposed > 0., proposed * style.exp(), proposed)
            importance, index, subject, operation, slot_scores = choose_actions(
                proposed, clean_scores, ops, mask, self.levare_action_roles)
            role_context = self.levare_object(subject) + self.levare_operation(operation)
        else:
            change = 1. - ops.float().softmax(-1)[..., 0]
            all_changes = change.masked_fill(~mask[..., None], -1.).flatten(1)
            importance, address = all_changes.topk(min(MAX_CHANGES, all_changes.shape[1]))
            index, subject = address // 4, address % 4
            selected_ops = ops[row, index, subject, 1:].softmax(-1)
            operation = selected_ops.argmax(-1)
            role_context = self.levare_object(subject) + selected_ops @ self.levare_operation.weight
            slot_scores = _gather(scores, index)
        if self.config.levare_action_grounding and evidence is None:
            # Only the eight grounded codes have declared roles. Leave all
            # other codes (including free) open to the writer.
            applicable = ((subject[..., None] == self.levare_action_roles[:, 0]) &
                          (operation[..., None] == self.levare_action_roles[:, 1]))
            forbidden = F.pad(~applicable, (1, slot_scores.size(-1) - 1 - len(ACTION_ROLES)))
            slot_scores = slot_scores.masked_fill(forbidden, -1.e4)
        if evidence is None and top_p is not None and top_p < 1.:
            logits = _gather(clean_scores, index) / max(temperature or 1., 1.e-6)
            slot_scores = slot_scores.masked_fill(~nucleus(logits, slot_scores > -1.e3, top_p), -1.e4)
        slot_codes = slot_scores.argmax(-1)
        choice = self.levare_codes(slot_codes)
        soft = slot_scores.softmax(-1).to(choice.dtype) @ self.levare_codes.weight
        choice = choice + (soft - soft.detach())
        idea = choice + role_context
        # A second interpretation can take over when the notes actually
        # written leave a different hand occupied at this point.
        runner_up = slot_scores.topk(2, dim=-1).indices[..., 1]
        if self.config.levare_action_selection:
            runner_up = torch.where(slot_scores.gather(-1, runner_up[..., None]).squeeze(-1) < -1.e3, slot_codes, runner_up)
        alternate = idea - choice + self.levare_codes(runner_up)
        active = importance > .5
        # Demonstrate what an action means to the actual AR writer. Other
        # rows in training and all ordinary evaluation use the predicted plan.
        if self.training and 'levare_plan_actions' in batch:
            known = batch['levare_plan_mask']
            guide = known.any(1, keepdim=True) & (torch.rand((len(mask), 1), device=mask.device) < .5)
            def mix(predicted, field):
                target = F.pad(batch['levare_plan_' + field], (0, predicted.size(1) - known.size(1)))
                return torch.where(guide, target, predicted)
            index = mix(index, 'positions')
            subject = mix(subject, 'objects')
            operation = mix(operation, 'ops')
            slot_codes = mix(slot_codes, 'actions')
            importance = mix(importance, 'weights')
            active = mix(active, 'mask')
            demo_role = self.levare_object(subject) + self.levare_operation(operation)
            # Some demonstrations carry only the code. A second role embedding
            # cannot then stand in for the action when learning to write notes.
            demo_role = demo_role * (torch.rand_like(importance[:, :1]) > .5)[..., None]
            demo = self.levare_codes(slot_codes) + demo_role
            role_context = torch.where(guide[..., None], demo_role, role_context)
            idea = torch.where(guide[..., None], demo, idea)
            alternate = torch.where(guide[..., None], demo, alternate)
        ending = operation == 2
        grounded_lift = ending & (slot_codes == LIFT) & self.config.levare_action_grounding
        free = (ending & ~grounded_lift) | (slot_codes == 0)
        content = idea.masked_fill(free[..., None], 0.)
        alternate = alternate.masked_fill(free[..., None], 0.)
        beats = batch['levare_music_beats'].gather(1, index)
        supersedes = ((subject[:, :, None] == subject[:, None, :]) & active[:, None, :]
                      & (beats[:, None, :] > beats[:, :, None]))
        expires = beats[:, None, :].masked_fill(~supersedes, float('inf')).amin(-1)
        if self.config.levare_action_grounding:
            # Ending an occupation expires its preceding idea, then gives the
            # writer a release cue up to the next audible landmark.
            next_index = (index + 1).minimum(mask.sum(1, keepdim=True) - 1)
            next_beat = batch['levare_music_beats'].gather(1, next_index)
            expires = torch.where(grounded_lift, expires.minimum(next_beat), expires)
        if self.config.levare_action_selection:
            superseded_at = expires
            planned_end = self.levare_selector.release_beats(batch, index, slot_codes, durations, beats, evidence[..., LIFT-1])
            expires = expires.minimum(planned_end)
        plan = dict(idea=content, alternate=alternate, role_context=role_context,
                    subject=subject, operation=operation, code=slot_codes,
                    beats=beats, expires=expires,
                    seconds=batch['levare_music_seconds'].gather(1, index),
                    strength=importance.clamp_min(0.), active=active,
                    global_music=global_music, vectors=vectors, ops=ops, music_beats=batch['levare_music_beats'], repeat=batch['levare_music_repeat'],
                    code_scores=scores, mask=mask)
        if evidence is not None:
            plan['action_evidence'] = evidence
            plan['action_lift'] = lift
            plan['action_occurrence'] = occurrence
            plan['sustain_logtime'] = durations
            plan['planned_end'] = planned_end
            plan['landmark_index'] = index
            plan['superseded_at'] = superseded_at
            plan['section_profile'] = profile
            plan['section_id'] = batch['levare_music_section']
            plan['music_seconds'] = batch['levare_music_seconds']
            # Supervise the stated musical intention from charts. The
            # execution loss learns how to read it; it cannot quietly change
            # its meaning to make the next-token exercise easier.
            execution = profile.detach()
            if self.training and 'levare_section_target' in batch and 'levare_plan_actions' in batch:
                demonstrated = guide & batch['levare_section_observed']
                execution = torch.where(demonstrated[..., None], batch['levare_section_target'], execution)
                if 'section_density' in batch:
                    execution = anchor_profile(execution, batch['section_density'])
            typical = (execution * mask[..., None]).sum(1, keepdim=True) / mask.sum(1)[:, None, None].clamp_min(1)
            plan['section_instruction'] = self.levare_selector.write_section(execution - typical)
        if not self.training:
            # Keep the full-landmark diagnostic available to previous probes.
            leading = self.levare_codes(scores.argmax(-1))
            plan['relation'] = self.levare_relation(leading if self.config.levare_action_grounding else leading + states)
        if self.config.levare_phrase_codes:
            if self.levare_phrase_scope == PHRASE_SELECTOR:
                plan['phrase_acoustics'] = states
            if batch.get('intent_mode') == 'learned' and batch.get('intent_strength', 1.) > 0.:
                scores = self.levare_phrase.audio_scores(states, vectors, mask)
                proposals = self.levare_phrase.proposals(scores, batch, seed, temperature, top_p)
                self._merge_free_phrases(plan, proposals)
        return plan

    def _merge_free_phrases(self, plan, proposals):
        if not bool(proposals['active'].any()):
            return
        named = plan['strength'].masked_fill(~plan['active'], -1.)
        free = proposals['strength'].masked_fill(~proposals['active'], -1.)
        strength = torch.cat((named, free), dim=1)
        retained = strength.topk(min(MAX_CHANGES, strength.size(1)), dim=1).indices
        keep = torch.zeros_like(strength, dtype=torch.bool).scatter_(1, retained, True)
        plan['active'] = plan['active'] & keep[:, :named.size(1)]
        proposals['active'] = proposals['active'] & keep[:, named.size(1):]
        ranks = free.masked_fill(~proposals['active'], -1.)
        n = min(MAX_CHANGES, ranks.size(1))
        positions = ranks.topk(n, dim=1).indices
        plan['free_phrases'] = self.prepare_free_phrases({
            key: value.gather(1, positions) for key, value in proposals.items()})

    def prepare_free_phrases(self, proposals):
        components = self.embedding.weight.index_select(0, self.levare_phrase_components)
        return self.levare_phrase.prepare_read(proposals, F.normalize(components.float(), dim=-1))

    def free_phrase_component_bias(self, beats, batch, cache):
        free = cache['levare_plan'].get('free_phrases')
        strength = float(batch.get('intent_strength', 1.))
        if free is None or strength <= 0 or batch.get('intent_mode') == 'off':
            return None
        return .75 * strength * self.levare_phrase.read(beats, free, 'components')

    def encode_audio(self, batch):
        cache = super().encode_audio(batch)
        keys = batch.get('song_cache_key', ())
        seed = batch.get('intent_seed')
        reusable = (not self.training and not torch.is_grad_enabled() and len(keys)==1 and seed is not None
                    and not batch.get('levare_preferences'))
        if 'curve_section_override' in batch and batch.get('curve_edit_key') is None:
            reusable = False
        key = None if not reusable else (keys[0], seed, tuple(batch['condition'][0].tolist()),
               tuple(batch['condition_known'][0].tolist()) if 'condition_known' in batch else (),
               batch.get('intent_mode'), batch.get('intent_temperature'), batch.get('intent_top_p'),
               batch.get('intent_strength', 1.) > 0.)
        if reusable and 'curve_section_override' in batch:
            key += (batch['curve_edit_key'], batch.get('intensity_strength', 1.))
        if reusable and 'curve_edit' in batch:
            key += (batch['curve_edit'].key,)
        if reusable and key in self._levare_cache:
            plan, hidden = self._levare_cache[key]
        else:
            music, summary, hidden = self._music(batch, hide=self.training)
            if batch.get('levare_preferences'):
                cache['preference_music_summary']=summary
            plan = self._plan_recording(batch, music, summary, seed, cache)
            if reusable:
                if len(self._levare_cache) >= 4:
                    self._levare_cache.clear()
                self._levare_cache[key] = plan, hidden
        cache.update(levare_plan=plan, levare_hidden=hidden)
        return cache

    def _plan_recording(self,batch,music,summary,seed,cache):
        if self.config.levare_action_selection and getattr(getattr(self,'intensity',None),'enhanced',False):
            rates=cache['curve_rates'][...,0].detach()
            if 'curve_edit' in batch:
                edit = batch['curve_edit']
                density = edited_section_density(rates, edit.section_events, batch['curve_widths'], batch, edit.direct)
            else:
                if 'curve_section_override' in batch:
                    rates=rates.lerp(batch['curve_section_override'][...,0],batch.get('intensity_strength',1.))
                density = section_event_density(rates, batch['curve_widths'], batch)
            batch=dict(batch,section_density=density)
        return self._plan(batch,music,summary,seed)

    def _read_edit(self, x, beats, context):
        # Use both neighboring retained events. Each is bidirectionally contextualized.
        mask = context['mask']
        grid = context['beats'].masked_fill(~mask, float('inf')).contiguous()
        right = torch.searchsorted(grid, beats.contiguous()).minimum(mask.sum(1, keepdim=True).clamp_min(1) - 1)
        left = (right - 1).clamp_min(0)
        query = self.levare_edit_query(x)
        a, b = _gather(context['context'], left), _gather(context['context'], right)
        mix = ((a - b) * query).mean(-1, keepdim=True).sigmoid()
        return self.levare_edit_read(a * mix + b * (1. - mix)) * mask.any(1)[:, None, None]

    def replace_idea(self, cache, slot, code):
        """Fork one generation's agenda for matched continuations with the same prefix."""
        if self.training or not 0 <= code < self.levare_codes.num_embeddings:
            raise ValueError('Use an evaluation model and a valid idea code')
        plan = cache['levare_plan']
        if len(plan['code']) != 1 or not 0 <= slot < plan['code'].size(1):
            raise ValueError('Choose a slot from this single-song agenda')
        if not bool(plan['active'][0, slot]) or int(plan['operation'][0, slot]) == 2:
            raise ValueError('Choose an active establish or change operation')
        idea = plan['idea'].clone()
        alternate = plan['alternate'].clone()
        codes = plan['code'].clone()
        if int(codes[0, slot]) != code:
            idea[:, slot] = self.levare_codes.weight[code] + plan['role_context'][:, slot] if code else 0.
            if not code:
                alternate[:, slot] = 0.
        codes[:, slot] = code
        duration_edit = {}
        if self.config.levare_action_selection:
            source = dict(levare_music_seconds=plan['music_seconds'], levare_music_beats=plan['music_beats'],
                          levare_music_mask=plan['mask'])
            tail = self.levare_selector.release_beats(source, plan['landmark_index'], codes, plan['sustain_logtime'],
                                                       plan['beats'], plan['action_evidence'][..., LIFT-1])
            duration_edit = dict(planned_end=tail, expires=tail.minimum(plan['superseded_at']))
        # The original branch and its causal cache remain usable. Re-encode the
        # retained symbolic prefix on this fork before the first divergent draw.
        return {**{key: value for key, value in cache.items() if key != 'decode_state'},
                'levare_plan': {**plan, 'idea': idea, 'alternate': alternate, 'code': codes, **duration_edit}}

    def read_intentions(self, x, beats, batch, cache, start):
        plan = cache['levare_plan']
        summary = plan['global_music']
        read = (x @ summary.transpose(1, 2) / math.sqrt(x.shape[-1])).softmax(-1) @ summary
        x = x + .25 * self.levare_global(read).tanh()
        if batch.get('intent_mode') != 'off' and batch.get('intent_strength', 1.) > 0.:
            facts = x.new_zeros((*beats.shape, 4))
            if batch.get('hand_timeline') is not None:
                begin = start - int(batch.get('hand_timeline_start', 0))
                raw = batch['hand_timeline'][:, begin:begin + beats.shape[1]]
                facts = torch.stack((raw[..., HOLD_PAD] / 41., raw[..., N_HOLD].clamp(0, 2) / 2.,
                                     raw[..., WAIT].gt(0), raw[..., TRACE].gt(0)), dim=-1).to(x.dtype)
            query = self.levare_query(x) + self.levare_fact_query(facts)
            delta = beats[..., None] - plan['beats'][:, None]
            material = plan['idea']
            logits = query @ material.transpose(1, 2) / math.sqrt(32.)
            # Only the latest established operation of each object persists;
            # future positions remain available for preparation and anticipation.
            valid = plan['active'][:, None, :] & (beats[..., None] < plan['expires'][:, None, :])
            logits = logits - torch.log1p(delta.abs()) + plan['strength'][:, None].clamp_min(.001).log()
            logits = logits.masked_fill(~valid, -1.e4)
            if self.config.levare_action_selection:
                free = self.levare_selector.abstain_logit.expand_as(logits[..., :1])
                probabilities = torch.cat((logits, free), -1).softmax(-1)
                weights = probabilities[..., :-1] * valid
            else:
                weights = logits.softmax(-1) * valid
            # Reconcile the initial intentions with the committed state of this
            # branch. Re-reading a prediction cannot itself create a new fact.
            choices = weights @ torch.cat((material, plan['alternate']), -1)
            intention, alternate = choices.chunk(2, dim=-1)
            if self.config.levare_action_selection:
                ordinary = probabilities[..., -1:] * self.levare_selector.uncommitted
                grid = plan['music_beats'].masked_fill(~plan['mask'], float('inf')).contiguous()
                at = (torch.searchsorted(grid, beats.contiguous(), right=True)-1).clamp_min(0)
                direction = _gather(plan['section_instruction'], at)
                intention, alternate = intention + ordinary + direction, alternate + ordinary + direction
            update = self.levare_feedback(torch.cat((intention, facts), -1)).sigmoid()
            revised = intention + facts.amax(-1, keepdim=True) * update * (alternate - intention)
            x = x + .4 * float(batch.get('intent_strength', 1.)) * self.levare_write(revised).tanh()
            if 'free_phrases' in plan:
                delta = self.levare_phrase.read(beats, plan['free_phrases'], 'writing')
                x = x + .35 * float(batch.get('intent_strength', 1.)) * delta
        if batch.get('levare_review') is not None:
            x = x + self._read_edit(x, beats, batch['levare_review'])
        return x

    def _draft_context(self, events, beats, valid, music, grid, music_mask):
        near = _nearest(grid, music_mask, beats)
        events = events + _gather(music, near) + positions(beats, events.shape[-1])
        return self._encode_draft(events, valid)

    def _encode_draft(self, events, valid):
        # Global summaries link distant passages; local bidirectional blocks
        # keep full-draft scoring linear in the number of chart events.
        length = events.shape[1]
        block = min(96, length)
        pad = (-length) % block
        chunks = F.pad(events, (0, 0, 0, pad)).reshape(-1, block, events.shape[-1])
        masks = F.pad(valid, (0, pad)).reshape(-1, block)
        summaries = ((chunks * masks[..., None]).sum(1) / masks.sum(1, keepdim=True).clamp_min(1))
        summaries = summaries.reshape(len(events), -1, events.shape[-1])
        chunk_mask = masks.any(1).reshape(len(events), -1)
        safe_mask = chunk_mask.clone()
        safe_mask[:, 0] = True
        summaries = self._think(summaries, safe_mask)
        chunks = chunks + summaries.reshape(-1, 1, events.shape[-1])
        masks = masks.clone()
        masks[:, 0] = True
        for layer in self.song_blocks:
            chunks = self._training_block(layer, chunks, masks)
        return chunks.reshape(len(events), -1, events.shape[-1])[:, :length] * valid[..., None]

    def _draft_training(self, batch, plan, cache):
        ids = batch['input_ids']
        onset = ids.eq(self.codec.ids['[AT]']) & (ids.eq(self.codec.tgt_id).cumsum(1) > 0)
        group = onset.cumsum(1)
        count = batch.get('levare_draft_events')
        if count is None:
            count = int(group[:, -1].max())
        if not count:
            return self.levare_review_score.weight.sum() * 0.
        shape = (ids.size(0), count + 1)
        def collect(values):
            return values.new_zeros(shape).scatter_add(1, group, values)[:, 1:]
        lengths = collect(ids.ne(self.codec.pad_id).float()).clamp_min(1.)
        embeddings = self.embedding(ids)
        event_sum = embeddings.new_zeros((*shape, embeddings.size(-1)))
        event_sum.scatter_add_(1, group[..., None].expand_as(embeddings), embeddings * ids.ne(self.codec.pad_id)[..., None])
        events = event_sum[:, 1:] / lengths[..., None]
        beats = collect(batch['token_beats'] * onset)
        valid = collect(onset.float()) > 0
        labels = batch['labels']
        target_pad = (labels[..., None] == self.rim_button_ids).any(-1)
        weights = batch.get('token_weights', labels.ne(-100)).float()
        confidence = collect(weights * target_pad) * batch.get('sample_weight', lengths.new_ones(len(ids)))[:, None]
        eligible = (collect(target_pad.float()) == 1) & (confidence > 0) & valid
        # The retained context has no representation of the removed notes.
        # Edit logits share the read path and vocabulary with actual infilling.
        draw = (torch.rand_like(lengths) if self.training else
                (beats * 73.71 + group[:, :1] * 11.).cos().mul(.5).add(.5))
        removed = (draw < .24) & eligible
        edit_rows = batch.get('levare_edit_example', ())
        # Schedule the expensive second decode once per selected batch. With
        # large batches an "any selected row" rule would request it nearly always.
        exercise = bool(edit_rows and edit_rows[0])
        if exercise:
            # Select an interval in the event sequence; include Holds, Slides,
            # Touch and multikey notes. Width follows actual sample length.
            n = valid.sum(1)
            anchor = (draw[:, 0] * n.clamp_min(1)).long().clamp_max(count - 1)
            distance = (torch.arange(count, device=ids.device)[None] - anchor[:, None]).abs()
            segment = (distance <= n.float().sqrt().long()[:, None] // 2) & valid
            edit_mask = torch.ones((len(ids), 1), device=ids.device, dtype=torch.bool)
            removed = torch.where(edit_mask, segment, removed)
        retained = valid & ~removed
        order = (~retained).int().argsort(dim=1, stable=True)
        pad_ids = collect((labels * target_pad).float()).long().clamp(0, self.codec.vocab_size - 1)
        # Compare genuine transitions with deliberately misplaced event material.
        # These are weak labels, so only changed and supervised entries get a vote.
        origin = torch.arange(count, device=ids.device)[None, :].expand_as(valid)
        other = (origin + (valid.sum(1, keepdim=True) // 2).clamp_min(1)) % valid.sum(1, keepdim=True).clamp_min(1)
        suspect = removed & _gather(eligible, other) & (_gather(pad_ids, other) != pad_ids)
        trial = torch.where(suspect[..., None], _gather(events, other), events)
        # Both views use the same beat and recording. Keep them in separate
        # batch rows so review attention cannot reveal the removed notes.
        near = _nearest(batch['levare_music_beats'], plan['mask'], beats)
        sound = _gather(plan['vectors'], near)
        timing = positions(beats, events.shape[-1])
        retained_mask = _gather(retained, order)
        views = torch.cat((_gather(events + sound + timing, order), trial + sound + timing))
        ctx, scored = self._encode_draft(views, torch.cat((retained_mask, valid))).chunk(2)
        review = dict(context=ctx, beats=_gather(beats, order), mask=retained_mask)
        read = self._read_edit(self.levare_mask_note.expand_as(events), beats, review)
        edit = F.linear(read, self.token_weight(), self.output_bias)
        cost = F.cross_entropy(edit.transpose(1, 2).float(), pad_ids, reduction='none')
        mass = confidence * removed * retained.any(1, keepdim=True)
        reconstruction = (mass * cost).sum() / mass.sum().clamp_min(1)
        if exercise:
            # Normal generation loss was already computed without a draft.
            # This second read sees only the retained events; supervision is
            # restricted to the missing events, including their timing tokens.
            target_group = F.pad(group[:, 1:], (0, 1))
            missing = F.pad(removed & edit_mask, (1, 0)).gather(1, target_group)
            selected = (missing & labels.ne(-100) & weights.gt(0) & retained.any(1, keepdim=True))
            indices = selected.flatten().nonzero().flatten()
            if len(indices):
                editor, edit_cache = self._edit_prefix(batch, cache, indices, review)
                edit_logits = self.decode(editor, edit_cache, incremental=False)
                edit_labels = labels.flatten().index_select(0, indices)
                event_weight = weights * batch.get('sample_weight', lengths.new_ones(len(ids)))[:, None]
                edit_weight = event_weight.flatten().index_select(0, indices)
                token_cost = F.cross_entropy(edit_logits.float(), edit_labels, reduction='none')
                reconstruction = reconstruction + (edit_weight * token_cost).sum() / edit_weight.sum().clamp_min(1.)
        logits = self.levare_review_score(scored).squeeze(-1).float()
        cost = F.binary_cross_entropy_with_logits(logits, suspect.float(), reduction='none')
        known = eligible * confidence.clamp_max(1)
        return reconstruction + (cost * known).sum() / known.sum().clamp_min(1)

    @staticmethod
    def _edit_prefix(batch, cache, indices, review, selected=None):
        # A causal decoder has no path from later input tokens to a selected
        # earlier logit. The complete retained draft stays visible in review.
        width = batch['input_ids'].size(1)
        if selected is None:
            selected = indices.tolist()
        limit = 1 + max(i % width for i in selected)
        editor = dict(batch, levare_review=review, levare_auxiliary_decode=True)
        for name in ('input_ids', 'token_beats', 'token_mask', 'reference_evidence',
                     'paired_music_features', 'hand_timeline', 'curve_left', 'curve_right',
                     'curve_mix', 'curve_override_queries'):
            if name in editor:
                editor[name] = editor[name][:, :limit]
        for name in ('tile_ids_cpu', 'local_tile_ids_cpu'):
            if name in editor:
                editor[name] = [row[:limit] for row in editor[name]]
        editor['loss_positions'] = indices // width * limit + indices % width
        # Phase queries must refer to this edit selection, not the main loss.
        compact = {flat: n for n, flat in enumerate(selected)}
        editor['loss_phase_queries'] = [(0, compact[r * width + p], tile)
            for r, p, tile in batch.get('phase_queries_cpu', ()) if r * width + p in compact]
        edit_cache = dict(cache)
        if 'edit_input_features' in cache:
            features = cache['edit_input_features']
            edit_cache['edit_input_features'] = {} if limit != width else dict(features)
            if 'disk' in features:
                edit_cache['edit_input_features']['disk'] = tuple(
                    v[:, :limit] if v is not None else None for v in features['disk'])
        return editor, edit_cache

    def _embed_groups(self, groups):
        device = self.embedding.weight.device
        lengths = torch.tensor([len(tokens) for tokens in groups], device=device)
        tokens = torch.tensor([token for event in groups for token in event], device=device)
        return F.embedding_bag(tokens, self.embedding.weight, lengths.cumsum(0) - lengths, mode='mean')[None]

    def _writer_pair_loss(self, batch, cache, examples):
        # Compare the actual writer at a human-authored decision. Both reads
        # get identical audio, notes, role, position, facts and dropout masks.
        ids = batch['input_ids']
        row, pos, a, b, token_a, token_b = torch.tensor(examples, device=ids.device).T
        indices = row * ids.size(1) + pos
        selected = [row_index * ids.size(1) + column for row_index, column, *_ in examples]
        probe, scoped = self._edit_prefix(batch, cache, indices, None, selected)
        plan = scoped['levare_plan']
        beats = batch['token_beats'].new_zeros((len(ids), 1))
        beats[row, 0] = batch['token_beats'][row, pos]
        common = dict(plan, beats=beats, expires=torch.full_like(beats, float('inf')),
                      active=torch.ones_like(beats, dtype=torch.bool), strength=torch.ones_like(beats))
        sample_index = torch.arange(len(row), device=row.device)
        def compare(codes):
            full = torch.zeros(len(ids), dtype=torch.long, device=ids.device)
            full[row] = codes
            material = self.levare_codes(full)[:, None]
            view = dict(scoped, levare_plan=dict(common, idea=material, alternate=material))
            logits = self.decode(probe, view, incremental=False).float()
            return logits[sample_index, token_a] - logits[sample_index, token_b]
        # Only one extra decode retains activations. Randomize which branch
        # learns, restoring the RNG before its matched read.
        train_a = bool(torch.rand(()) < .5)
        devices = [] if ids.device.type == 'cpu' else [ids.device.index]
        with torch.random.fork_rng(devices=devices, device_type=ids.device.type if devices else 'cuda'), torch.no_grad():
            reference = compare(b if train_a else a)
        live = compare(a if train_a else b)
        margin = live - reference if train_a else reference - live
        mass = batch['token_weights'][row, pos] * batch['sample_weight'][row]
        return ((.7 - margin).relu() * mass).sum() / mass.sum().clamp_min(1.)

    def _preference_music(self, sample, cache, row):
        # Reuse only chart-independent encoder outputs with their gradients.
        # The main training plan may contain teacher actions or chart controls.
        song=cache['song'][row:row+1,:sample['song_mask'].size(1)]
        vectors=cache['levare_plan']['vectors'][row:row+1,:sample['levare_music_mask'].size(1)]
        shared=dict(song=song,song_mask=sample['song_mask'],song_beats=sample['song_beats'],
                    condition=self.condition_context(sample))
        if hasattr(self,'intensity'):
            shared['curve_rates'],shared['curve_context']=self.intensity.plan(song,sample,training=False)
        shared['levare_plan']=self._plan_recording(sample,vectors,cache['preference_music_summary'][row:row+1],None,shared)
        return shared

    def _preference_local_audio(self, sample, shared):
        audio = dict(shared)
        audible = sample['condition'].new_ones((1,), dtype=torch.bool)
        audio.update(self.encode_local_audio(sample, audible))
        audio.update(self.encode_beat_features(sample))
        if hasattr(self, 'local_writing'):
            audio.update(self.local_writing.plan(shared['song'], sample))
        return audio

    def _draft_preference_score(self, side, cache, row):
        # A reviewed deletion can leave one side empty. Use the recording
        # summary so the reviewer can evaluate that rest.
        if not side['ids']:
            evidence = cache['preference_music_summary'][row].mean(0)
        else:
            device = self.embedding.weight.device
            plan = cache['levare_plan']
            beats = torch.tensor([side['beats']], device=device, dtype=torch.float32)
            mask = torch.ones_like(beats, dtype=torch.bool)
            changed = torch.tensor(side['changed'], device=device, dtype=torch.bool)
            h = self._draft_context(self._embed_groups(side['ids']), beats, mask,
                plan['vectors'][row:row+1], plan['music_beats'][row:row+1], plan['mask'][row:row+1])
            evidence = h[0, changed].mean(0) if any(side['changed']) else h.mean((0, 1))
        return self.levare_preference_score(evidence).squeeze(-1)

    def _draft_likelihood(self, sample, audio):
        logits = self.decode(sample, audio, incremental=False)
        labels = sample['labels'].flatten()
        weight = sample['token_weights'].flatten() * labels.ne(-100)
        if 'loss_positions' in sample:
            labels = labels.index_select(0, sample['loss_positions'])
            weight = weight.index_select(0, sample['loss_positions'])
        costs = F.cross_entropy(logits.float().reshape(-1, self.codec.vocab_size), labels,
                                ignore_index=-100, reduction='none')
        return -(costs * weight).sum() / weight.sum().clamp_min(1)

    def _preference_loss(self, pairs, cache):
        from maichart.composer_v2.train import _device_batch

        device = self.embedding.weight.device
        losses = []
        for pair in pairs:
            row, answer = pair['row'], pair['preferred']
            sides = (pair['a'], pair['b'])
            quality, likelihood = [], []
            samples = [side.get('writer_batch') for side in sides]
            if answer=='both_bad' or (answer!='both_good' and None in samples):
                samples = [None, None]
            samples = [dict(_device_batch(sample, device), levare_preference_writer=True)
                       if sample is not None else None for sample in samples]
            first = next((sample for sample in samples if sample is not None), None)
            shared = self._preference_music(first, cache, row) if first is not None else None
            same_tiles = (all(sample is not None for sample in samples) and 'preference_anchors' in first
                          and samples[0]['preference_anchors']==samples[1].get('preference_anchors'))
            common_local = self._preference_local_audio(first, shared) if same_tiles else None
            for side, sample in zip(sides, samples):
                # Both sides start from the same random state, independently of
                # their display order. Dropout and gradient checkpointing stay active.
                with torch.random.fork_rng(devices=[] if device.type=='cpu' else [device.index],
                                           device_type=device.type if device.type!='cpu' else 'cuda'):
                    quality.append(self._draft_preference_score(side, cache, row))
                    if sample is not None:
                        audio = dict(common_local) if same_tiles else self._preference_local_audio(sample, shared)
                        likelihood.append(self._draft_likelihood(sample, audio))
            if answer in ('a', 'b'):
                sign = 1 if answer == 'a' else -1
                loss = F.softplus(-sign * (quality[0] - quality[1]))
                if len(likelihood) == 2:
                    loss = loss + F.softplus(-sign * (likelihood[0] - likelihood[1]))
            else:
                sign = 1 if answer == 'both_good' else -1
                loss = F.softplus(-sign * torch.stack(quality)).mean()
                if sign == 1 and likelihood:
                    loss = loss - torch.stack(likelihood).mean()
            losses.append(loss * min(1., pair['weight']))
        return torch.stack(losses).mean()

    def _phrase_training(self, batch, cache):
        scope = self.levare_phrase_scope
        training = self.training
        self.eval()
        try:
            with torch.no_grad():
                if cache is None:
                    cache = self.encode_audio(batch)
                cache = dict(cache, writer_audio_kv={
                    layer: (layer.local_attention.memory(cache['local']),
                            layer.song_attention.memory(cache['song']) if layer.song_attention is not None else None)
                    for layer in self.decoder})
            return self._phrase_training_pair(batch, cache, scope, training)
        finally:
            self.train(training)

    def _phrase_training_pair(self, batch, cache, scope, training):
        phrase = self.levare_phrase
        plan = cache['levare_plan']
        code, distances = phrase.assignments(batch['levare_free_phrase_features'][:, 0])
        start, end, seconds = batch['levare_free_phrase_span'].unbind(-1)
        active = end > start
        proposal = dict(code=code[:, None], beats=start, expires=end, strength=torch.ones_like(start), active=active)

        def draft(ideas):
            planned = plan if ideas is None else {**plan, 'free_phrases': self.prepare_free_phrases(ideas)}
            return self.decode(batch, dict(cache, levare_plan=planned), incremental=False)

        labels = batch['labels']
        weights = batch['token_weights'] * labels.ne(-100)
        weights = weights * self.levare_phrase_choices[labels.clamp_min(0)]
        stamps = batch['token_beats']
        weights = weights * ((stamps >= start) & (stamps < end))
        mass = weights.sum(1)
        if 'loss_positions' in batch:
            positions = batch['loss_positions']
            weighted = weights.flatten().index_select(0, positions)
            selected = labels.flatten().index_select(0, positions)
            rows = positions // labels.size(1)

            def nll(logits):
                loss = F.cross_entropy(logits.float(), selected, ignore_index=-100, reduction='none')
                return mass.new_zeros(len(mass)).scatter_add(0, rows, loss * weighted) / mass.clamp_min(1.)
        else:
            def nll(logits):
                loss = F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=-100, reduction='none')
                return (loss * weights).sum(1) / mass.clamp_min(1.)

        observed = (mass > 0).float() * batch.get('sample_weight', torch.ones_like(mass))

        def mean(values):
            return (values * observed).sum() / observed.sum().clamp_min(1.)

        foil = scope == PHRASE_WRITER and training and batch.get('levare_phrase_foil', False)
        with torch.no_grad():
            alternate = None
            if foil:
                other = distances.masked_fill(F.one_hot(code, CODE_COUNT).bool() | ~phrase.available, float('inf'))
                alternate = dict(proposal, code=other.argmin(-1)[:, None],
                                 active=active & other.isfinite().any(-1, keepdim=True))
            baseline = draft(alternate)
            control = nll(baseline)
        if scope == PHRASE_WRITER:
            logits = draft(proposal)
            target = nll(logits)
            loss = mean(target + .25 * F.softplus((target - control + .08) * 8.) / 8.)
            objective = 'levare_free_writer_loss'
        else:
            with torch.no_grad():
                target = nll(draft(proposal))
                gain = (control - target).clamp(0., .12) / .12
            logits = baseline
            scores = phrase.audio_scores(plan['phrase_acoustics'], plan['vectors'], plan['mask'])
            at, nearby = batch['levare_free_phrase_positions'].squeeze(1).unbind(1)
            positive, nearby_scores = _gather(scores, torch.stack((at, nearby), dim=1)).unbind(1)
            choices = positive[:, :CODE_COUNT].masked_fill(~phrase.available, -1.e4)
            select = F.cross_entropy(choices, code, reduction='none')
            gate = F.binary_cross_entropy_with_logits(positive[:, CODE_COUNT], gain, reduction='none')
            nearby_gate = nearby_scores[:, CODE_COUNT]
            contrast = (F.softplus(nearby_gate - positive[:, CODE_COUNT] + .5) +
                        .5 * F.softplus(nearby_gate)) * (at != nearby)
            duration = F.smooth_l1_loss(positive[:, CODE_COUNT + 1], seconds[:, 0].log1p(), reduction='none')
            loss = mean(gate + gain * (select + .5 * contrast + .25 * duration))
            objective = 'levare_free_selector_loss'
        return dict(logits=logits, **{objective: loss}, levare_free_phrase_gain=mean(control - target),
                    levare_free_phrase_mass=observed.sum() if scope == PHRASE_WRITER else (observed * gain).sum(),
                    levare_free_phrase_observed=observed.sum(),
                    **({'curve_rates': cache['curve_rates']} if 'curve_rates' in cache else {}))

    def forward(self, batch, *, audio_cache=None):
        if self.levare_phrase_scope is not None:
            return self._phrase_training(batch, audio_cache)
        cache = self.encode_audio(batch) if audio_cache is None else audio_cache
        edit_rows = batch.get('levare_edit_example', ())
        rereads = (edit_rows and edit_rows[0]) or (self.config.levare_action_grounding
                                                   and batch.get('levare_writer_pairs'))
        if self.training and rereads and 'labels' in batch and 'layout_replay' not in batch:
            cache = dict(cache, edit_input_features={})
            if torch.is_grad_enabled() and (not getattr(self, 'activation_checkpointing', False)
                                            or getattr(self, 'activation_checkpointing_scope', 'all') == 'auxiliary'):
                # The main, edited and alternative-code drafts hear exactly the
                # same encoded audio. Only the queries and their dropout differ.
                # Each forward owns these differentiable projections.
                cache['writer_audio_kv'] = {
                    layer: (layer.local_attention.memory(cache['local']),
                            layer.song_attention.memory(cache['song']) if layer.song_attention is not None else None)
                    for layer in self.decoder}
        result = super().forward(batch, audio_cache=cache)
        plan = cache['levare_plan']
        if 'labels' not in batch:
            return result
        if self.training and self.config.levare_action_grounding and batch.get('levare_writer_pairs'):
            result['levare_writer_pair_loss'] = self._writer_pair_loss(batch, cache, batch['levare_writer_pairs'])
        if batch.get('levare_preferences'):
            result['levare_preference_loss'] = self._preference_loss(batch['levare_preferences'], cache)
        result['levare_editor_loss'] = self._draft_training(batch, plan, cache)
        mask = cache['levare_hidden']
        weights = batch.get('sample_weight', plan['vectors'].new_ones(len(mask)))
        if 'mechanics_rows' in batch:
            weights = weights * ~batch['mechanics_rows'].bool()
        if self.config.levare_action_selection and 'levare_action_evidence' in batch:
            result['levare_selection_loss'] = self.levare_selector.loss(
                plan['action_lift'], plan['action_occurrence'], batch['levare_action_evidence'],
                batch['levare_action_observed'] & plan['mask'], weights)
            result['levare_selection_loss'] += self.levare_selector.sections.loss(plan['section_profile'], batch, weights)
            durations = batch['levare_sustain_logtime']
            mass = (durations >= 0) * plan['mask'][..., None] * weights[:, None, None]
            cost = F.smooth_l1_loss(plan['sustain_logtime'], durations, reduction='none')
            result['levare_selection_loss'] += (cost * mass).sum() / mass.sum().clamp_min(1.)
        sound = self.levare_sound_readout(plan['vectors'])
        truth = batch['levare_music'][..., -9:].float().tanh()
        weight = mask * weights[:, None]
        result['levare_audio_loss'] = (F.smooth_l1_loss(sound.float(), truth, reduction='none').mean(-1)
                                       * weight).sum() / weight.sum().clamp_min(1.)
        if 'levare_plan_mask' in batch:
            idx = batch['levare_plan_positions']
            subject = batch['levare_plan_objects']
            rows = torch.arange(len(idx), device=idx.device)[:, None]
            reliable = batch['levare_plan_weights'] * batch['levare_plan_mask'] * weights[:, None]
            owner = batch['levare_plan_owner']
            # The owner sees the complete chart once; other examples learn
            # from changes inside their actual positive-weight target span.
            times = batch['levare_token_seconds']
            target = batch['labels'].ne(-100) & batch['token_weights'].gt(0)
            lo = times.masked_fill(~target, float('inf')).amin(1, keepdim=True)
            hi = times.masked_fill(~target, -float('inf')).amax(1, keepdim=True)
            stamps = batch['levare_plan_seconds']
            reliable = reliable * (owner[:, None] | ((stamps >= lo) & (stamps <= hi)))
            probs = plan['ops'][rows, idx, subject]
            costs = F.cross_entropy(probs.flatten(0, 1).float(), (1 + batch['levare_plan_ops']).flatten(),
                                    reduction='none').reshape_as(idx)
            # Several musical decisions can be valid for one object in a song.
            # Supervise a distribution over all observed changes rather than
            # training every other attack as a known negative.
            salience = plan['ops'][..., 1:].float().logsumexp(-1) - plan['ops'][..., 0]
            log_pointer = salience.masked_fill(~plan['mask'][..., None], -1.e4).log_softmax(1)
            position_cost = -log_pointer[rows, idx, subject]
            action = batch['levare_plan_actions']
            grounded = F.cross_entropy(_gather(plan['code_scores'], idx).transpose(1, 2).float(), action,
                                       reduction='none')
            if self.config.levare_action_grounding:
                # Compete across subjects at the same time, and across known
                # landmarks for the same action. A constant per-song bias
                # cannot distinguish two different demonstrated passages.
                logits = _gather(plan['ops'].float(), idx)
                odds = (logits[..., 1:] - logits[..., :1]).flatten(2)
                joint = F.cross_entropy(odds.transpose(1, 2), 3 * subject + batch['levare_plan_ops'],
                                        reduction='none')
                observed = batch['levare_plan_mask']
                evidence = _gather(plan['code_scores'], idx).float().masked_fill(~observed[..., None], -1.e4)
                where = -evidence.log_softmax(1).gather(2, action[..., None]).squeeze(-1)
                grounded = grounded + joint + .5 * where
            # Read only the demonstration's embedding, with no continuous
            # audio state available to answer in place of the code.
            desc = F.smooth_l1_loss(self.levare_relation(self.levare_codes(action)).float(), batch['levare_plan_relation'],
                                    reduction='none').mean(-1)
            # A small change budget counteracts proposals at every audio frame.
            # Unlabelled positions are not labelled "wrong" or "stop".
            density = (1. - plan['ops'].float().softmax(-1)[..., 0]).mean(-1)
            budget = ((density * plan['mask']).sum(1) / plan['mask'].sum(1).clamp_min(1) -
                      batch['levare_plan_mask'].sum(1) / (4 * plan['mask'].sum(1).clamp_min(1))).relu()
            supervised = owner * (reliable.sum(1) > 0)
            result['levare_plan_loss'] = (reliable * (costs + grounded + desc + .25 * position_cost)).sum() / reliable.sum().clamp_min(1.)
            result['levare_plan_loss'] += (budget * supervised).sum() / supervised.sum().clamp_min(1)
        return result

    def loss(self, output, batch):
        if self.levare_phrase_scope is not None:
            key = ('levare_free_writer_loss' if self.levare_phrase_scope == PHRASE_WRITER
                   else 'levare_free_selector_loss')
            with torch.no_grad():
                # The main token metrics still describe the sampled author data.
                ordinary = {name: output[name] for name in ('logits', 'curve_rates') if name in output}
                ordinary_batch = {name: value for name, value in batch.items() if name != 'gesture_positions'}
                _, metrics = super().loss(ordinary, ordinary_batch)
            return output[key], dict(metrics, loss=output[key].detach(), **{key: output[key].detach()},
                                     levare_free_phrase_gain=output['levare_free_phrase_gain'].detach(),
                                     levare_free_phrase_mass=output['levare_free_phrase_mass'].detach(),
                                     levare_free_phrase_observed=output['levare_free_phrase_observed'].detach())
        total, metrics = super().loss(output, batch)
        for name, strength in (('levare_audio_loss', .04), ('levare_plan_loss', .12), ('levare_writer_pair_loss', .06),
                               ('levare_selection_loss', .15),
                               ('levare_editor_loss', .08), ('levare_preference_loss', .12)):
            if name in output:
                total = total + strength * output[name]
                metrics[name] = output[name].detach()
        metrics['loss'] = total.detach()
        return total, metrics

    @torch.no_grad()
    def review_draft(self, points, song):
        if not points:
            return dict(rewrite=[], priority=[], partners=[], quality=0.)
        device = self.embedding.weight.device
        from maichart.composer_v2.stream_data import _song_cache_key
        key = getattr(song, 'stream_cache_key', None) or _song_cache_key(song)
        shared = next((values[0] for identity, values in self._levare_cache.items() if identity[0] == key), None)
        if shared is None:
            batch = {name: value[None].to(device) for name, value in audio_evidence(song).items()}
            music, _, _ = self._music(batch)
            grid, repeat = batch['levare_music_beats'], batch['levare_music_repeat']
            mask = batch['levare_music_mask']
        else:
            music, mask, grid, repeat = (shared[k] for k in ('vectors', 'mask', 'music_beats', 'repeat'))
        encoded = [self.codec.encode_points([point]) for point in points]
        events = self._embed_groups(encoded)
        beats = torch.tensor([[float(p.beat) for p in points]], device=device)
        valid = torch.ones_like(beats, dtype=torch.bool)
        context = self._draft_context(events, beats, valid, music, grid, mask)
        scores = self.levare_review_score(context).squeeze(-1).sigmoid()
        anchor = _nearest(grid, mask, beats)
        partners = _nearest(beats, valid, grid.gather(1, repeat.gather(1, anchor)))
        human = bool(self.levare_human_evidence)
        approval = self.levare_preference_score(context).squeeze(-1).sigmoid() if human else None
        bad = (scores + 1. - approval) / 2. if human else scores
        return dict(rewrite=bad[0].tolist(), priority=bad[0].tolist(), partners=partners[0].tolist(),
                    human_preferences=human, quality=float(1. - bad.topk(min(8, len(points))).values.mean()),
                    context=context, beats=beats, mask=valid)
