"""Music, prospective movement and retrospective editing in one composer."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from maichart.composer_v2.hand_timeline import HOLD_PAD, N_HOLD, WAIT, TRACE
from maichart.composer_v2.model import ComposerV2, positions
from .data import MUSIC_DIM, RELATION_DIM, MAX_CHANGES, audio_evidence
from .training_gru import TrainingGRU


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
        ops = self.levare_operations(states).reshape(*states.shape[:2], 4, 4)
        scores = self.levare_code_scores(states).float()
        if seed is not None:
            generator = torch.Generator(device=scores.device).manual_seed(seed)
            uniform = torch.rand(scores.shape, device=scores.device, generator=generator)
            scores = scores - .4 * (-uniform.clamp_min(1.e-6).log()).clamp_min(1.e-6).log()
        probabilities = scores.softmax(-1)
        codes = probabilities.argmax(-1)
        choice = self.levare_codes(codes)
        soft = probabilities.to(choice.dtype) @ self.levare_codes.weight
        choice = choice + (soft - soft.detach())
        mask = batch['levare_music_mask']
        change = 1. - ops.float().softmax(-1)[..., 0]
        all_changes = change.masked_fill(~mask[..., None], -1.).flatten(1)
        importance, address = all_changes.topk(min(MAX_CHANGES, all_changes.shape[1]))
        index, subject = address // 4, address % 4
        row = torch.arange(len(mask), device=mask.device)[:, None]
        selected_ops = ops[row, index, subject, 1:].softmax(-1)
        operation = selected_ops.argmax(-1)
        role_context = self.levare_object(subject) + selected_ops @ self.levare_operation.weight
        idea = _gather(choice, index) + role_context
        # Free code and release carry no prescribed gesture. The operation
        # remains addressable so the preceding idea can actually expire.
        free = (operation == 2) | (_gather(codes, index) == 0)
        content = torch.where(free[..., None], torch.zeros_like(idea), idea)
        # A second interpretation can take over when the notes actually
        # written leave a different hand occupied at this point.
        runner_up = scores.topk(2, dim=-1).indices[..., 1]
        alternate = self.levare_codes(_gather(runner_up, index))
        alternate = torch.where(free[..., None], torch.zeros_like(alternate),
                                idea - _gather(choice, index) + alternate)
        beats = batch['levare_music_beats'].gather(1, index)
        active = importance > .5
        supersedes = ((subject[:, :, None] == subject[:, None, :]) & active[:, None, :]
                      & (beats[:, None, :] > beats[:, :, None]))
        expires = beats[:, None, :].masked_fill(~supersedes, float('inf')).amin(-1)
        return dict(idea=content, alternate=alternate, role_context=role_context,
                    subject=subject, operation=operation, code=_gather(codes, index),
                    beats=beats, expires=expires,
                    seconds=batch['levare_music_seconds'].gather(1, index),
                    strength=importance.clamp_min(0.), active=active,
                    global_music=global_music, vectors=vectors, ops=ops, music_beats=batch['levare_music_beats'], repeat=batch['levare_music_repeat'],
                    relation=self.levare_relation(choice + states), mask=mask)

    def encode_audio(self, batch):
        cache = super().encode_audio(batch)
        keys = batch.get('song_cache_key', ())
        seed = batch.get('intent_seed')
        reusable = not self.training and not torch.is_grad_enabled() and len(keys) == 1 and seed is not None
        key = None if not reusable else (keys[0], seed, tuple(batch['condition'][0].tolist()),
               tuple(batch['condition_known'][0].tolist()) if 'condition_known' in batch else ())
        if reusable and key in self._levare_cache:
            plan, hidden = self._levare_cache[key]
        else:
            music, summary, hidden = self._music(batch, hide=self.training)
            plan = self._plan(batch, music, summary, seed)
            if reusable:
                if len(self._levare_cache) >= 4:
                    self._levare_cache.clear()
                self._levare_cache[key] = plan, hidden
        cache.update(levare_plan=plan, levare_hidden=hidden)
        return cache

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
        # The original branch and its causal cache remain usable. Re-encode the
        # retained symbolic prefix on this fork before the first divergent draw.
        return {**{key: value for key, value in cache.items() if key != 'decode_state'},
                'levare_plan': {**plan, 'idea': idea, 'alternate': alternate, 'code': codes}}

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
            weights = logits.masked_fill(~valid, -1.e4).softmax(-1) * valid
            # Reconcile the initial intentions with the committed state of this
            # branch. Re-reading a prediction cannot itself create a new fact.
            choices = weights @ torch.cat((material, plan['alternate']), -1)
            intention, alternate = choices.chunk(2, dim=-1)
            update = self.levare_feedback(torch.cat((intention, facts), -1)).sigmoid()
            revised = intention + facts.amax(-1, keepdim=True) * update * (alternate - intention)
            x = x + .4 * float(batch.get('intent_strength', 1.)) * self.levare_write(revised).tanh()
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
    def _edit_prefix(batch, cache, indices, review):
        # A causal decoder has no path from later input tokens to a selected
        # earlier logit. The complete retained draft stays visible in review.
        width = batch['input_ids'].size(1)
        selected = indices.tolist()
        limit = 1 + max(i % width for i in selected)
        editor = dict(batch, levare_review=review)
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

    def _preference_loss(self, pairs, plan):
        device = self.embedding.weight.device
        losses = []
        for pair in pairs:
            row = pair['row']
            quality, likelihood = [], []
            for side in (pair['a'], pair['b']):
                # A reviewed deletion can leave one side empty. The recording
                # representation anchors a rest without inventing an event.
                if side['ids']:
                    beats = torch.tensor([side['beats']], device=device, dtype=torch.float32)
                    mask = torch.ones_like(beats, dtype=torch.bool)
                    changed = torch.tensor(side['changed'], device=device, dtype=torch.bool)
                    h = self._draft_context(self._embed_groups(side['ids']), beats, mask,
                        plan['vectors'][row:row+1], plan['music_beats'][row:row+1], plan['mask'][row:row+1])
                    evidence = h[0, changed].mean(0) if any(side['changed']) else h.mean((0, 1))
                else:
                    evidence = plan['global_music'][row].mean(0)
                quality.append(self.levare_preference_score(evidence).squeeze(-1))
                sample = side.get('writer_batch')
                if sample is not None:
                    sample = {k: v.to(device) if torch.is_tensor(v) else v for k, v in sample.items()}
                    sample['levare_preference_writer'] = True
                    # Ordinary causal event likelihood; the losing or preferred
                    # future never enters the inputs of the competing version.
                    audio = self.encode_audio(sample)
                    logits = self.decode(sample, audio, incremental=False)
                    labels = sample['labels']
                    weight = sample['token_weights'].flatten() * labels.flatten().ne(-100)
                    labels = labels.flatten()
                    if 'loss_positions' in sample:
                        labels = labels.index_select(0, sample['loss_positions'])
                        weight = weight.index_select(0, sample['loss_positions'])
                    costs = F.cross_entropy(logits.float().reshape(-1, self.codec.vocab_size),
                                            labels, ignore_index=-100, reduction='none')
                    likelihood.append(-(costs * weight).sum() / weight.sum().clamp_min(1))
            answer = pair['preferred']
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

    def forward(self, batch, *, audio_cache=None):
        cache = self.encode_audio(batch) if audio_cache is None else audio_cache
        edit_rows = batch.get('levare_edit_example', ())
        if self.training and edit_rows and edit_rows[0] and 'labels' in batch and 'layout_replay' not in batch:
            # The second teacher-forced decode adds a retained-draft context;
            # its input token IDs, beat positions and audio tile map are identical.
            # Share geometry and indices, keeping activations and dropout independent.
            cache = dict(cache, edit_input_features={})
        result = super().forward(batch, audio_cache=cache)
        plan = cache['levare_plan']
        if 'labels' not in batch:
            return result
        if batch.get('levare_preferences'):
            result['levare_preference_loss'] = self._preference_loss(batch['levare_preferences'], plan)
        result['levare_editor_loss'] = self._draft_training(batch, plan, cache)
        mask = cache['levare_hidden']
        weights = batch.get('sample_weight', plan['vectors'].new_ones(len(mask)))
        if 'mechanics_rows' in batch:
            weights = weights * ~batch['mechanics_rows'].bool()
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
            reliable = reliable * owner[:, None]
            probs = plan['ops'][rows, idx, subject]
            costs = F.cross_entropy(probs.flatten(0, 1).float(), (1 + batch['levare_plan_ops']).flatten(),
                                    reduction='none').reshape_as(idx)
            # Several musical decisions can be valid for one object in a song.
            # Supervise a distribution over all observed changes rather than
            # training every other attack as a known negative.
            salience = plan['ops'][..., 1:].float().logsumexp(-1) - plan['ops'][..., 0]
            log_pointer = salience.masked_fill(~plan['mask'][..., None], -1.e4).log_softmax(1)
            position_cost = -log_pointer[rows, idx, subject]
            desc = F.smooth_l1_loss(_gather(plan['relation'], idx), batch['levare_plan_relation'],
                                    reduction='none').mean(-1)
            # A small change budget counteracts proposals at every audio frame.
            # Unlabelled positions are not labelled "wrong" or "stop".
            density = (1. - plan['ops'].float().softmax(-1)[..., 0]).mean(-1)
            budget = ((density * plan['mask']).sum(1) / plan['mask'].sum(1).clamp_min(1) -
                      batch['levare_plan_mask'].sum(1) / (4 * plan['mask'].sum(1).clamp_min(1))).relu()
            supervised = owner * (reliable.sum(1) > 0)
            result['levare_plan_loss'] = (reliable * (costs + desc + .25 * position_cost)).sum() / reliable.sum().clamp_min(1.)
            result['levare_plan_loss'] += (budget * supervised).sum() / supervised.sum().clamp_min(1)
        return result

    def loss(self, output, batch):
        total, metrics = super().loss(output, batch)
        for name, strength in (('levare_audio_loss', .04), ('levare_plan_loss', .12),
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
