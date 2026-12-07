"""Learn unlabelled phrase codes on authored continuations."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from maichart.composer_v2.motion_writing import contact, event_rows


FIRST_CODE = 9
CODE_COUNT = 55
CODE_WIDTH = 32
FEATURES = 36
TARGET_VERSION = 'levare_unlabelled_phrases_v1'


def validate_sampling(temperature, top_p):
    if temperature is not None and (type(temperature) not in (int, float)
                                    or not math.isfinite(temperature) or not 0 <= temperature <= 2):
        raise ValueError('构思温度必须在 0 到 2 之间。')
    if top_p is not None and (type(top_p) not in (int, float) or not 0 < top_p <= 1):
        raise ValueError('构思 Top-p 必须大于 0 且不超过 1。')


def nucleus(logits, valid, top_p):
    if top_p is None or top_p == 1:
        return valid
    order = logits.masked_fill(~valid, -1.e9).argsort(dim=-1, descending=True)
    sorted_valid = valid.gather(-1, order)
    probabilities = logits.gather(-1, order).masked_fill(~sorted_valid, -1.e9).softmax(-1)
    keep = sorted_valid & (probabilities.cumsum(-1) - probabilities < top_p)
    return torch.zeros_like(valid).scatter(-1, order, keep)


def boundaries(song, acoustic, quality):
    """Summarize authored gestures at acoustic changes and note transitions."""
    empty = dict(features=np.empty((0, FEATURES), np.float32),
                 spans=np.empty((0, 2), np.int64),
                 anchors=np.empty(0, np.int64), ends=np.empty(0, np.float32))
    points = song.points
    if len(points) < 4 or song.learning_role == 'mechanics':
        return empty
    seconds = song.clock.at_floats([float(point.beat) for point in points])
    landmarks = acoustic['levare_music_seconds'].numpy()
    sections = acoustic['levare_music_section'].numpy()
    changes = landmarks[1:][sections[1:] != sections[:-1]]
    approved = quality(seconds) > 0
    frames, _ = event_rows(points, approved)
    pads = np.asarray([contact(point.note_text)[1] for point in points])
    gap = np.diff(seconds, prepend=seconds[0])
    typical = max(.06, float(np.median(gap[1:])))
    relative = ((pads - np.roll(pads, 1) + 4) % 8 - 4) / 4.
    relative[(pads == 0) | (np.roll(pads, 1) == 0)] = 0.
    relative[0] = 0.
    # Holds, slides, touch holds, chords, relative movement, repeated
    # contacts and paths are observations shared by every code.
    fields = np.column_stack((frames[:, 1:6], frames[:, 7], frames[:, 9:11],
                              relative, np.abs(relative), np.log1p(gap / typical),
                              frames[:, 11:].sum(axis=1).clip(0, 2) / 2.))
    hard = set(np.searchsorted(seconds, changes).tolist())
    hard.update(np.flatnonzero(approved[1:] != approved[:-1]) + 1)
    natural = (gap > max(.28, 2.4 * typical))
    # A change in direction or sustained action can close a phrase even
    # when the music keeps a steady pulse.
    natural[1:] |= (frames[:-1, 10] > 0) | ((frames[:-1, 1:3].sum(1) > 0) & (gap[1:] > 1.6 * typical))
    spans, anchors, ends, features = [], [], [], []
    begin = 0
    for end in range(1, len(points) + 1):
        if end != len(points) and end not in hard and end - begin < 60:
            if not natural[end] or end - begin < 5 or seconds[end] - seconds[begin] < 1.25:
                continue
        if end - begin >= 4 and approved[begin:end].all():
            first = seconds[begin]
            # The bound is a training span; the writer later estimates it
            # independently from the recording.
            tail = min(float(song.audio.duration_sec),
                       seconds[end - 1] + min(typical, gap[end]) if end < len(points)
                       else seconds[end - 1] + typical)
            if tail > first and 0 <= first < landmarks[-1]:
                # Keep the complete gesture's shape in three relative
                # portions, independent of the recording's tempo.
                section = ((seconds[begin:end] - first) / (tail - first) * 3).astype(int).clip(0, 2)
                feature = np.concatenate([
                    fields[begin:end][section == k].mean(0) if np.any(section == k)
                    else np.zeros(fields.shape[1]) for k in range(3)])
                features.append(feature)
                spans.append((begin, end))
                anchors.append(max(0, np.searchsorted(landmarks, first, side='right') - 1))
                ends.append(tail)
        begin = end
    return dict(features=np.asarray(features, np.float32).reshape(-1, FEATURES),
                spans=np.asarray(spans, np.int64).reshape(-1, 2),
                anchors=np.asarray(anchors, np.int64), ends=np.asarray(ends, np.float32))


def fit_codebook(features):
    """Initialize stable, data-driven code assignments once per training lineage."""
    mean = features.mean(0)
    scale = features.std(0).clip(.10, None)
    standardized = np.unique(np.round((features - mean) / scale, 5), axis=0)
    count = min(CODE_COUNT, len(standardized))
    centers = [standardized[np.argmin(np.square(standardized).sum(1))]]
    remaining = np.full(len(standardized), np.inf, np.float32)
    for _ in range(1, count):
        remaining = np.minimum(remaining, np.square(standardized - centers[-1]).mean(1))
        centers.append(standardized[remaining.argmax()])
    centers = np.asarray(centers, dtype=np.float32)
    for _ in range(8):
        distance = np.square(standardized[:, None] - centers[None]).mean(2)
        assignment = distance.argmin(1)
        for row in range(count):
            members = standardized[assignment == row]
            if len(members):
                centers[row] = members.mean(0)
    return mean, scale, np.pad(centers, ((0, CODE_COUNT - count), (0, 0))), count


class PhraseCodes(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.codes = nn.Embedding(CODE_COUNT, CODE_WIDTH)
        self.write = nn.Linear(CODE_WIDTH, 3 * width, bias=False)
        self.choose_components = nn.Linear(CODE_WIDTH, 3 * width, bias=False)
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.choose_components.weight)
        self.listen = nn.Linear(width, 32)
        self.chooser = nn.Sequential(nn.Linear(32 * 4, 64), nn.GELU(), nn.Linear(64, CODE_COUNT + 2))
        nn.init.constant_(self.chooser[-1].bias, 0.)
        with torch.no_grad():
            self.chooser[-1].bias[CODE_COUNT] = -2.
        self.register_buffer('center', torch.zeros(CODE_COUNT, FEATURES))
        self.register_buffer('mean', torch.zeros(FEATURES))
        self.register_buffer('scale', torch.ones(FEATURES))
        self.register_buffer('available', torch.zeros(CODE_COUNT, dtype=torch.bool))
        self.register_buffer('writer_updates', torch.zeros((), dtype=torch.long))
        self.register_buffer('selector_updates', torch.zeros((), dtype=torch.long))

    def install_codebook(self, features):
        mean, scale, center, count = fit_codebook(features)
        for target, value in ((self.mean, mean), (self.scale, scale), (self.center, center)):
            target.copy_(torch.from_numpy(value))
        self.available[:count] = True
        return count

    def assignments(self, feature):
        normalized = (feature.float() - self.mean) / self.scale
        distance = (normalized[:, None] - self.center[None]).square().mean(-1)
        distance = distance.masked_fill(~self.available, 1.e4)
        return distance.argmin(-1), distance

    def audio_scores(self, states, vectors, mask):
        local = self.listen(F.layer_norm(vectors.detach(), (vectors.size(-1),))).tanh()
        mean = (local * mask[..., None]).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)[..., None]
        following = torch.cat((local[:, 1:], local[:, -1:]), dim=1)
        following = torch.where(F.pad(mask[:, 1:], (0, 1))[..., None], following, local)
        return self.chooser(torch.cat((states.detach(), local, local - mean, following - local), dim=-1)).float()

    def proposals(self, scores, batch, seed, temperature, top_p):
        mask = batch['levare_music_mask']
        temperature = 1. if temperature is None else temperature
        logits = scores[..., :CODE_COUNT]
        if temperature:
            logits = (logits - logits.amax(-1, keepdim=True)) / max(temperature, 1.e-6)
        valid = nucleus(logits, self.available.expand_as(logits), top_p)
        if temperature and seed is not None:
            generator = torch.Generator(device=logits.device).manual_seed(seed ^ 0xA341316C)
            uniform = torch.rand(logits.shape, device=logits.device, generator=generator)
            logits = logits - (-uniform.clamp_min(1.e-6).log()).clamp_min(1.e-6).log()
        code = logits.masked_fill(~valid, -1.e9).argmax(-1)
        strength = scores[..., CODE_COUNT].sigmoid()
        # Collapse neighbouring peaks before competing with named actions.
        prior = F.pad(strength[:, :-1].masked_fill(~mask[:, :-1], -1.), (1, 0), value=-1.)
        onward = F.pad(strength[:, 1:].masked_fill(~mask[:, 1:], -1.), (0, 1), value=-1.)
        active = mask & valid.any(-1) & (strength > .5) & (strength > prior) & (strength >= onward)
        grid = batch['levare_music_seconds']
        beats = batch['levare_music_beats']
        seconds = scores[..., CODE_COUNT + 1].clamp(0., math.log1p(30.)).expm1()
        right = torch.searchsorted(grid.masked_fill(~mask, float('inf')).contiguous(),
                                   (grid + seconds).contiguous()).minimum(mask.sum(1, keepdim=True) - 1)
        left = (right - 1).clamp_min(0)
        left_seconds = grid.gather(1, left)
        blend = ((grid + seconds - left_seconds) / (grid.gather(1, right) - left_seconds).clamp_min(1.e-6)).clamp(0, 1)
        ends = torch.lerp(beats.gather(1, left), beats.gather(1, right), blend)
        return dict(code=code, beats=beats, expires=ends, seconds=grid, strength=strength,
                    active=active & (ends > beats))

    def prepare_read(self, proposals, component_weights):
        shape = (*proposals['code'].shape, 3, -1)
        code = self.codes(proposals['code'])
        writing = self.write(code).tanh().reshape(shape)
        components = F.linear(self.choose_components(code).reshape(shape), component_weights.to(code.dtype)).tanh()
        return dict(proposals, writing=writing, components=components)

    def read(self, beats, proposals, field):
        valid = (proposals['active'][:, None] & (beats[..., None] >= proposals['beats'][:, None])
                 & (beats[..., None] < proposals['expires'][:, None]))
        weights = valid * proposals['strength'][:, None]
        index = weights.argmax(-1)
        weight = weights.gather(2, index[..., None])
        starts = proposals['beats'].gather(1, index)
        ends = proposals['expires'].gather(1, index)
        progress = ((beats - starts) / (ends - starts).clamp_min(1.e-6)).clamp(0, 1) * 2
        phase = progress.long().clamp_max(1)
        rows = torch.arange(len(beats), device=beats.device)[:, None]
        values = proposals[field]
        delta = torch.lerp(values[rows, index, phase], values[rows, index, phase + 1],
                           (progress - phase)[..., None].to(values.dtype))
        return weight.to(delta.dtype) * delta
