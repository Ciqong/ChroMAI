"""Acoustic change points and observable chart phrasing on the same timeline."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def acoustic_sections(mel):
    # A sustained change of mean timbre/energy must explain more variation
    # than adding another boundary costs. Flat recordings stay a single span.
    n = len(mel)
    section = np.zeros(n, dtype=np.int64)
    bands = np.asarray(mel[:, :96], dtype=np.float64).reshape(n, 8, 12).mean(-1)
    x = np.column_stack((bands, bands.mean(1), np.log1p(np.maximum(mel[:, 96], 0.))))
    x = (x - x.mean(0)) / np.maximum(x.std(0), .1)
    sums = np.vstack((np.zeros(x.shape[1]), x.cumsum(0)))
    penalty = max(1., x.var(0).sum() * np.log1p(n))
    pending = [(0, n)]
    while pending:
        lo, hi = pending.pop()
        cut = np.arange(lo + 3, hi - 2)
        if not len(cut):
            continue
        left, right = (cut - lo)[:, None], (hi - cut)[:, None]
        delta = (sums[cut] - sums[lo]) / left - (sums[hi] - sums[cut]) / right
        gain = (left * right / (hi - lo)).ravel() * np.square(delta).sum(1)
        j = gain.argmax()
        if gain[j] > penalty:
            pivot = int(cut[j])
            section[pivot] = 1
            pending.extend(((lo, pivot), (pivot, hi)))
    return section.cumsum()


PROFILE = ('events', 'sustained_heads', 'chords', 'sweep_starts', 'turns')


def _section_means(values, widths, batch):
    """Integrate each channel over the actual acoustic section boundaries."""
    grid = batch['levare_music_seconds']
    valid = batch['levare_music_mask']
    ids = batch['levare_music_section']
    duration = widths.sum(1, keepdim=True)
    time = torch.where(valid, grid.clamp_min(0).minimum(duration), duration)
    time = torch.cat((torch.zeros_like(time[:, :1]), time[:, 1:], duration), 1)
    step = widths.amax(1, keepdim=True).clamp_min(1.)
    cell = (time/step).long().clamp_max(values.size(1)-1)
    cells = cell[..., None].expand(-1, -1, values.size(-1))
    integral = F.pad((values * widths[..., None]).cumsum(1), (0, 0, 1, 0))
    mass = integral.gather(1, cells) + (time - cell * step)[..., None] * values.gather(1, cells)
    groups = ids[..., None].expand(-1, -1, values.size(-1))
    counts = mass.new_zeros(groups.shape).scatter_add(1, groups, mass.diff(dim=1))
    seconds = torch.zeros_like(grid).scatter_add(1, ids, time.diff(dim=1))
    return (counts / seconds.clamp_min(1e-6)[..., None]).gather(1, groups)


def section_event_density(rates, widths, batch):
    return _section_means(rates[..., None], widths, batch)[..., 0].clamp_min(0).log1p()


def edited_section_density(automatic, edited, widths, batch, direct):
    if direct == 1.:
        return section_event_density(edited, widths, batch)
    delta = edited.log1p() - automatic.log1p()
    values = torch.stack((automatic, edited, delta, delta.square()), dim=-1)
    base, target, mean, square_mean = _section_means(values, widths, batch).unbind(-1)
    # The fraction of edit energy explained by one constant change across the
    # section. Uniform edits pass through; local or opposing edits stay mainly
    # with the writer instead of recasting the whole musical passage.
    shared = (mean.square() / square_mean.clamp_min(1.e-12)).clamp(0., 1.)
    return torch.lerp(base.clamp_min(0).log1p(), target.clamp_min(0).log1p(), shared + direct * (1. - shared))


def anchor_profile(profile, density):
    # All four action fields count a subset of the onset groups.
    return torch.cat((density[..., None], profile[..., 1:].minimum(density[..., None])), -1)


class SectionIntent(nn.Module):
    def __init__(self):
        super().__init__()
        self.profile = nn.Sequential(nn.Linear(32 * 4, 48), nn.GELU(), nn.Linear(48, len(PROFILE)), nn.Softplus())

    def forward(self, states, batch):
        ids = batch['levare_music_section']
        valid = batch['levare_music_mask']
        # A fixed storage capacity avoids a device-to-host sync. Valid section
        # IDs are contiguous even when the last song in a batch is padded.
        counts = states.new_zeros(states.shape[:2]).scatter_add(1, ids, valid.to(states.dtype))
        total = states.new_zeros(states.shape).scatter_add(1, ids[..., None].expand_as(states), states * valid[..., None])
        mean = total / counts.clamp_min(1)[..., None]
        whole = total.sum(1, keepdim=True) / counts.sum(1)[:, None, None].clamp_min(1)
        prev = torch.cat((mean[:, :1], mean[:, :-1]), 1)
        after = torch.cat((mean[:, 1:], mean[:, -1:]), 1)
        has_next = F.pad(counts[:, 1:] > 0, (0, 1))
        profile = self.profile(torch.cat((mean, mean - whole, mean - prev, (after - mean)*has_next[..., None]), -1))
        return profile.gather(1, ids[..., None].expand(-1, -1, len(PROFILE)))

    @staticmethod
    def loss(predicted, batch, weight):
        target = batch['levare_section_target']
        # One vote per section, independently of its length. Match change
        # between successive sections only if both have observed chart time.
        begin = batch['levare_music_mask'] & F.pad(batch['levare_music_section'][:, 1:] !=
                                                    batch['levare_music_section'][:, :-1], (1, 0), value=True)
        known = batch['levare_section_observed']
        absolute = F.smooth_l1_loss(predicted.float(), target, reduction='none').mean(-1)
        mass = begin * known * weight[:, None]
        boundary = begin[:, 1:] & known[:, 1:] & known[:, :-1]
        difference = F.smooth_l1_loss(predicted[:, 1:].float() - predicted[:, :-1].float(),
                                       target[:, 1:] - target[:, :-1], reduction='none').mean(-1)
        relative = boundary * weight[:, None]
        return (absolute * mass).sum()/mass.sum().clamp_min(1.) + (difference * relative).sum()/relative.sum().clamp_min(1.)
