"""Learn which acoustic landmarks support a particular writing idea."""
import torch
from torch import nn
from torch.nn import functional as F

from .data import ACTION_ROLES, HOLD, LIFT, MAX_CHANGES, SLIDE
from .sections import PROFILE, SectionIntent, anchor_profile


class ActionSelector(nn.Module):
    def __init__(self):
        super().__init__()
        # The planner state already heard the whole song. The two differences
        # describe how it approaches and leaves this acoustic landmark.
        self.sections = SectionIntent()
        self.read = nn.Sequential(nn.Linear(32 * 4 + 18 + len(PROFILE), 64), nn.GELU(), nn.Linear(64, len(ACTION_ROLES)))
        self.section_actions = nn.Linear(len(PROFILE), len(ACTION_ROLES), bias=False)
        nn.init.zeros_(self.section_actions.weight)
        self.occurrence = nn.Linear(64, len(ACTION_ROLES))
        self.sustain = nn.Linear(64, 2)
        self.uncommitted = nn.Parameter(torch.zeros(32))
        self.abstain_logit = nn.Parameter(torch.tensor(-2.))
        self.write_section = nn.Linear(len(PROFILE), 32, bias=False)
        nn.init.zeros_(self.write_section.weight)
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, states, batch):
        valid = batch['levare_music_mask']
        previous = torch.cat((states[:, :1], states[:, :-1]), 1)
        following = torch.cat((states[:, 1:], states[:, -1:]), 1)
        has_next = F.pad(valid[:, 1:], (0, 1))
        matches = batch['levare_music_repeat']
        past = matches < torch.arange(states.size(1), device=states.device)
        score = batch['levare_music_repeat_score']
        # A past musical counterpart is evidence for a possible reprise; the
        # same sound pointing forward has a different compositional meaning.
        counterpart = states.gather(1, matches[..., None].expand_as(states))
        profile = self.sections(states, batch)
        if 'section_density' in batch:
            profile = anchor_profile(profile, batch['section_density'])
        cues = torch.cat((states, states - previous, (following - states) * has_next[..., None],
                          (states - counterpart) * score[..., None],
                          batch['levare_music'][..., 96:], past[..., None], (score * past)[..., None], profile), -1)
        encoding = self.read[1](self.read[0](cues))
        local = self.read[2](encoding).float()
        occurrence = self.occurrence(encoding).float()
        section = batch['levare_music_section']
        dest = section[..., None].expand_as(local)
        count = local.new_zeros(section.shape).scatter_add(1, section, valid.float()).clamp_min(1)
        means = torch.zeros_like(local).scatter_add(1, dest, local * valid[..., None]) / count[..., None]
        whole = (profile * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None].clamp_min(1)
        # The broad preference has to pass through the learned passage
        # description. Individual landmarks can still depart from it.
        lift = local - means.gather(1, dest) + self.section_actions(profile - whole).float()
        return lift, occurrence, profile, F.softplus(self.sustain(encoding)).float()

    @staticmethod
    def release_beats(batch, index, codes, durations, beats, release_evidence):
        # Interpret the predicted duration on the recording clock. Interpolate
        # on the acoustic beat/second map (which includes tempo changes).
        time = batch['levare_music_seconds']
        beat_grid = batch['levare_music_beats']
        rows = torch.arange(len(time), device=time.device)[:, None]
        span = durations[rows, index, (codes == SLIDE).long()].clamp_max(12.).expm1()
        target = time.gather(1, index) + span
        length = batch['levare_music_mask'].sum(1, keepdim=True)
        edge = torch.searchsorted(time.masked_fill(~batch['levare_music_mask'], float('inf')).contiguous(),
                                  target.contiguous()).minimum(length - 1)
        left = (edge - 1).clamp_min(0)
        x = time.gather(1, left)
        fraction = ((target - x) / (time.gather(1, edge) - x).clamp_min(1.e-6)).clamp(0., 1.)
        end = torch.lerp(beat_grid.gather(1, left), beat_grid.gather(1, edge), fraction)
        # The length estimate gives a release somewhere to belong. Nearby
        # independently supported releases can refine it in either direction.
        anchors = torch.stack((left, edge), -1)
        stamps = time[rows[..., None], anchors]
        support = release_evidence[rows[..., None], anchors].clamp_min(0.)
        support = support * (stamps > time.gather(1, index)[..., None])
        support = support * (-(stamps - target[..., None]).abs() / span.clamp_min(1.e-6)[..., None]).exp()
        end = (end + (beat_grid[rows[..., None], anchors] * support).sum(-1)) / (1 + support.sum(-1))
        return torch.where((codes == HOLD) | (codes == SLIDE), end.maximum(beats), float('inf'))

    @staticmethod
    def loss(logits, occurrence, targets, observed, song_weight):
        # Case versus background: compare each kind of observed transition to
        # arbitrary approved positions in the SAME recording. A track-wide
        # constant carries no evidence for preferring one position to another.
        positive = targets * observed[..., None]
        mass = positive.sum(1)
        count = (positive > 0).sum(1)
        witness = (F.softplus(-logits) * positive).sum(1) / mass.clamp_min(1e-6)
        background = (F.softplus(logits) * observed[..., None]).sum(1) / observed.sum(1, keepdim=True).clamp_min(1)
        weight = song_weight[:, None] * mass / count.clamp_min(1).sqrt()
        contrast = ((witness + background) * weight).sum() / weight.sum().clamp_min(1e-6)
        coverage = song_weight[:, None] * observed
        actual = F.binary_cross_entropy_with_logits(occurrence, (targets > 0).float(), reduction='none').mean(-1)
        return contrast + (actual * coverage).sum() / coverage.sum().clamp_min(1e-6)


def choose_actions(evidence, clean_codes, ops, mask, roles):
    """Return one competitive proposal per address, then one shared budget."""
    # Unrestricted codes still have a route when the old planner predicts a
    # specific free interpretation. Grounded actions compete on learnt local
    # evidence. No category gets a minimum number of places.
    n = roles.size(0)
    probabilities = clean_codes.softmax(-1)
    open_prob = torch.cat((probabilities[..., :1], probabilities[..., n+1:]), -1).amax(-1)
    op_prob, fallback_op = ops.float().softmax(-1)[..., 1:3].max(-1)
    fallback = torch.logit((op_prob * open_prob[..., None]).clamp(1e-6, 1.-1e-6))
    subject_ids = torch.arange(ops.size(2), device=ops.device)
    candidates = evidence[:, :, None, :].masked_fill(subject_ids[:, None] != roles[:, 0], -1.e4)
    # Release is an exit of a proposed sustain; it cannot open an action
    # on an unoccupied hand. It has its own supervision and duration.
    candidates = candidates.masked_fill(roles[:, 1] == ACTION_ROLES[LIFT - 1][1], -1.e4)
    known, best = candidates.max(-1)
    use_grounded = known > fallback
    decided_op = torch.where(use_grounded, roles[best, 1], fallback_op)
    rank = torch.maximum(known, fallback).masked_fill(~mask[..., None], -1.e4)
    # Repeated support at neighboring landmarks is one proposal until it
    # rises again. A long stretch of one timbre cannot spend slots simply by
    # restating the same intention at adjacent frames.
    tag = torch.where(use_grounded, best, n + fallback_op)
    neighbours = (tag[:, 1:] == tag[:, :-1]) & mask[:, :-1, None] & mask[:, 1:, None]
    beaten_left = neighbours & (rank[:, :-1] >= rank[:, 1:])
    beaten_right = neighbours & (rank[:, 1:] > rank[:, :-1])
    peak = ~F.pad(beaten_left, (0, 0, 1, 0)) & ~F.pad(beaten_right, (0, 0, 0, 1))
    rank = rank.masked_fill(~peak, -1.e4).flatten(1)
    value, address = rank.topk(min(MAX_CHANGES, rank.size(1)))
    index, subject = address // ops.size(2), address % ops.size(2)
    row = torch.arange(len(mask), device=ops.device)[:, None]
    operation = decided_op[row, index, subject]
    legal = (roles[:, 0] == subject[..., None]) & (roles[:, 1] == operation[..., None])
    # Keep non-grounded codes distinct for sampling and the alternate reading.
    base = torch.logit((probabilities[row, index] * op_prob[row, index, subject, None]).clamp(1e-6, 1.-1e-6))
    scores = torch.cat((base[..., :1], evidence[row, index].masked_fill(~legal, -1.e4), base[..., n+1:]), -1)
    # Gumbel sampling now acts on relative positive support. An alternative
    # with no support here cannot become the instruction through noise alone.
    scores = scores.clamp_min(1.e-8).log().masked_fill(scores <= 0, -1.e4)
    return value.sigmoid(), index, subject, operation, scores
