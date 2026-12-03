"""Optional grouped supervision on the route and reach of authored Slide segments."""
from functools import lru_cache

import numpy as np
import torch

from maichart.generation.muri.data import reference_data
from maichart.slides import SLIDE_PATTERN_CATALOG

POLICY = 'route_mix_v1'
SIMPLE = frozenset('-<>^')


def resolve(requested, parent, *, resume, phrase_only):
    previous = parent.get('slide_route_learning', 'off')
    policy = requested
    if policy == 'auto':
        policy = previous if resume else 'off'
    if resume and policy != previous:
        raise ValueError('更改星轨写法监督请使用微调')
    if phrase_only and policy != 'off':
        raise ValueError('星轨写法监督需要训练写谱部分，请选择全参数等微调范围')
    return policy


@lru_cache(maxsize=1)
def _near_routes():
    # A quarter turn spans two neighboring button intervals on the radius-240 ring.
    near = {}
    for key, route in reference_data()['slides'].items():
        if len(key) != 3 or key[1] not in SIMPLE:
            continue
        points = np.asarray([(p['x'], p['y']) for p in route['real_path_samples']])
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        near[key] = length <= np.pi * 240 / 2 + .01
    return near


def _start_pad(tokens, ids, position):
    # The latest endpoint starts a chained segment. A * branch restarts at the head.
    for at in range(position, -1, -1):
        token = tokens[ids[at]]
        if token.startswith('P:'):
            return token[2:]
        if token == 'S:*':
            while at >= 0 and tokens[ids[at]] != 'N:slide':
                at -= 1
            if at >= 0:
                return next((tokens[i][2:] for i in ids[at+1:position+1] if tokens[i].startswith('P:')), None)
            return None
        if token.startswith('N:') or token == '[END_NOTE]':
            break
    return None


class RouteSupervision:
    def __init__(self, codec):
        self.tokens = codec.tokens
        self.shapes = {codec.ids['S:'+shape]: shape for shape in SLIDE_PATTERN_CATALOG if 'S:'+shape in codec.ids}
        self.route_choices = {i: shape in SIMPLE for i, shape in self.shapes.items()}
        self.duration_end = codec.ids['[END_DURATION]']
        self.durations = {codec.ids[k] for k in ('D:B', 'D:R') if k in codec.ids}
        # A chain made from straight segments is a different decision from
        # repeatedly writing independent straight stars. Some vocabularies
        # only have single routes, so learn only available continuations.
        self.after_endpoint = {shape: {} for shape in self.shapes.values()}
        self.after_duration = {}
        for pattern in codec.templates:
            if pattern[0] != 'N:slide':
                continue
            for i, token in enumerate(pattern[:-1]):
                if token == '<duration>':
                    choices = self.after_duration
                    following = pattern[i+1]
                elif token.startswith('S:') and token[2:] in self.after_endpoint:
                    shape = token[2:]
                    choices = self.after_endpoint[shape]
                    stop = i + 1 + SLIDE_PATTERN_CATALOG[shape].path_arg_count
                    if stop >= len(pattern):
                        continue
                    following = pattern[stop]
                else:
                    continue
                if following == '<duration>':
                    choices.update(dict.fromkeys(self.durations, False))
                elif following == '[END_NOTE]':
                    choices[codec.end_note_id] = False
                elif following == 'S:*' or following.startswith('S:') and following[2:] in self.after_endpoint:
                    choices[codec.ids[following]] = True
        self.ends = {}
        for start in range(1, 9):
            for shape in SIMPLE:
                choices = {}
                for end in range(1, 9):
                    key = f'{start}{shape}{end}'
                    pad = codec.ids.get(f'P:{end}')
                    if pad is not None and key in _near_routes():
                        choices[pad] = _near_routes()[key]
                self.ends[str(start), shape] = choices

    def attach(self, batch):
        labels = batch['labels'].numpy()
        inputs = batch['input_ids'].numpy()
        weights = batch['token_weights'].numpy()
        samples = batch['sample_weight'].numpy()
        compact = batch.get('loss_positions')
        if compact is not None:
            compact = compact.numpy()
        positions, options, targets, masses = [], [], [], []

        def add(row, col, choices):
            label = labels[row, col]
            if label not in choices or len(set(choices.values())) != 2:
                return
            mass = weights[row, col] * samples[row]
            if mass <= 0:
                return
            pos = row * labels.shape[1] + col
            positions.append(pos if compact is None else int(np.searchsorted(compact, pos)))
            options.append(list(choices))
            targets.append([group == choices[label] for group in choices.values()])
            masses.append(mass)

        for row, col in zip(*np.nonzero(np.isin(labels, list(self.shapes)))):
            add(row, col, self.route_choices)
            shape = self.shapes[labels[row, col]]
            if shape in SIMPLE and col+1 < labels.shape[1]:
                start = _start_pad(self.tokens, inputs[row], col)
                add(row, col+1, self.ends.get((start, shape), {}))
            stop = col + 1 + SLIDE_PATTERN_CATALOG[shape].path_arg_count
            if stop < labels.shape[1]:
                add(row, stop, self.after_endpoint[shape])
                if labels[row, stop] in self.durations and len(set(self.after_duration.values())) == 2:
                    while stop < labels.shape[1] and labels[row, stop] != self.duration_end:
                        if labels[row, stop] == -100:
                            break
                        stop += 1
                    if stop + 1 < labels.shape[1] and labels[row, stop] == self.duration_end:
                        add(row, stop+1, self.after_duration)
        if not positions:
            return
        width = max(map(len, options))
        ids = np.full((len(options), width), -1, dtype=np.int64)
        mask = np.zeros_like(ids, dtype=bool)
        for i, (choices, target) in enumerate(zip(options, targets)):
            ids[i, :len(choices)] = choices
            mask[i, :len(target)] = target
        batch.update(route_positions=torch.tensor(positions), route_options=torch.from_numpy(ids),
                     route_target=torch.from_numpy(mask), route_mass=torch.tensor(masses))


def loss(logits, batch):
    ids = batch['route_options']
    selected = logits.reshape(-1, logits.size(-1))[batch['route_positions'][:, None], ids.clamp_min(0)]
    total = selected.masked_fill(ids < 0, -torch.inf).logsumexp(-1)
    correct = selected.masked_fill(~batch['route_target'], -torch.inf).logsumexp(-1)
    return ((total - correct) * batch['route_mass']).sum()
