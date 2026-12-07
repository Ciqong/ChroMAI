"""Replay a single FP32 decoder step with the same layers as eager inference."""
import json
import threading

import torch


class _StepGraph:
    """The graph owns scratch space. Every branch keeps its own authoritative KV."""

    def __init__(self, layers, x, condition, beats, audio, state, tile, capacity):
        self.layers = layers
        self.capacity = capacity
        self.tail_token = None
        self.tail_length = 0
        self.x = torch.empty_like(x)
        self.condition = torch.empty_like(condition)
        self.beats = torch.empty_like(beats)
        self.mask = torch.zeros(1, capacity, dtype=torch.bool, device=x.device)
        attn = layers[0].self_attention
        self.history = x.new_zeros((len(layers), 2, 1, attn.heads, capacity, attn.dim))
        self.audio = {'local': self.x}
        self.memories = []
        for i, (layer, live) in enumerate(zip(layers, state['layers'])):
            memory = dict(self_kv_storage=tuple(self.history[i].unbind(0)))
            local = layer.local_memory(audio, live)
            memory['local_kv'] = tuple(torch.empty_like(v[tile:tile+1]) for v in local)
            if layer.song_attention is not None:
                memory['song_kv'] = tuple(torch.empty_like(v) for v in layer.song_memory(audio, live))
            self.memories.append(memory)
        for name in ('local_mask', 'local_beats', 'song_mask', 'song_beats'):
            if name in audio:
                value = audio[name]
                self.audio[name] = torch.empty_like(value[tile:tile+1] if name.startswith('local') else value)
        self.local_source = self.song_source = None
        self.local_mask = self.local_clock = self.song_mask = self.song_clock = None
        self.tile = None
        self._inputs(x, condition, beats, audio, state, tile)
        self.mask[:, -1] = True
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward()
        torch.cuda.current_stream(x.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._forward()

    def _inputs(self, x, condition, beats, audio, state, tile):
        self.x.copy_(x)
        self.condition.copy_(condition)
        self.beats.copy_(beats)
        if (self.local_source is not audio['local'] or self.tile != tile
                or self.local_mask is not audio['local_mask'] or self.local_clock is not audio['local_beats']):
            for layer, fixed, live in zip(self.layers, self.memories, state['layers']):
                for dst, src in zip(fixed['local_kv'], layer.local_memory(audio, live)):
                    dst.copy_(src[tile:tile+1])
            for key in ('local_mask', 'local_beats'):
                self.audio[key].copy_(audio[key][tile:tile+1])
            self.local_source, self.tile = audio['local'], tile
            self.local_mask, self.local_clock = audio['local_mask'], audio['local_beats']
        if (self.song_source is not audio['song'] or self.song_clock is not audio.get('song_beats')
                or self.song_mask is not audio['song_mask']):
            for layer, fixed, live in zip(self.layers, self.memories, state['layers']):
                if layer.song_attention is not None:
                    for dst, src in zip(fixed['song_kv'], layer.song_memory(audio, live)):
                        dst.copy_(src)
            for key in ('song_mask', 'song_beats'):
                if key in self.audio:
                    self.audio[key].copy_(audio[key])
            self.song_source, self.song_clock = audio['song'], audio.get('song_beats')
            self.song_mask = audio['song_mask']

    def _forward(self):
        x = self.x
        for layer, fixed in zip(self.layers, self.memories):
            # The last slot is always the current token. True prefix positions,
            # including holes from masked reference views, are supplied at replay.
            state = dict(fixed, self_kv=tuple(v[..., :-1, :] for v in fixed['self_kv_storage']))
            x = layer(x, self.condition, self.mask, self.beats, self.audio, state=state, groups=0)
        return x

    def _live_storage(self, state, past):
        packed = state.get('packed_cuda_kv')
        first = state['layers'][0]
        if (packed is None or packed.size(-2) <= past
                or first['self_kv_storage'][0].data_ptr() != packed.data_ptr()):
            packed = torch.empty_like(self.history)
            for i, live in enumerate(state['layers']):
                buffers = tuple(packed[i].unbind(0))
                for buf, old in zip(buffers, live['self_kv']):
                    buf[..., :past, :].copy_(old)
                live['self_kv_storage'] = buffers
                live['self_kv'] = tuple(buf[..., :past, :] for buf in buffers)
            state['packed_cuda_kv'] = packed
        return packed

    def run(self, x, condition, beats, mask, audio, state, tile):
        past = state['length']
        self._inputs(x, condition, beats, audio, state, tile)
        packed = self._live_storage(state, past)
        # A straight continuation already has all but the last token in scratch.
        # On a branch change, prefill or rewind the branch storage is authoritative.
        continuing = (self.tail_token is not None and self.tail_token is state.get('cuda_graph_tail')
                      and self.tail_length == past)
        begin = past - 1 if continuing else 0
        self.history[..., begin:past, :].copy_(packed[..., begin:past, :])
        self.mask.zero_()
        self.mask[:, :past].copy_(mask[:, :past])
        self.mask[:, -1:].copy_(mask[:, -1:])
        self.graph.replay()
        packed[..., past:past+1, :].copy_(self.history[..., -1:, :])
        self.tail_token = state['cuda_graph_tail'] = object()
        self.tail_length = past + 1
        for live in state['layers']:
            live['self_kv'] = tuple(buf[..., :past+1, :] for buf in live['self_kv_storage'])
        return self.output


class _HistoryGraph:
    """Replay one causal feature step. Only the previous row is an input.

    Scratch holds two rows for the captured code. The full per-branch history
    remains authoritative across speculative drafts, context refresh and rewind.
    """
    def __init__(self, function, inputs, state, start):
        self.inputs = tuple(torch.empty_like(value) for value in inputs)
        self.position = torch.empty(1, dtype=torch.long, device=inputs[0].device)
        self.rows = {name: value.new_empty((1, 2, *value.shape[2:])) for name, value in state.items()}
        self._load(inputs, state, start)
        stream = torch.cuda.Stream(device=inputs[0].device)
        current = torch.cuda.current_stream(inputs[0].device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            # Eager execution uses the actual branch and absolute position. It
            # may fill the next unused slot, just as the decoder validation does.
            reference = dict(state)
            expected = function(inputs, reference, start)
            expected_rows = [reference[key][:, start:start+1].clone() for key in self.rows]
            function(self.inputs, self.rows, 1, self.position)
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = function(self.inputs, self.rows, 1, self.position)
        self.graph.replay()

        def tensors(value):
            return (value,) if isinstance(value, torch.Tensor) else tuple(value)
        actual = (*tensors(self.output), *(pair[:, 1:2] for pair in self.rows.values()))
        expected = (*tensors(expected), *expected_rows)
        if not all(torch.allclose(a, b, rtol=2e-5, atol=2e-5) if a.is_floating_point()
                   else torch.equal(a, b) for a, b in zip(actual, expected)):
            raise ValueError('CUDA feature graph differs from the eager output or causal history')

    def _load(self, inputs, state, start):
        for dst, src in zip(self.inputs, inputs):
            dst.copy_(src)
        self.position.fill_(start + 1)
        for name, pair in self.rows.items():
            pair[:, :1].copy_(state[name][:, start-1:start])

    def run(self, inputs, state, start):
        from .spatial_history import DiskSpatialHistory
        self._load(inputs, state, start)
        self.graph.replay()
        for name, pair in self.rows.items():
            DiskSpatialHistory._remember(state, name, pair[:, 1:2], start)
        return self.output


class CudaDecoderRuntime:
    # A replay per token is bound by GPU kernel latency, while an eager query
    # costs about the same at any length. Past about 8 tokens eager is faster.
    max_chunk_tokens = 8

    def __init__(self, layers):
        self.layers = layers
        self.reset()

    def reset(self):
        self.graph = self.shape = None
        self.owner_thread = threading.get_ident()
        self.stream = None
        self.failed = False
        self.histories = {}
        self.report = dict(requested='auto', selected='torch', precision='fp32',
                           scope='single_token_decoder_layers', captures=0, replayed_steps=0)

    def history_step(self, module, inputs, state, start):
        if (self.failed or not state or not start or threading.get_ident() != self.owner_thread
                or torch.is_autocast_enabled('cuda') or self.stream != torch.cuda.current_stream(inputs[0].device)):
            return None
        try:
            if module not in self.histories:
                self.histories[module] = _HistoryGraph(module.history_step, inputs, state, start)
            graph = self.histories[module]
            return graph.run(inputs, state, start) if graph is not None else None
        except (RuntimeError, ValueError) as exc:
            self.histories[module] = None
            self.report.setdefault('history_fallbacks', {})[type(module).__name__] = str(exc)
            return None

    def _token_steps(self, x, condition, beats, mask, audio, state, tiles):
        """Run a short causal query through the single-token graph, one token at a time."""
        start = state['length']
        if (self.failed or not start or x.size(0) != 1 or len(tiles) != x.size(1)
                or min(tiles) < 0 or mask.size(1) != start + len(tiles)):
            return None
        out = torch.empty_like(x)
        try:
            for i, tile in enumerate(tiles):
                state['length'] = start + i
                y = self.step(x[:, i:i+1], condition, beats[:, i:i+1], mask[:, :start+i+1], audio, state, tile)
                if y is None:
                    # Discard this query's graph appends; the eager path rewrites them from start.
                    for live in state['layers']:
                        if 'self_kv' in live:
                            live['self_kv'] = tuple(v[..., :start, :] for v in live['self_kv'])
                    state.pop('cuda_graph_tail', None)
                    return None
                out[:, i:i+1].copy_(y)
        finally:
            state['length'] = start
        self.report['token_step_queries'] = self.report.get('token_step_queries', 0) + 1
        return out

    def step(self, x, condition, beats, mask, audio, state, groups):
        if isinstance(groups, list):
            return self._token_steps(x, condition, beats, mask, audio, state, groups)
        if (self.failed or threading.get_ident() != self.owner_thread
                or not isinstance(groups, int) or x.shape[:2] != (1, 1)
                or not x.is_cuda or x.dtype != torch.float32 or torch.is_autocast_enabled('cuda')
                or not state['length'] or 'self_kv' not in state['layers'][0]):
            return None
        # Static graph IO belongs to one stream. Independent callers can read
        # the same model eagerly using their own decoder state.
        stream = torch.cuda.current_stream(x.device)
        if self.stream is None:
            self.stream = stream
        elif self.stream != stream:
            return None
        length = mask.size(1)
        shape = (x.device, audio['local_mask'].size(1), audio['song_mask'].size(1))
        build = self.graph is None or self.shape != shape or self.graph.capacity < length
        try:
            if build:
                bucket = max(128, 1 << (length-1).bit_length())
                capacity = max(length, min(bucket, self.layers[0].cache_capacity))
                self.graph = None
                with torch.cuda.device(x.device):
                    graph = _StepGraph(self.layers, x, condition, beats, audio, state, groups, capacity)
                # Check the first real query of each shape before enabling replay.
                ref = x
                ref_kv = []
                for layer, live in zip(self.layers, state['layers']):
                    trial = dict(live)
                    ref = layer(ref, condition, mask, beats, audio, state=trial, groups=groups)
                    ref_kv.extend(v[..., -1, :] for v in trial['self_kv'])
                ref_kv = torch.stack(ref_kv).reshape_as(graph.history[..., -1, :])
                self.graph, self.shape = graph, shape
            result = self.graph.run(x, condition, beats, mask, audio, state, groups)
            if build:
                if not (torch.allclose(result, ref, rtol=2e-5, atol=2e-5)
                        and torch.allclose(self.graph.history[..., -1, :], ref_kv, rtol=2e-5, atol=2e-5)):
                    raise ValueError('CUDA graph output differs from the eager decoder')
                self.report['captures'] += 1
                self.report['selected'] = 'cuda_graph'
                if self.report['captures'] == 1:
                    print('composer_v2_acceleration ' + json.dumps(self.report), flush=True)
        except (RuntimeError, ValueError) as exc:
            # Prefix storage may contain a trial append. Eager replay starts at
            # the original live length and rewrites every layer's next slot.
            for live in state['layers']:
                if 'self_kv' in live:
                    live['self_kv'] = tuple(v[..., :state['length'], :] for v in live['self_kv'])
            self.graph, self.failed = None, True
            self.report.update(selected='torch', fallback=str(exc))
            print('composer_v2_acceleration ' + json.dumps(self.report), flush=True)
            return None
        self.report['replayed_steps'] += 1
        return result
