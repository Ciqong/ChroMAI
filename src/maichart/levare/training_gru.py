"""Replay the eager CUDA BF16 GRU kernels for frequently repeated training shapes.

The original GRU owns all parameters. Each replay copies the current inputs
and weights. No hidden state or learned representation survives across samples.
"""
import copy
import logging
import threading

import torch


class _FusedOrUnknownBackend(Exception):
    pass


def _native(gru, values, weights, cache_biases):
    # BF16 autocast reuses each cast bias throughout a native GRU. Preserve
    # that gradient accumulation order even while capturing without AMP's cache.
    params = dict(zip((name for name, _ in gru.named_parameters()), weights, strict=True))
    if cache_biases:
        params['bias_ih_l0'] = params['bias_ih_l0'].to(values.dtype)
        params['bias_hh_l0'] = params['bias_hh_l0'].to(values.dtype)
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        return torch.func.functional_call(gru, params, (values,))[0]


class _Recorded:
    def __init__(self, gru, inputs, cache_biases):
        self.module = copy.deepcopy(gru)
        self.cache_biases = cache_biases
        self.serial = 0
        self.lock = threading.Lock()
        # Private leaves avoid binding live parameter accumulators or their
        # original CUDA streams to a capture.
        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(torch.cuda.current_stream(inputs[0].device))
        with torch.cuda.device(inputs[0].device), torch.cuda.stream(stream), torch.enable_grad():
            self.forward_graph = torch.cuda.CUDAGraph()
            self.backward_graph = torch.cuda.CUDAGraph()
            self.inputs = tuple(x.detach().clone().requires_grad_() for x in inputs)
            x, *weights = self.inputs
            # Verify this backend's eager implementation. In particular, AMP
            # bias accumulation can differ between native and vendor GRUs.
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=cache_biases):
                reference = self.module(x)[0]
            # A vendor-fused training GRU already avoids per-position launches.
            # Only record the native step implementation this path accelerates.
            node = reference.grad_fn
            for _ in range(8):
                if node is None or not node.next_functions:
                    raise _FusedOrUnknownBackend
                if 'ThnnFusedGruCellBackward' in node.name():
                    break
                node = node.next_functions[0][0]
            else:
                raise _FusedOrUnknownBackend
            self.grad = torch.linspace(-1., 1., reference.numel(), device=x.device).reshape_as(reference).to(reference.dtype)
            expected = torch.autograd.grad(reference, (x, *self.module.parameters()), self.grad)
            warm = _native(self.module, x, weights, cache_biases)
            torch.autograd.grad(warm, self.inputs, self.grad)
            del warm
            stream.synchronize()
            with torch.cuda.graph(self.forward_graph, stream=stream):
                self.output = _native(self.module, x, weights, cache_biases)
            with torch.cuda.graph(self.backward_graph, stream=stream, pool=self.forward_graph.pool()):
                self.derivatives = torch.autograd.grad(self.output, self.inputs, self.grad)
            self.forward_graph.replay()
            self.backward_graph.replay()
            if not all(torch.equal(a, b) for a, b in zip(
                    (reference, *expected), (self.output, *self.derivatives), strict=True)):
                raise RuntimeError('GRU capture differs from the eager reference')
        torch.cuda.current_stream(inputs[0].device).wait_stream(stream)

    def run(self, inputs):
        for destination, value in zip(self.inputs, inputs, strict=True):
            destination.copy_(value)
        self.forward_graph.replay()
        self.serial += 1


class _UseRecorded(torch.autograd.Function):
    @staticmethod
    def forward(ctx, recording, *inputs):
        ctx.recording = recording
        ctx.save_for_backward(*inputs)
        with recording.lock:
            recording.run(inputs)
            ctx.serial = recording.serial
            # Another branch can run before this branch backpropagates.
            return recording.output.clone()

    @staticmethod
    def backward(ctx, grad):
        recording = ctx.recording
        inputs = ctx.saved_tensors
        if torch.is_grad_enabled():
            output = _native(recording.module, inputs[0], inputs[1:], recording.cache_biases)
            return (None, *torch.autograd.grad(output, inputs, grad, create_graph=True))
        with recording.lock:
            if ctx.serial != recording.serial:
                recording.run(inputs)
            recording.grad.copy_(grad)
            recording.backward_graph.replay()
            recording.serial += 1
            # Never lend static buffers to AdamW or to a gradient accumulator.
            return (None, *(derivative.clone() for derivative in recording.derivatives))


class TrainingGRU:
    def __init__(self):
        self.recording = None
        self.captures = 0
        self.key = None
        self.pending = None
        self.hits = 0
        self.unavailable = False
        self.owner = None

    def __getstate__(self):
        # Device graphs are runtime state, including when a model is deep-copied.
        return vars(type(self)())

    def __call__(self, gru, x):
        if (not x.is_cuda or x.dtype != torch.bfloat16 or x.size(1) < 16 or not torch.is_grad_enabled()
                or not gru.training or not x.requires_grad or not torch.is_autocast_enabled('cuda')
                or torch.get_autocast_dtype('cuda') != torch.bfloat16 or self.unavailable
                or gru._forward_hooks or gru._forward_pre_hooks or gru._backward_hooks or gru._backward_pre_hooks
                or torch.version.hip is not None or torch.are_deterministic_algorithms_enabled()
                or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
            return gru(x)[0]
        params = tuple(gru.parameters())
        if any(p.dtype != torch.float32 or not p.requires_grad for p in params):
            return gru(x)[0]
        caller = threading.get_ident()
        if self.owner is None:
            self.owner = caller
        elif self.owner != caller:
            return gru(x)[0]
        cache_biases = torch.is_autocast_cache_enabled()
        key = (x.device, torch.cuda.current_stream(x.device).cuda_stream, x.shape, x.stride(), cache_biases)
        if key != self.key:
            self.hits = self.hits + 1 if key == self.pending else 1
            self.pending = key
            if self.hits < 4:
                return gru(x)[0]
            # Retain a single hot shape. A pending backward holds its own reference.
            self.recording = None
            try:
                self.recording = _Recorded(gru, (x, *params), cache_biases)
            except _FusedOrUnknownBackend:
                self.unavailable = True
            except (RuntimeError, NotImplementedError) as exc:
                if not any(word in str(exc).lower() for word in ('capture', 'capturing', 'out of memory', 'not supported')):
                    raise
                self.unavailable = True
                logging.getLogger(__name__).warning('BF16 GRU capture unavailable, using eager GRU: %s', exc)
            if self.unavailable:
                return gru(x)[0]
            self.key = key
            self.captures += 1
        else:
            self.pending = None
            self.hits = 0
        return _UseRecorded.apply(self.recording, x, *params)
