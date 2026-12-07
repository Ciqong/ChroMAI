"""Training runtime policies with unchanged checkpoint weights and targets."""
import sys
from collections import deque
from typing import NamedTuple


class _BatchTiming(NamedTuple):
    forward: object
    backward: object
    end_backward: object
    update: object
    end_update: object
    wall: float
    data_wait: float
    samples: int
    input_slots: int
    audio_tiles: int
    edit: bool
    writer_pairs: int
    replay: str


class RecentCudaTiming:
    """Bounded per-epoch timings. Read events only at the trainer's normal log sync."""

    def __init__(self):
        self.rows = deque(maxlen=120)

    @staticmethod
    def mark():
        import torch
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def add(self, forward, backward, end_backward, update, end_update, *, wall, data_wait, samples,
            input_slots, audio_tiles, edit, pairs, replay):
        self.rows.append(_BatchTiming(forward, backward, end_backward, update, end_update,
                                      wall, data_wait, samples, input_slots, audio_tiles, edit, pairs, replay))

    def include_sync_wait(self, seconds):
        # The update can still be running when the host reaches the log.
        # Count its existing synchronization, excluding log I/O and validation.
        last = self.rows[-1]
        self.rows[-1] = last._replace(wall=last.wall + seconds)

    def summary(self):
        rows = self.rows
        count = len(rows)
        wall = sum(r.wall for r in rows)
        wait = sum(r.data_wait for r in rows)
        samples = sum(r.samples for r in rows)
        forward_ms = sum(r.forward.elapsed_time(r.backward) for r in rows)
        backward_ms = sum(r.backward.elapsed_time(r.end_backward) for r in rows)
        update_times = [r.update.elapsed_time(r.end_update) for r in rows if r.update is not None]
        updates = len(update_times)
        return dict(batches=count, update_attempts=updates, phase_measurement='cuda_stream_events',
                    wall_sec_per_batch=wall/count,
                    data_wait_sec_per_batch=wait/count, samples_per_sec=samples/max(wall, 1e-9),
                    padded_tokens_per_sample=sum(r.input_slots for r in rows)/samples,
                    audio_tiles_per_batch=sum(r.audio_tiles for r in rows)/count,
                    forward_ms_per_batch=forward_ms/count, backward_ms_per_batch=backward_ms/count,
                    optimizer_ms_per_attempt=sum(update_times)/updates if updates else None,
                    edit_batches=sum(r.edit for r in rows), writer_pair_batches=sum(r.writer_pairs > 0 for r in rows),
                    single_replay_batches=sum(r.replay == 'single_attention' for r in rows),
                    local_replay_batches=sum(r.replay == 'local_audio' for r in rows))


def auto_replay_mode(free_bytes, previous, *, width, token_slots, local_rows, allow_single):
    # Single attention replay retains more intermediates in the current
    # decoder block. The measured increase was 0.16–0.32 GiB at width 768.
    # Leave room for this batch's padded queries and encoded tile rows before
    # using the thresholds. Adjacent microbatches can differ substantially.
    headroom = free_bytes - width * (32 * token_slots + 24 * local_rows)
    if headroom < (2.75 if previous == 'local_audio' else 2) * 2**30:
        return 'local_audio'
    if allow_single and headroom >= (2 if previous == 'single_attention' else 3) * 2**30:
        return 'single_attention'
    return 'default'

POLICIES = ('auto', 'off', 'on', 'auxiliary')
PROJECTION_PACKING_CHOICES = ('off', 'on')


def checkpointing_scope(requested, device_type, total_bytes):
    if requested not in POLICIES:
        raise ValueError('Unknown activation checkpointing policy')
    # Windows can page CUDA allocations into shared system RAM before CUDA
    # reports OOM. Leave room for the desktop on smaller display GPUs.
    if requested == 'on':
        return 'all'
    if requested == 'auxiliary':
        return 'auxiliary'
    if (requested == 'auto' and device_type == 'cuda' and sys.platform == 'win32'
            and total_bytes is not None and total_bytes <= 16 * 2**30):
        return 'decoder'
    return 'off'


def configure(model, requested, device):
    import torch
    total = (torch.cuda.get_device_properties(device).total_memory
             if requested == 'auto' and device.type == 'cuda' and sys.platform == 'win32' else None)
    scope = checkpointing_scope(requested, device.type, total)
    enabled = scope != 'off'
    model.activation_checkpointing = enabled
    model.auto_replay_mode = 'default'
    # The automatic policy starts with decoder recomputation. The Levare
    # trainer adapts from there after it has observed an actual update.
    model.activation_checkpointing_scope = scope if enabled else ('decoder' if requested == 'auto' else 'all')
    return dict(requested=requested, enabled=enabled,scope=model.activation_checkpointing_scope,
                reason='windows_display_gpu_headroom' if requested == 'auto' and enabled else requested)


def configure_projection_packing(model, requested, device):
    from .model import Attention

    if requested not in PROJECTION_PACKING_CHOICES:
        raise ValueError('Unknown attention projection packing policy')
    enabled = requested == 'on'
    for module in model.modules():
        if isinstance(module, Attention):
            module.pack_projections = enabled
    return dict(requested=requested, enabled=enabled, device=device.type)


def configure_decoder_flash_attention(model, requested, device):
    import torch
    from .model import DecoderBlock

    if requested not in ('off', 'on'):
        raise ValueError('Unknown decoder FlashAttention policy')
    available = device.type == 'cuda' and torch.backends.cuda.is_flash_attention_available()
    enabled = requested == 'on' and available
    for layer in model.modules():
        if isinstance(layer, DecoderBlock):
            layer.flash_self_attention = enabled
    return dict(requested=requested, enabled=enabled, flash_compiled=available,
                scope='decoder_self_attention')


def cuda_stats(device):
    if device.type != 'cuda':
        return {}
    import torch
    free, total = torch.cuda.mem_get_info(device)
    return dict(gpu_allocated_bytes=torch.cuda.memory_allocated(device),
                gpu_reserved_bytes=torch.cuda.memory_reserved(device),
                gpu_free_bytes=free, gpu_total_bytes=total)
