"""Check BF16 GRU replay against eager PyTorch, including overlapping drafts."""
import copy
import torch

from maichart.levare.training_gru import TrainingGRU


def check(device, cache_enabled):
    torch.manual_seed(43)
    original = torch.nn.GRU(32, 32, batch_first=True).to(device)
    current = copy.deepcopy(original)
    runtime = TrainingGRU()
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32

    def input_tensor():
        return torch.randn(2, 87, 32, dtype=dtype, device=device, requires_grad=True)

    def assert_equal(a, b):
        torch.testing.assert_close(a, b, rtol=0., atol=0.)

    for update in range(5):
        # One backwards traversal consumes two calls on the same shape in
        # reverse order. Accumulate two such batches before stepping.
        for _ in range(2):
            inputs = (input_tensor(), input_tensor())
            clones = tuple(x.detach().clone().requires_grad_() for x in inputs)
            golden, observed = [], []
            for x, clone in zip(inputs, clones, strict=True):
                with torch.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=device.type == 'cuda', cache_enabled=cache_enabled):
                    golden.append(original(x)[0])
                    observed.append(runtime(current, clone))
            for a, b in zip(golden, observed, strict=True):
                assert_equal(a, b)
            scale = torch.linspace(-1, 1, inputs[0].numel(), device=device).reshape_as(inputs[0])
            loss = sum((out * scale).sum() for out in golden)
            replay_loss = sum((out * scale).sum() for out in observed)
            loss.backward()
            replay_loss.backward()
            for a, b in zip(inputs, clones, strict=True):
                assert_equal(a.grad, b.grad)
            for a, b in zip(original.parameters(), current.parameters(), strict=True):
                # The two pending branches and the previous microbatch can
                # reach AccumulateGrad in different FP32 addition orders.
                torch.testing.assert_close(a.grad, b.grad, rtol=2.e-6, atol=2.e-5)
        with torch.no_grad():
            for a, b in zip(original.parameters(), current.parameters(), strict=True):
                a.add_(a.grad, alpha=-1.e-4)
                b.add_(b.grad, alpha=-1.e-4)
                assert_equal(a, b)
                a.grad = b.grad = None
    print(f'{device.type}, AMP cache {cache_enabled}, captured {runtime.recording is not None}, '
          'matched outputs, input gradients, parameter gradients and five updates')
    return runtime.recording is not None


if __name__ == '__main__':
    torch.set_num_threads(1)
    check(torch.device('cpu'), False)
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        for enabled in (True, False):
            check(torch.device('cuda'), enabled)
