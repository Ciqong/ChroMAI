from fractions import Fraction

import torch

from maichart.composer_v2.slide_route_learning import RouteSupervision, loss, resolve
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.composer_v2.train import _select_loss_positions
from maichart.event_timing import EventPoint


def test_real_routes_receive_opposite_gradients_and_only_on_scored_rows(compact):
    examples = ['1>2[8:1]', '1<2[8:1]', '1^3[8:1]', '1-3[8:1]', '1-5[8:1]', '1s5[8:1]']
    codec = StreamCodec.fit(examples)
    policy = RouteSupervision(codec)
    assert policy.ends['1','>'][codec.ids['P:2']]
    assert not policy.ends['1','<'][codec.ids['P:2']]
    assert not policy.ends['1','>'][codec.ids['P:1']]
    assert policy.ends['1','^'][codec.ids['P:3']]
    targets = codec.encode_points([EventPoint(Fraction(i), note) for i, note in enumerate(examples)])
    sequence = torch.tensor([codec.tgt_id, *targets])
    batch = dict(input_ids=sequence[:-1].repeat(2,1), labels=sequence[1:].repeat(2,1),
                 token_weights=torch.ones(2,len(targets)), sample_weight=torch.tensor([0.,1.]))
    batch['labels'][:,0] = -100
    if compact:
        _select_loss_positions(batch)
    policy.attach(batch)
    assert len(batch['route_mass']) == 11
    n = len(batch['loss_positions']) if compact else batch['labels'].numel()
    logits = torch.zeros(n,codec.vocab_size,requires_grad=True)
    loss(logits,batch).backward()
    for pos, options, target in zip(batch['route_positions'], batch['route_options'], batch['route_target']):
        assert (logits.grad[pos,options[target]] < 0).all()
        assert (logits.grad[pos,options[(options >= 0) & ~target]] > 0).all()
    assert resolve('auto',{},resume=False,phrase_only=False) == 'off'
    assert resolve('auto',{'slide_route_learning':'route_mix_v1'},resume=True,phrase_only=False)=='route_mix_v1'
    try:
        resolve('route_mix_v1',{},resume=True,phrase_only=False)
    except ValueError:
        pass
    else:
        raise AssertionError('Exact resume silently changed route supervision')

def test_chained_lines_and_shared_heads_have_continuation_targets():
    codec = StreamCodec.fit(['1-3[4:1]', '1-3-5[4:1]', '1-3[4:1]*>2[4:1]'])
    policy = RouteSupervision(codec)
    assert policy.after_endpoint['-'][codec.ids['S:-']]
    assert not policy.after_endpoint['-'][codec.ids['D:B']]
    assert policy.after_duration[codec.ids['S:*']]
    assert not policy.after_duration[codec.end_note_id]
    seq = torch.tensor([codec.tgt_id, *codec.encode_points([EventPoint(Fraction(1),'1-3[4:1]*>2[4:1]')])])
    batch = dict(input_ids=seq[None,:-1], labels=seq[None,1:], token_weights=torch.ones(1,len(seq)-1),
                 sample_weight=torch.ones(1))
    policy.attach(batch)
    at = seq.tolist().index(codec.ids['S:>'])
    row = batch['route_positions'].tolist().index(at)
    selected = batch['route_options'][row][batch['route_target'][row]].tolist()
    assert codec.ids['P:2'] in selected and codec.ids['P:3'] in selected
    assert codec.ids['P:1'] not in selected


if __name__ == '__main__':
    for compact in (True, False):
        test_real_routes_receive_opposite_gradients_and_only_on_scored_rows(compact)
    test_chained_lines_and_shared_heads_have_continuation_targets()
    print('PASS: weighted Slide route, travel distance, chain and branch choices')
