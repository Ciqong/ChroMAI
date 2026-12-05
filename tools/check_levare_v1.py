"""Check Levare full-song conditioning, branch isolation and real writer logits on CPU."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import wave

import numpy as np
import torch

from maichart.composer_v2.model import ComposerV2Config, build_model
from maichart.composer_v2.stream_data import collate_stream
from maichart.levare import cache as levare_cache
from maichart.levare.data import ACTION_ROLES, LevareDataset, _select_changes
from maichart.levare.sections import acoustic_sections
from maichart.levare.selection import choose_actions


def check_derived_cache(root):
    expected = np.arange(4)
    args = (root, 'evidence', {'song': 'sample'})

    def valid(arrays):
        return np.array_equal(arrays.get('indices'), expected)

    def build():
        return {'indices': expected}

    def rebuild_unexpectedly():
        raise AssertionError('a valid cache hit must skip the builder')

    result = levare_cache.read_or_build(*args, build, valid)
    assert valid(result)
    destination, = root.rglob('*.npz')
    assert valid(levare_cache.read_or_build(*args, rebuild_unexpectedly, valid))
    destination.unlink()

    def build_while_another_writer_finishes():
        np.savez(destination, indices=expected)
        return build()

    denied = PermissionError('destination is open in another process')
    denied.winerror = 5
    with patch.object(levare_cache.os, 'replace', side_effect=denied):
        result = levare_cache.read_or_build(*args, build_while_another_writer_finishes, valid)
    assert valid(result)
    assert valid(levare_cache.read_or_build(*args, rebuild_unexpectedly, valid))
    assert not list(root.rglob('*.tmp'))

    destination.unlink()
    replace = levare_cache.os.replace
    attempts = 0

    def temporarily_locked(source, target):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise denied
        replace(source, target)

    with patch.object(levare_cache.os, 'replace', side_effect=temporarily_locked):
        assert valid(levare_cache.read_or_build(*args, build, valid))
    assert attempts == 2
    assert valid(levare_cache.read_or_build(*args, rebuild_unexpectedly, valid))
    assert not list(root.rglob('*.tmp'))

    np.savez(destination, indices=np.array([-1]))
    with patch.object(levare_cache.os, 'replace', side_effect=denied):
        try:
            levare_cache.read_or_build(*args, build, valid)
        except PermissionError as error:
            assert error.winerror == 5
        else:
            raise AssertionError('publication failed with no valid cache')
    assert not list(root.rglob('*.tmp'))


def check_curve_edits(song):
    from copy import copy
    from maichart.composer_v2.data import _beats_at_seconds
    from maichart.composer_v2 import intensity
    from maichart.levare.sections import edited_section_density

    rates = torch.tensor([[[.1234567, .3456789], [6., 1.25], [4., .375], [2., .75]]])
    context = rates.log1p()
    profile = intensity.serialize(rates[0], song, intensity.ENHANCED)
    neutral = intensity.CurveEdit(profile, song, intensity.ENHANCED, 1., 'original')
    assert torch.equal(neutral.resolve(rates, context), context)
    assert torch.equal(neutral.section_events, rates[..., 0])

    requested = {**profile, 'points': [dict(time_sec=.75, event_rate=0., object_rate=0.),
                                       dict(time_sec=2.25, event_rate=1000., object_rate=1001.)]}
    clocks = _beats_at_seconds(song.clock, np.array([.75, 1.25, 2.25]))
    module = intensity.IntensityContext(6).eval()
    with torch.no_grad():
        module.projection.weight.copy_(torch.eye(6))
        original = copy(song)
        original.intensity_input_profile = requested
        legacy_batch = {k: v[None] for k, v in intensity.query_indices(original, clocks, intensity.ENHANCED).items()}
        previous = module(context, {**legacy_batch, 'intensity_strength': 1.}, start=0)
        for strength in (.5, 1., 1.5, 2.):
            view = copy(song)
            edit = view.curve_edit = intensity.CurveEdit(requested, view, intensity.ENHANCED, strength, 'edit')
            hints = edit.resolve(rates, context)
            batch = {k: v[None] for k, v in intensity.query_indices(view, clocks, intensity.ENHANCED).items()}
            result = module(hints, {**batch, 'intensity_strength': edit.direct}, start=0)
            actual = result[0, :, 0].expm1()
            reported = {p['time_sec']:p['event_rate'] for p in edit.profile['points']}
            torch.testing.assert_close(actual[[0, 2]], torch.tensor([reported[.75], reported[2.25]]))
            if strength <= 1.:
                assert 0 < reported[.75] < 1 and 4 < reported[2.25] < 12
            if strength == 2.:
                torch.testing.assert_close(result, previous, rtol=0., atol=0.)

    bounds = dict(levare_music_seconds=torch.tensor([[0., 1., 2., 3.]]),
                  levare_music_section=torch.zeros(1, 4, dtype=torch.long),
                  levare_music_mask=torch.ones(1, 4, dtype=torch.bool))
    base = torch.full((1, 4), 5.)
    widths = torch.ones_like(base)
    mixed = torch.tensor([[2., 11., 2., 11.]])  # Equal and opposite edits in log(1 + rate).
    torch.testing.assert_close(edited_section_density(base, mixed, widths, bounds, 0.).expm1(), base)
    torch.testing.assert_close(edited_section_density(base, mixed, widths, bounds, 1.).expm1(), mixed.mean().expand_as(base))
    uniform = torch.full_like(base, 8.)
    torch.testing.assert_close(edited_section_density(base, uniform, widths, bounds, 0.).expm1(), uniform)


def check(root):
    from maichart.composer_v2.defaults import resolve_musical_context
    check_derived_cache(root / 'derived_cache_test')
    assert resolve_musical_context('auto', 0., sequence_policy='continuous_events_v1',
                                   parent_contract={}, resume=True, family='levare_v1') == ('off', 0.)
    sample_rate = 24000
    t = np.arange(4 * sample_rate) / sample_rate
    audio = root / 'sample.wav'
    with wave.open(str(audio), 'wb') as out:
        out.setparams((1, 2, sample_rate, 0, 'NONE', 'PCM'))
        out.writeframes((6000 * np.sin(2*np.pi*220*t + 4*t*t)).astype('<i2').tobytes())
    chart = root / 'maidata.txt'
    chart.write_text('&first=.1\n&lv_5=13\n&inote_5=(120){8}1h[4:2],2,3,4,5,6,7,8,E\n', encoding='utf-8')
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps({'songs': [{'maidata_path': str(chart), 'audio_path': str(audio),
        'difficulties': [{'index': 5, 'level': '13'}]}]}), encoding='utf-8')
    dataset = LevareDataset(manifest, cache_dir=root/'cache', audio_backend='native', max_tokens=128, landmark_actions=True,
                            onset_readout_policy='phase_audio_v1')
    song = dataset.songs[0]
    check_curve_edits(song)
    for end in range(len(song.points) + 1):
        assert dataset.history_boundary(song.points, end, song.history_token_offsets) == dataset.history_boundary(song.points, end)
    item = dataset.build_stream(song, [], Fraction(0))
    batch = collate_stream([item])
    config = ComposerV2Config(d_model=32, nhead=4, layers=2, dim_feedforward=64,
                              audio_layers=1, song_layers=1, dropout=0., audio_backend='native',
                              sequence_policy='continuous_events_v1', family='levare_v1', levare_action_grounding=True,
                              max_tokens=128, condition_policy='radar_style_v1', onset_readout_policy='phase_audio_v1')
    model = build_model(config, dataset.codec).eval()
    # Isolate the intervention from uncertainty in an untrained proposal head.
    with torch.no_grad():
        model.levare_operations.bias.reshape(4, 4)[:, 1].add_(4.)
        cache = model.encode_audio(batch)
        baseline = model.decode(batch, cache, incremental=False)
        # Probe a single visible instruction at the current cursor, regardless
        # of which of the randomly initialized acoustic slots ranked first.
        plan = cache['levare_plan']
        plan['active'] = torch.zeros_like(plan['active'])
        plan['active'][:, 0] = True
        plan['beats'] = plan['beats'].clone()
        plan['beats'][:, 0] = 0.
        plan['expires'] = torch.full_like(plan['expires'], float('inf'))
        original = model.decode(batch, cache, incremental=False)
        assert torch.isfinite(original).all()
        keep = model.replace_idea(cache, 0, int(cache['levare_plan']['code'][0, 0]))
        torch.testing.assert_close(model.decode(batch, keep, incremental=False), original)
        changed = model.replace_idea(cache, 0, (int(cache['levare_plan']['code'][0, 0]) % 63) + 1)
        difference = (model.decode(batch, changed, incremental=False) - original).abs().max().item()
        assert difference > 1.e-7
        torch.testing.assert_close(model.decode(batch, cache, incremental=False), original)
        alternate_audio = dict(batch)
        alternate_audio['levare_music'] = batch['levare_music'].clone()
        alternate_audio['levare_music'][:, batch['levare_music'].size(1)//2:, :32] += 2.
        future_difference = (model(alternate_audio)['logits'] - baseline).abs().max().item()
        assert future_difference > 1.e-7
        assert torch.isfinite(model.review_draft(song.points, song)['context']).all()
        # Nonzero onset scores expose stale compact indices from the main loss.
        training = collate_stream([dataset[0], dataset[0]])
        edit_audio = model.encode_audio(training)
        # A validation chart carries teacher labels for scoring. Mutating
        # every label must leave the real writing distribution identical.
        altered = dict(training, levare_plan_actions=torch.zeros_like(training['levare_plan_actions']))
        torch.testing.assert_close(model.decode(altered, model.encode_audio(altered), incremental=False),
                                   model.decode(training, edit_audio, incremental=False), rtol=0, atol=0)
        edit_audio['onset_scores'] = torch.randn_like(edit_audio['onset_scores'])
        width = training['input_ids'].size(1)
        indices = torch.tensor([next(r * width + p for r, p, _ in training['phase_queries_cpu'] if r == row)
                                for row in (0, 1)])
        context = dict(beats=torch.zeros(2, 1), mask=torch.ones(2, 1, dtype=torch.bool),
                       context=torch.randn(2, 1, config.d_model))
        full = model.decode(dict(training, levare_review=context), edit_audio, incremental=False)
        editor, cache = model._edit_prefix(training, edit_audio, indices, context)
        assert editor['input_ids'].size(1) < width
        torch.testing.assert_close(model.decode(editor, cache, incremental=False),
                                   full.flatten(0, 1)[indices], rtol=1.e-4, atol=1.e-5)
    # Chords used to win every temporal bucket, including those containing
    # the only witnessed sweep or reprise. Preserve all feasible action types.
    common = [(i, 2, 0, None, i, .7, 8) for i in range(150)]
    scarce = [(50 + a, subject, op, None, 50 + a, .35, a)
              for a, (subject, op) in enumerate(ACTION_ROLES[:4], 1)]
    subset = _select_changes(common + scarce, 32)
    assert len(subset) == len({entry[:2] for entry in subset}) == 32
    assert {entry[-1] for entry in subset} == {1, 2, 3, 4, 8}
    model.train()
    example = dataset[0]['levare_writer_pair']
    assert example is not None
    training['levare_writer_pairs'] = [(0, *example)]
    output = model(training)
    assert torch.isfinite(output['levare_writer_pair_loss'])
    (output['levare_plan_loss'] + output['levare_writer_pair_loss']).backward()
    for parameter in (model.levare_codes.weight, model.levare_code_scores.weight, model.levare_local_action.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    # All replay policies must train the same writer and audio weights, also
    # when the edit and independent-code exercises share this batch.
    from maichart.composer_v2.training_memory import configure
    gradients = {}
    for mode in ('off', 'auxiliary', 'local_audio', 'single_attention'):
        if mode in ('local_audio', 'single_attention'):
            # Exercise the automatic modes on a CPU-only development machine.
            configure(model, 'on', torch.device('cpu'))
            model.activation_checkpointing_scope = 'decoder'
            model.auto_replay_mode = mode
        else:
            configure(model, mode, torch.device('cpu'))
        model.zero_grad(set_to_none=True)
        torch.manual_seed(127)
        result = model(training)
        total, _ = model.loss(result, training)
        total.backward()
        current = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        if mode == 'off':
            expected = total.detach()
            gradients = {k: g.clone() for k, g in current.items()}
        else:
            torch.testing.assert_close(total.detach(), expected)
            assert current.keys() == gradients.keys()
            for name, grad in current.items():
                torch.testing.assert_close(grad, gradients[name], rtol=2.e-5, atol=2.e-6, msg=name)
    sound = np.ones((96, 98))
    assert not acoustic_sections(sound).any()
    sound[43:, :48] += 3.
    assert np.flatnonzero(np.diff(acoustic_sections(sound))).tolist() == [42]
    roles = torch.tensor(ACTION_ROLES)
    evidence = torch.zeros(1, 48, 8)
    codes = torch.zeros(1, 48, 64)
    ops = torch.zeros(1, 48, 4, 4)
    mask = torch.ones(1, 48, dtype=torch.bool)
    assert not (choose_actions(evidence, codes, ops, mask, roles)[0] > .5).any()
    evidence[:, 5:20, 0] = .8
    evidence[:, 33, 0] = 1.
    strength, indices, _, _, logits = choose_actions(evidence, codes, ops, mask, roles)
    assert indices[strength > .5].tolist() == [33, 5]
    assert logits.argmax(-1)[strength > .5].tolist() == [1, 1]
    evidence.zero_()
    evidence[:, :, 2] = 4.
    assert not (choose_actions(evidence, codes, ops, mask, roles)[0] > .5).any()
    from maichart.levare.selection import ActionSelector
    timeline = dict(levare_music_mask=torch.ones(1, 3, dtype=torch.bool),
                    levare_music_seconds=torch.tensor([[0., 1., 2.]]), levare_music_beats=torch.tensor([[0., 2., 5.]]))
    ends = ActionSelector.release_beats(timeline, torch.tensor([[1, 0]]), torch.tensor([[5, 1]]),
                                      torch.full((1, 3, 2), np.log1p(.5)), torch.tensor([[2., 0.]]),
                                      torch.zeros(1, 3))
    assert ends[0,0] == 3.5 and torch.isinf(ends[0,1])
    from dataclasses import replace
    selector_model = build_model(replace(config, levare_action_selection=True), dataset.codec)
    output = selector_model(training)
    output['levare_selection_loss'].backward()
    assert selector_model.levare_selector.read[-1].weight.grad.abs().sum() > 0
    selector_model.eval()
    with torch.no_grad():
        plan = selector_model.encode_audio(training)['levare_plan']
        unrelated = dict(training, input_ids=training['input_ids'].flip(1),
                         levare_section_target=training['levare_section_target'] + 10,
                         levare_action_evidence=training['levare_action_evidence'] + 10)
        other = selector_model.encode_audio(unrelated)['levare_plan']
        for field in ('section_profile', 'action_evidence','active','code','beats'):
            torch.testing.assert_close(plan[field], other[field], rtol=0., atol=0.)
    print(json.dumps(dict(plan_intervention_max_logit_delta=difference,
                          future_audio_max_logit_delta=future_difference,
                          events=len(song.points), original_branch_restored=True)))


if __name__ == '__main__':
    if len(sys.argv) == 2:
        torch.set_num_threads(1)
        torch.manual_seed(47)
        check(Path(sys.argv[1]))
    else:
        # The audio runtime maps native banks until process exit on Windows.
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, __file__, folder], check=True)
