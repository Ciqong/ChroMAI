"""Check Levare full-song conditioning, branch isolation and real writer logits on CPU."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np
import torch

from maichart.composer_v2.model import ComposerV2Config, build_model
from maichart.composer_v2.stream_data import collate_stream
from maichart.levare.data import LevareDataset


def check(root):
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
    dataset = LevareDataset(manifest, cache_dir=root/'cache', audio_backend='native', max_tokens=128,
                            onset_readout_policy='phase_audio_v1')
    song = dataset.songs[0]
    item = dataset.build_stream(song, [], Fraction(0))
    batch = collate_stream([item])
    config = ComposerV2Config(d_model=32, nhead=4, layers=2, dim_feedforward=64,
                              audio_layers=1, song_layers=1, dropout=0., audio_backend='native',
                              sequence_policy='continuous_events_v1', family='levare_v1',
                              max_tokens=128, condition_policy='radar_style_v1', onset_readout_policy='phase_audio_v1')
    model = build_model(config, dataset.codec).eval()
    # Isolate the intervention from uncertainty in an untrained proposal head.
    with torch.inference_mode():
        model.levare_operations.bias.reshape(4, 4)[:, 1].add_(4.)
        cache = model.encode_audio(batch)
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
        future_difference = (model(alternate_audio)['logits'] - original).abs().max().item()
        assert future_difference > 1.e-7
        assert torch.isfinite(model.review_draft(song.points, song)['context']).all()
        # Nonzero onset scores expose stale compact indices from the main loss.
        training = collate_stream([dataset[0], dataset[0]])
        edit_audio = model.encode_audio(training)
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
