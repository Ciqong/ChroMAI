"""CPU regression for cache isolation and paired writer conditions."""
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from maichart.composer_v2.audio import AudioFeatures
from maichart.composer_v2.conditions import RADAR_STYLE, resolve_condition
from maichart.composer_v2.data import ComposerV2Song, _beats_at_seconds
from maichart.composer_v2.intensity import ENHANCED, POLICY, authored_targets
from maichart.composer_v2.stream_codec import StreamCodec
from maichart.event_timing import EventPoint, EventTempo
from maichart.levare.data import LevareDataset
from maichart.levare.preferences import writer_batches
from maichart.tempo_clock import TempoClock


def fixture():
    points=[EventPoint(Fraction(i),str(i%8+1)) for i in range(24)]
    clock=TempoClock([EventTempo(0,120.)],0.)
    audio=AudioFeatures(np.zeros((1501,98),np.float32),np.arange(1501)*.01,
        np.zeros((1,1024),np.float16),np.array([0.]),15.,dict(backend='native'))
    condition,known=resolve_condition(14.,policy=RADAR_STYLE)
    condition[1:]=.8
    known[1:]=True
    song=ComposerV2Song('pref',Path('source.txt'),Path('audio.wav'),5,14.,points,clock,
        Fraction(30),condition,condition_known=known,audio=audio,point_beats=[p.beat for p in points])
    song.summary=audio.summary()
    song.summary['beats']=_beats_at_seconds(clock,song.summary['times_sec'])
    dataset=LevareDataset.__new__(LevareDataset)
    dataset.codec=StreamCodec.fit([p.note_text for p in points])
    dataset.max_tokens=256
    dataset.history_beats=dataset.future_beats=2
    dataset.window_beats=4
    dataset.condition_policy=RADAR_STYLE
    return dataset,song


def main():
    for policy in (POLICY,ENHANCED):
        dataset,song=fixture()
        dataset.intensity_policy=policy
        pts=song.points
        a,b=(pts[:3],pts[3:4]),(pts[:3],pts[3:6])
        # An invalid source offset table exposes accidental inheritance even
        # when the two charts happen to use equal-length tokens.
        song.history_token_offsets=np.array([0])
        before=writer_batches(dataset,song,dict(a=a,b=b,level=13.))
        assert policy not in song.descriptor_cache
        assert authored_targets(song,policy)['counts'][:,0].sum()==24
        after=writer_batches(dataset,song,dict(a=b,b=a,level=13.))
        for side,other in [('a','b'),('b','a')]:
            x,y=before[side],after[other]
            assert not any(k in x for k in ('curve_counts','curve_quality_weights','levare_plan_actions'))
            assert not x['curve_teacher_allowed'].any()
            assert x['condition_known'][0].tolist()==[True]+[False]*15
            torch.testing.assert_close(x['condition'][0,0],torch.tensor(13./15.))
            for key,value in x.items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(value,y[key],rtol=0,atol=0)
        assert authored_targets(song,policy)['counts'][:,0].sum()==24
    print('Cold, warm and swapped preference inputs match; ordinary and enhanced mother curves stay independent.')


if __name__=='__main__':
    main()
