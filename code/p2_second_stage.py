"""Section III-B: a second C=32 regression network after the C=16 regression network on the joint anchor.
Runs otfs5.train unchanged, with two more anchor kinds:
  --anchor series   the second network sees the output of the frozen first network (joint anchor + C=16) and
                    learns its residual
  --anchor boost    the second network sees the joint anchor and learns the residual of the first network:
                    frames are drawn with the target H - H1 + A, so that otfs5.train's residual H - A is H - H1
  python p2_second_stage.py --stage1 ../runs_v21/reg_mc16/best.pt --anchor series --mode reg --model_channels 32 \\
      --attention "" --steps 60000 --lr 2e-4 --val_every 5000 --out ../runs_v21/series_c16_c32
pipeline/train_run.py builds this command from configs/runs/{series,boost}_c16_c32.json.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch                                                    # noqa: E402

import otfs5.anchor as _anchor                                  # noqa: E402
import otfs5.train as T                                         # noqa: E402
from otfs5.diffusion import regress                             # noqa: E402
from otfs5.evaluate import load_net                             # noqa: E402


def _pop(name):
    if name not in sys.argv:
        return None
    i = sys.argv.index(name)
    v = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    return v


STAGE1 = _pop('--stage1')
if STAGE1 is None and '--anchor' in sys.argv and sys.argv[sys.argv.index('--anchor') + 1] in ('series', 'boost'):
    raise SystemExit('--anchor series or boost needs --stage1 PATH (the first-stage network, e.g. runs_v21/reg_mc16/best.pt)')
DEV = os.environ.get('OTFS_DEV', 'cuda')

# One joint anchor per process.  --anchor boost needs it twice (training anchor and first stage), which would hold
# the same half-precision weights twice.  The weights and the arithmetic are the same either way.
_AB, _banks = _anchor.AnchorBank, {}


def _shared_bank(link, layout_name, **kw):
    key = (layout_name, kw.get('root'), kw.get('device', DEV), kw.get('centre', False),
           tuple(kw.get('speed_range', (30.0, 500.0))))
    if key not in _banks:
        _banks[key] = _AB(link, layout_name, **kw)
    return _banks[key]


_anchor.AnchorBank = _shared_bank


class SeriesAnchor:
    """Joint anchor followed by the frozen first-stage network: what the second network sees for --anchor series."""

    def __init__(self, link, layout_name):
        self.a1 = _anchor.AnchorBank(link, layout_name)
        self.net, self.sc, _ = load_net(STAGE1, DEV)
        for q in self.net.parameters():
            q.requires_grad_(False)

    @torch.no_grad()
    def net_out(self, A, snr_db):
        return regress(self.net, A, snr_db, self.sc)

    @torch.no_grad()
    def __call__(self, Hls, snr_db):
        return self.net_out(self.a1(Hls, snr_db), snr_db)


_orig = T.make_anchor


def make_anchor(kind, link, layout_name, **kw):
    if kind == 'series':
        return SeriesAnchor(link, layout_name)
    return _orig(kind, link, layout_name, **kw)


T.make_anchor = make_anchor


def _boost():
    i = sys.argv.index('--anchor')
    sys.argv[i + 1] = 'lmmse'
    base, stage1 = T.Scenario, {}

    class BoostScenario(base):
        def draw(self, B, gen, speed=None, snr=None):
            d = super().draw(B, gen, speed=speed, snr=snr)
            if 'c' not in stage1:
                stage1['c'] = SeriesAnchor(self.link, 'std')
            c = stage1['c']
            with torch.no_grad():
                A = c.a1(d['Hls'], d['snr_db'])
                d['H'] = d['H'] - c.net_out(A, d['snr_db']) + A
            return d
    T.Scenario = BoostScenario


if '--anchor' in sys.argv and sys.argv[sys.argv.index('--anchor') + 1] == 'boost':
    _boost()

if __name__ == '__main__':
    T.main()
