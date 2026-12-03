# Half-precision anchor check (Section II-B): NMSE of the complex64 and float16 joint anchors at 0 and 20 dB and their
# difference, per SNR point and pooled over both (the paper reports the pooled value).
import os, sys, torch
D='__OTFS_ROOT__'
sys.path.insert(0, D + '/code')
from otfs5.sim import *; from otfs5.anchor import AnchorBank; from otfs5.layouts import get_layout
from otfs5.baselines import window_vectors
dev=os.environ.get('OTFS_DEV', 'cuda'); link=Link(layout=get_layout('std')); anc=AnchorBank(link,'std')
sc=Scenario(PathBank(D + '/paths',TRAIN_CITIES,'test',device=dev),link)
es=[]
for s in [0.,20.]:
    g=torch.Generator(device=dev); g.manual_seed(1); d=sc.draw(256,g,snr=s)
    W=torch.load(f"{D}/lmmse_v22/std_v30-500_n16384_ue1_bs1.047_snr{s:+.1f}.pt",map_location=dev)
    full=(window_vectors(link,d['Hls']).flatten(1)@W.T).view(d['H'].shape)
    half=anc(d['Hls'],d['snr_db'])
    db,e=nmse_db(half,full); es.append(e)
    print(s,'complex64 anchor',round(nmse_db(full,d['H'])[0],4),'fp16 anchor',round(nmse_db(half,d['H'])[0],4),'diff %.3f dB'%db)
e=torch.cat(es); print('pooled over 0 and 20 dB, %d frames: %.3f dB' % (len(e), 10*torch.log10(e.mean()).item()))
