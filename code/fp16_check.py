import os
import sys, torch
sys.path.insert(0,'__OTFS_ROOT__/code')
from otfs5.sim import *; from otfs5.anchor import AnchorBank; from otfs5.layouts import get_layout
dev=os.environ.get('OTFS_DEV', 'cuda'); link=Link(layout=get_layout('std')); anc=AnchorBank(link,'std')
sc=Scenario(PathBank('__OTFS_ROOT__/paths',TRAIN_CITIES,'test',device=dev),link)
for s in [0.,20.]:
    g=torch.Generator(device=dev); g.manual_seed(1); d=sc.draw(256,g,snr=s)
    W=torch.load(f"__OTFS_ROOT__/lmmse_v21/std_v30-500_n16384_ue1_bs1.047_snr{s:+.1f}.pt",map_location=dev)
    from otfs5.baselines import window_vectors
    full=(window_vectors(link,d['Hls']).flatten(1)@W.T).view(d['H'].shape)
    half=anc(d['Hls'],d['snr_db'])
    print(s,'complex64 anchor',round(nmse_db(full,d['H'])[0],3),'fp16 anchor',round(nmse_db(half,d['H'])[0],3),'diff',round(nmse_db(half,full)[0],1),'dB', 'mem GB', round(torch.cuda.max_memory_allocated()/2**30,1))
