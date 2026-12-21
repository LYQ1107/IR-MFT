"""Couple local frontends with SOC/ICH and the fixed temporal score test."""
import json

import numpy as np

from tools.mft_temporal_support import TemporalSupport
from tools.mft_low_score_diagnosis import OUT,PROTO,PLAN,digest
from tools.eval_mft26ir import run_trackeval,write_sequence_results


def local_evidence(d,reference):
    rgb = {tuple(row[:4]):row[4] for row in reference}
    return np.array([row[4]>rgb.get(tuple(row[:4]),1.) for row in d],dtype=bool)


def run(split,prefix):
    assert split in ['train','dev']
    out = OUT/'local'/('joint_'+split+('_prefix' if prefix else ''))
    out.mkdir(exist_ok=False)
    cases = dict(rgb='local_rgb_110_s0',gray='local_gray_110_s0',ir='local_ir_110_s0',
                 roll='local_ir_110_s0_IR_image_spatial_roll',missing='local_ir_110_s0_unavailable')
    for seq in PROTO[split]:
        folder = OUT/'local/interaction_predictions'/split/seq
        meta = json.loads((folder/'complete.json').read_text())
        assert not meta['GT_read'] and not meta['future_frame_input']
        packets = {}
        for mode,name in dict(source='CG3_source_RGB',**cases).items():
            path = folder/(name+'.npz')
            assert digest(path)==meta['outputs'][name]['sha256']
            with np.load(path) as z:
                np.testing.assert_array_equal(z['frame_ids'],np.arange(meta['first'],meta['first']+meta['frames']))
                packets[mode] = z['offsets'],z['detections']
        engines = {mode:TemporalSupport(['base','ir','count','ir_no_SOC','ir_no_ICH'] if mode=='ir'
                                     else ['base','ir','count']) for mode in cases}
        tracks = {}
        for j in range(8 if prefix else meta['frames']):
            data = {k:d[ix[j]:ix[j+1]] for k,(ix,d) in packets.items()}
            ref = data.pop('source')
            np.testing.assert_array_equal(ref,data['missing'])
            for mode,d in data.items():
                outputs = engines[mode].update(seq,j+1,d,{},positive=dict(ir=local_evidence(d,ref)))
                for key,rows in outputs.items():
                    name = mode+'_'+('paired' if key=='ir' else key.removeprefix('ir_'))
                    tracks.setdefault(name,[]).extend(rows)
        hashes = {}
        for name,rows in tracks.items():
            target = out/name/'track_results'/(seq+'.txt')
            write_sequence_results(str(target),rows)
            hashes[name] = digest(target)
        assert hashes['missing_base']==hashes['missing_paired']
        if not prefix:
            assert hashes['missing_base']==digest(OUT/('fish_tracker_'+split)/'rgb_base/track_results'/(seq+'.txt'))
        (out/(seq+'.json')).write_text(json.dumps(hashes,indent=2))
        print(split,seq,flush=True)
    if prefix:
        return
    e = PLAN['evaluation']
    gt = e['GT_root'] if split=='dev' else str(OUT/'fish_tracker_train/evaluation_only')
    summary = {}
    for name in tracks:
        path = out/name
        summary[name] = run_trackeval(str(path/'track_results'),gt,str(path),PROTO[split],
                                      e['TrackEval_root'],data_split='train')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    for prefix in [True,False]:
        for split in ['dev','train']:
            run(split,prefix)
