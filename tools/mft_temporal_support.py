"""Current and past aligned candidate score support for protected publishing."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.eval_mft26ir import run_trackeval,write_sequence_results
from tools.mft_low_score_diagnosis import OUT,ROOT,PROTO,PLAN,digest
from tools.mft_proposal_quality import ProposalConfirmation,ProposalTrack
from tools.mft_protected_peripheral import PeripheralPublisher,covered_fraction
from yolox.tracker.byte_tracker import BYTETracker

C = json.loads((ROOT/'configs/mft_temporal_support_v2.json').read_text())


def support(d,other):
    # Never map a nearby box to this geometry if it disappeared under NMS.
    lookup = {}
    for *box,score in other:
        key = tuple(box)
        lookup[key] = max(lookup.get(key,0.),score)
    return np.array([lookup.get(tuple(row[:4]),0.)>row[4] for row in d],bool)


class TemporalSupport:
    def __init__(self,selected=None):
        self.shadow = ProposalConfirmation()
        counter = [0]
        args = SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False)
        self.core = BYTETracker(args,frame_rate=25,track_factory=lambda b,s,o:ProposalTrack(b,s,o,counter))
        self.history = {}
        self.publishers = {}
        for name in [*C['frontends'],'count','ir_no_SOC','ir_no_ICH','ir_no_deficit','base']:
            if selected is not None and name not in selected:
                continue
            self.publishers[name] = PeripheralPublisher(dict(
                kind='reference' if name=='base' else 'unconditional',
                explain=name!='ir_no_SOC',handoff=name!='ir_no_ICH'))
        self.sequence = None

    def update(self,seq,frame,d,aux,*,positive=None):
        if frame!=self.core.frame_id+1 or (self.sequence and seq!=self.sequence):
            raise ValueError('Use a new engine per sequence and consecutive frames')
        self.sequence = seq
        evidence = [dict(proposal_index=i) for i in range(len(d))]
        tracks = self.core.update(d.copy(),(1,1),(1,1),evidence=evidence)
        assigned = {t.proposal_index for t in self.core.tracked_stracks if t.measurement_frame==frame}
        main = [(frame,t.tlwh.copy(),t.track_id,t.score) for t in tracks if np.prod(t.tlwh[2:])>100]
        proposals = {t.track_id:t.proposal_index for t in tracks}
        explained = covered_fraction(d[:,:4],d[sorted(assigned),:4])
        self.shadow.update(seq,frame,d)
        if positive is None:
            positive = {name:support(d,values) for name,values in aux.items()}
        else:
            assert not aux and all(v.shape==(len(d),) and v.dtype==bool for v in positive.values())
        previous = self.history
        self.history = {}
        records = []
        mass = 0.
        for t in self.shadow.core.tracked_stracks:
            if t.measurement_frame!=frame:
                continue
            i,sid = t.proposal_index,t.track_id
            votes = {name:bool(hits[i]) for name,hits in positive.items()}
            self.history[sid] = (previous.get(sid,[])+[votes])[-C['history']:]
            if not t.is_activated:
                continue
            size = d[i,2:4]-d[i,:2]
            records.append(dict(proposal_index=i,shadow_id=sid,score=d[i,4],streak=t.streak,
                tlwh=np.r_[t.tlwh[:2]+(t.tlwh[2:]-size)/2,size],box_xyxy=d[i,:4]))
            if i not in assigned and .3<d[i,4]<.7 and t.streak>=3:
                mass += 1-explained[i]
        deficit = mass/max(1,len(assigned)) >= C['minimum_uncovered_per_assigned']
        result = {}
        for name,publisher in self.publishers.items():
            cue = 'ir' if name.startswith('ir_') else name
            accepted = []
            for record in records:
                past = self.history[record['shadow_id']]
                corroborated = cue in ['count','base'] or (len(past)==C['history'] and
                    sum(p[cue] for p in past)>=C['min_support'])
                allowed = corroborated and (deficit or name=='ir_no_deficit')
                accepted.append(record if allowed else dict(record,streak=0))
            result[name] = publisher.update(dict(sequence=seq,frame=frame,main_rows=main,
                main_proposals=proposals,main_assigned=assigned,explained=explained,shadow_records=accepted))
        return result


def run(split,prefix):
    if split not in ('train','dev'):
        raise ValueError('Train and Dev only')
    out = OUT/('support_v2_'+split+('_prefix' if prefix else ''))
    out.mkdir(exist_ok=False)
    for seq in PROTO[split]:
        folder = OUT/'interaction_predictions'/split/seq
        meta = json.loads((folder/'complete.json').read_text())
        assert not meta['GT_read'] and not meta['future_frame_input']
        data = {}
        for key,name in dict(main=C['source'],**C['frontends']).items():
            path = folder/(name+'.npz')
            assert digest(path)==meta['outputs'][name]['sha256']
            with np.load(path) as z:
                np.testing.assert_array_equal(z['frame_ids'],np.arange(meta['first'],meta['first']+meta['frames']))
                data[key] = z['offsets'],z['detections']
        engine = TemporalSupport()
        rows = {key:[] for key in engine.publishers}
        for j in range(8 if prefix else meta['frames']):
            packet = {key:d[idx[j]:idx[j+1]] for key,(idx,d) in data.items()}
            np.testing.assert_array_equal(packet['main'],packet['missing'])
            main = packet.pop('main')
            for key,values in engine.update(seq,j+1,main,packet).items():
                rows[key].extend(values)
        stats = {}
        for key,values in rows.items():
            path = out/key/'track_results'/(seq+'.txt')
            write_sequence_results(str(path),values)
            stats[key] = dict(sha256=digest(path),**engine.publishers[key].statistics)
        assert stats['base']['sha256']==stats['missing']['sha256']
        if not prefix:
            expected = OUT/('fish_tracker_'+split)/'rgb_base/track_results'/(seq+'.txt')
            assert stats['base']['sha256']==digest(expected)
        (out/(seq+'.json')).write_text(json.dumps(stats,indent=2))
        print(split,seq,'verified',flush=True)
    if prefix:
        return
    e = PLAN['evaluation']
    gt = e['GT_root'] if split=='dev' else str(OUT/'fish_tracker_train/evaluation_only')
    results = {}
    for key in rows:
        folder = out/key
        results[key] = run_trackeval(str(folder/'track_results'),gt,str(folder),PROTO[split],
                                     e['TrackEval_root'],data_split='train')
    (out/'summary.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    run(sys.argv[1],'--prefix' in sys.argv)
