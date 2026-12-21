"""Proposal-level temporal support and ambiguity-only association, without GT."""
from types import SimpleNamespace

import numpy as np

from tools.mft_proposal_quality import ProposalConfirmation,ProposalTrack
from tools.mft_protected_peripheral import PeripheralPublisher,covered_fraction
from yolox.tracker.byte_tracker import BYTETracker


def normalize(x):
    return x/max(float(np.linalg.norm(x)),1e-8)


class FishTracker:
    def __init__(self,*,peripheral=True,association=True,soc=True,ich=True,
                 coherence=.70,weight=.15):
        self.peripheral = peripheral
        self.association = association
        self.coherence = coherence
        self.weight = weight
        self.publisher = PeripheralPublisher(dict(kind='unconditional' if peripheral else 'reference',
                                                   explain=soc,handoff=ich))
        self.sequence = None

    def reset(self,seq):
        self.sequence = seq
        self.shadow = ProposalConfirmation()
        self.history = {}
        self.templates = {}
        counter = [0]
        args = SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False)
        self.core = BYTETracker(args,frame_rate=25,
            track_factory=lambda b,s,o:ProposalTrack(b,s,o,counter),
            association_hook=self.adjust if self.association else None)
        self.changes = 0

    def adjust(self,tracks,detections,cost,frame,stage):
        if not tracks or not detections or stage=='pending':
            return cost
        bound = .9 if stage=='primary' else .5
        viable = cost <= bound
        contested = viable.sum(0)>1
        out = cost.copy()
        for i,t in enumerate(tracks):
            prev = self.templates.get(t.track_id)
            if prev is None:
                continue
            last,feature = prev
            assert last<frame
            candidates = np.flatnonzero(viable[i])
            if not len(candidates):
                continue
            # Re-rank competing edges. Leave unambiguous uninterrupted links alone.
            if len(candidates)==1 and not contested[candidates[0]] and frame-last==1:
                continue
            ids = [detections[j].observation['proposal_index'] for j in candidates]
            similarity = (self.embedding[ids]@feature).clip(-1,1)
            out[i,candidates] = ((1-self.weight)*cost[i,candidates]+
                                 self.weight*bound*(1-similarity)/2)
            self.changes += len(candidates)
        return out

    def update(self,seq,frame,detections,embedding):
        if seq!=self.sequence:
            if frame!=1:
                raise ValueError('Start each sequence at frame 1')
            self.reset(seq)
        if frame!=self.core.frame_id+1:
            raise ValueError('Current frames in order only')
        d = np.asarray(detections,np.float32)
        self.embedding = np.asarray(embedding,np.float32)
        if d.shape!=(len(d),5) or self.embedding.shape!=(len(d),96) or not np.isfinite(self.embedding).all():
            raise ValueError('One finite current embedding per box required')
        ev = [dict(proposal_index=j) for j in range(len(d))]
        tracks = self.core.update(d.copy(),(1,1),(1,1),evidence=ev)
        owned = {t.proposal_index for t in self.core.tracked_stracks if t.measurement_frame==frame}
        main,proposals = [],{}
        for t in tracks:
            idx = t.proposal_index
            assert t.measurement_frame==frame
            z = self.embedding[idx]
            prev = self.templates.get(t.track_id)
            if prev is None:
                self.templates[t.track_id] = frame,z.copy()
            elif t.score>=.6 and prev[1]@z>=.5:
                self.templates[t.track_id] = frame,normalize(.8*prev[1]+.2*z)
            if np.prod(t.tlwh[2:])>100:
                main.append((frame,t.tlwh.copy(),t.track_id,t.score))
                proposals[t.track_id] = idx
        keep = {t.track_id for t in self.core.tracked_stracks+self.core.lost_stracks}
        self.templates = {k:v for k,v in self.templates.items() if k in keep}
        records = []
        explained = covered_fraction(d[:,:4],d[sorted(owned),:4])
        if self.peripheral:
            self.shadow.update(seq,frame,d)
            history = {}
            for t in self.shadow.core.tracked_stracks:
                if t.measurement_frame!=frame:
                    continue
                idx,sid = t.proposal_index,t.track_id
                z = self.embedding[idx]
                past = self.history.get(sid,[])
                history[sid] = past[-1:]+[z.copy()]
                supported = len(past)==2 and min(float(a@z) for a in past)>=self.coherence
                # A nearby incumbent that looks identical may explain a second proposal.
                neighbors = [i for i in owned if i!=idx and
                             np.all(np.minimum(d[i,2:4],d[idx,2:4])>np.maximum(d[i,:2],d[idx,:2]))]
                if neighbors and past:
                    supported &= max(self.embedding[neighbors]@z)<np.mean([a@z for a in past])
                if not t.is_activated:
                    continue
                size = d[idx,2:4]-d[idx,:2]
                tlwh = np.r_[t.tlwh[:2]+(t.tlwh[2:]-size)/2,size]
                records.append(dict(proposal_index=idx,shadow_id=sid,box_xyxy=d[idx,:4],
                    tlwh=tlwh,score=float(d[idx,4]),streak=t.streak if supported else 0))
            self.history = history
        return self.publisher.update(dict(sequence=seq,frame=frame,main_rows=main,main_proposals=proposals,
            main_assigned=owned,shadow_records=records,explained=explained))
