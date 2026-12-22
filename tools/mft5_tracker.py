"""Current-frame only. The shadow has no writable reference to the primary tracker."""
import json
import numpy as np
from tools.mft_archive_reasoning import ArchiveLinker,ArchiveLogistic
from tools.mft_candidate_risk_teacher import CandidateTeacher,normalized_descriptors
from tools.mft_proposal_quality import ProposalConfirmation
from tools.mft_protected_peripheral import covered_fraction
from tools.mft5_bank import ARCH,SPEED

DEFAULT=dict(view='ir',encoder='archive',quantile='q999',archive=True,shape=True,
             peripheral=True,CDG=True,SOC=True,ICH=True,fragment=True)
CANDIDATES=dict(plain=dict(DEFAULT,fragment=False),q999=DEFAULT,
                q99=dict(DEFAULT,quantile='q99'),fish=dict(DEFAULT,encoder='fish'))


def matrix(selected):
    base=dict(selected,archive=False,shape=False,peripheral=False)
    cases=dict(ByteTrack=dict(base,view='base'),SC=base,SC_Archive_Shape=dict(selected,peripheral=False),
               Ours=selected)
    for key in ['SOC','ICH','CDG','archive','shape','fragment']:
        cases['no_'+key]=dict(selected,**{key:False})
    for view in ['rgb','gray','roll','missing','base']:
        cases['Ours_'+view]=dict(selected,view=view)
    cases['missing_ByteTrack']=dict(base,view='missing')
    return cases


class Publisher:
    def __init__(self,c,speed):
        self.c,self.speed=c,speed
        self.main={}
        self.owners=set()
        self.alias={}
        self.last={}
        self.recent={}
        self.serial=1000000
        self.stats=dict(reused=0,aux_births=0,handoffs=0,aux_rows=0,reused_main=0)

    def match(self,f,b,z,busy):
        """Read-only lease on a recent output. Active IDs always have priority."""
        candidates=[]
        size=b[2:]-b[:2]
        for pid,(prev,box,embedding) in self.recent.items():
            if pid in busy or not 1<=f-prev<=12:continue
            scale=box[2:]-box[:2]
            if np.any(size<.67*scale) or np.any(size>1.5*scale):continue
            distance=np.linalg.norm(b[:2]+size/2-box[:2]-scale/2)/np.linalg.norm(scale)
            if distance>.20+self.speed*(f-prev):continue
            candidates.append((float(embedding@z),pid))
        candidates.sort(reverse=True)
        if candidates and candidates[0][0]>=.8 and (len(candidates)==1 or candidates[0][0]-candidates[1][0]>=.05):
            return candidates[0][1]

    def publish(self,f,rows,indices,assigned,tracks,d,z):
        c=self.c
        records={t.proposal_index:t for t in tracks if t.measurement_frame==f and t.is_activated}
        explained=covered_fraction(d[:,:4],d[sorted(assigned),:4])
        mass=sum(1-explained[i] for i,t in records.items()
                 if i not in assigned and .3<d[i,4]<.7 and t.streak>=3)
        gate=not c['CDG'] or mass>=.25*max(len(assigned),1)
        output=[]
        busy=set()
        self.recent={k:v for k,v in self.recent.items() if f-v[0]<=12}
        for _,box,root,score in rows:
            i=indices[root]
            if root not in self.main:
                sid=records[i].track_id if i in records else None
                old=self.alias.get(sid)
                if c['ICH'] and old is not None and old not in self.owners and f-self.last[sid]<=2:
                    pid=old
                    self.stats['handoffs']+=1
                else:
                    assert root<1000000
                    pid=root
                assert pid not in self.owners
                self.main[root]=pid
                self.owners.add(pid)
            pid=self.main[root]
            assert pid not in busy
            busy.add(pid)
            output.append((f,box.copy(),pid,score))
            self.recent[pid]=(f,d[i,:4].copy(),z[i].copy())
        aux=[]
        order=sorted(records.items(),key=lambda it:(it[1].track_id not in self.alias,
                     -it[1].streak,-d[it[0],4],it[1].track_id))
        visible={t.track_id for t in records.values()}
        reserved={pid for sid,pid in self.alias.items() if sid in visible}
        for i,t in order:
            sid=t.track_id
            if i in assigned:continue
            pid=self.alias.get(sid)
            if pid in busy:continue
            if pid is None and not (gate and .3<d[i,4]<.7 and t.streak>=3+int(c['fragment'])):continue
            b=d[i,:4]
            size=b[2:]-b[:2]
            if np.prod(size)<=100:continue
            if c['SOC'] and (explained[i]>=.5 or
                (aux and (pid is None or c['fragment']) and covered_fraction(b[None],aux)[0]>=.5)):continue
            if pid is None:
                if c['fragment']:
                    pid=self.match(f,b,z[i],busy|reserved)
                if pid is None:
                    self.serial+=1
                    pid=self.serial
                    self.stats['aux_births']+=1
                else:
                    self.stats['reused']+=1
                    self.stats['reused_main']+=int(pid in self.owners)
                    for stale in [s for s,p in self.alias.items() if p==pid]:
                        del self.alias[stale]
                self.alias[sid]=pid
            self.last[sid]=f
            busy.add(pid)
            aux.append(b)
            box=t.tlwh.copy()
            if c['shape']:
                box=np.r_[box[:2]+(box[2:]-size)/2,size]
            output.append((f,box,pid,d[i,4]))
            self.stats['aux_rows']+=1
            self.recent[pid]=(f,b.copy(),z[i].copy())
        assert len(busy)==len(output)
        return output


class Pipeline:
    def __init__(self,c):
        self.c=c
        speed=json.loads(SPEED.read_text())['thresholds']['Train_unknown_speed_upper']
        private=json.loads(ARCH.read_text())
        model=ArchiveLogistic.from_dict(private['models']['RGB'])
        self.link=ArchiveLinker(CandidateTeacher(speed),speed,kind='RGB' if c['archive'] else 'off',
            models={'RGB':model,'paired':None},
            thresholds={'RGB':private['thresholds']['RGB'][c['quantile']],'paired':None})
        self.publisher=Publisher(c,speed)
        self.shadow=ProposalConfirmation()
        self.seq=None

    def step(self,seq,f,d,z):
        if self.seq is not None and self.seq!=seq:raise ValueError('new pipeline required')
        self.seq=seq
        rows=self.link.update(seq,f,d,z)
        teacher=self.link.inner
        assignments=teacher.current_proposal_assignments(f)
        live={self.link.published[t.track_id]:t for t in teacher.core.tracked_stracks
              if t.is_activated and t.measurement_frame==f and t.track_id in self.link.published}
        self.primary=[]
        for _,box,root,s in rows:
            measured=live[root].current_measurement
            if self.c['shape'] and np.prod(measured[2:])>100:
                box=np.r_[box[:2]+(box[2:]-measured[2:])/2,measured[2:]]
            self.primary.append((f,box,root,s))
        if not self.c['peripheral']:return self.primary
        self.shadow.update(seq,f,d)
        return self.publisher.publish(f,self.primary,{r:t.proposal_index for r,t in live.items()},
            set(assignments.values()),self.shadow.core.tracked_stracks,d,normalized_descriptors(z,len(d)))
