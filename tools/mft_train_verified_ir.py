"""Use only the SHA256-verified, byte-identical November Train snapshot."""
import json
import sys
from pathlib import Path

from tools import train_structural_full_train as entry
from tools.mft_verify_november_train import MANIFEST,LOCAL,digest


class VerifiedTrainReader(entry.TrainImageReader):
    def __init__(self,rgb_root,ir_root,sequences):
        self.proof = json.loads((LOCAL/'verified.json').read_text())
        assert self.proof['source_manifest_sha256']==digest(MANIFEST)
        assert self.proof['frames']==27251 and self.proof['root']==ir_root
        super().__init__(rgb_root,str(LOCAL),sequences,max_bytes=0)
        self.expected = {(r['sequence'],r['frame']):r['sha256'] for r in json.loads(MANIFEST.read_text()) if r['modality']=='ir'}

    def read(self,sequence,frame,modality):
        if modality=='ir':
            import cv2
            import numpy as np
            import hashlib
            data = (LOCAL/'train'/sequence/'infrared_diffv2ir'/f'{int(frame):06d}.png').read_bytes()
            assert hashlib.sha256(data).hexdigest()==self.expected[sequence,int(frame)]
            ir = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
            assert ir.ndim==2 and ir.dtype==np.uint8
            return ir
        return super().read(sequence,frame,modality)

    def statistics(self):
        report = super().statistics()
        report.update(image_or_feature_disk_cache=True,temporary_IR_snapshot=self.proof,
                      wrapper_sha256=digest(Path(__file__)),verify_each_IR_on_read=True)
        return report


if __name__=='__main__':
    assert '--local-contrast' in sys.argv and sys.argv[sys.argv.index('--cue')+1]=='ir'
    entry.TrainImageReader = VerifiedTrainReader
    entry.main()
