"""Check local contrast training records against the preceding four full fits."""
import hashlib
import json
from tools.mft_report_matrix import OUT


def main():
    q = OUT/'local'
    data = {}
    for path in sorted(q.glob('*_s0/full_train_complete.json')):
        r = json.loads(path.read_text())
        passes = r['live_frame_passes']
        sig = hashlib.sha256(''.join(s['actual_frame_draw_sha256'] for s in passes).encode()).hexdigest()
        assert all(s['complete_input_pass'] for s in passes) and len(passes)==72
        assert sig==json.loads((OUT/'fit_audit.json').read_text())['rgb_101_s0']['sample_order']
        assert not r['Test_read'] and r['successful_steps_this_invocation']==20736 and r['seed']==0
        row = {k:r[k] for k in ['local_gate','seed','seconds','physical_gpu','successful_steps_this_invocation',
                 'trainable_parameters','full_train_address_sha256','Train_frames','Test_read','image_reader_statistics']}
        row['order'] = sig
        row['weight_sha256'] = hashlib.sha256((path.parent/'epoch72.pt').read_bytes()).hexdigest()
        smoke = path.parent/'smoke_comparison.json'
        if smoke.exists():
            row['prefix_comparison'] = json.loads(smoke.read_text())
        data[path.parent.name] = row
        print(path.parent.name,r['seconds'],r['physical_gpu'],r['successful_steps_this_invocation'])
    assert len(data)==4
    (q/'audit.json').write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    main()
