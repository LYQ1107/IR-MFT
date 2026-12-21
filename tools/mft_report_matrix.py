"""Check and package official Train/Dev tables without importing the tracker."""
import csv
import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('/var/tmp/liuyeqiang_mft_four_gpu_v1')
DOC = ROOT/'docs/fusion_research/mft_four_gpu_v1'
PERCENT = set('HOTA DetA AssA DetRe DetPr AssRe AssPr LocA OWTA HOTA(0) LocA(0) HOTALocA(0) MOTA MOTP MODA CLR_Re CLR_Pr MTR PTR MLR sMOTA CLR_F1 MOTAL IDF1 IDR IDP'.split())


def audit(path,seqs,frames):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(seqs)+1 and rows[-1]['seq']=='COMBINED'
    assert set(row['seq'] for row in rows[:-1])==set(seqs)
    assert len(rows[0])==276
    assert int(rows[-1]['CLR_Frames'])==frames
    for key in ['CLR_TP','CLR_FN','CLR_FP','IDSW','GT_Dets','Dets','IDTP','IDFP','IDFN','CLR_Frames']:
        assert sum(int(row[key]) for row in rows[:-1])==int(rows[-1][key])
    data = {}
    for row in rows:
        reduced = {}
        for k,v in row.items():
            if k=='seq' or ('___' in k and not k.endswith('___AUC')):
                continue
            name = k.removesuffix('___AUC')
            if k.endswith('___AUC'):
                expected = sum(float(row[f'{name}___{a}']) for a in range(5,100,5))/19
                assert math.isclose(expected,float(v),abs_tol=1e-8)
            reduced[name] = float(v)*(100 if name in PERCENT else 1)
        assert len(reduced)==47 and all(math.isfinite(v) for v in reduced.values())
        assert math.isclose(reduced['IDF1'],200*reduced['IDTP']/(2*reduced['IDTP']+reduced['IDFP']+reduced['IDFN']),abs_tol=1e-7)
        data[row['seq']] = reduced
    return data


def export(folder,target,split):
    proto = json.loads((ROOT/'configs/cfp/protocol_v2.json').read_text())
    directory = DOC/target
    raw = directory/'raw'
    raw.mkdir(parents=True,exist_ok=True)
    matrix = {}
    for path in sorted(folder.glob('*/trackeval_output/pedestrian_detailed.csv')):
        name = path.parent.parent.name
        matrix[name] = audit(path,proto[split],4834 if split=='dev' else 5451)
        shutil.copyfile(path,raw/(name+'.csv'))
    assert matrix
    with (directory/'metrics47.csv').open('w',newline='') as f:
        keys = list(next(iter(matrix.values()))['COMBINED'])
        writer = csv.DictWriter(f,['model','seq']+keys,lineterminator='\n')
        writer.writeheader()
        for name,items in matrix.items():
            for seq,row in items.items():
                writer.writerow(dict(model=name,seq=seq,**row))
    return matrix


def table(matrix):
    keys = ['HOTA','DetA','AssA','IDF1','MOTA','IDSW']
    rows = ['|模型|BT-005|SN-013|'+'|'.join(keys)+'|','|---|'+'---:|'*8]
    for name,items in matrix.items():
        r = items['COMBINED']
        values = [items[s]['HOTA'] for s in ['BT-005','SN-013']]+[r[k] for k in keys[:-1]]
        rows.append('|'+name+'|'+'|'.join(f'{v:.3f}' for v in values)+f"|{int(r['IDSW'])}|")
    return '\n'.join(rows)


if __name__=='__main__':
    matrix = export(OUT/'dev_replay','interaction_dev','dev')
    assert len(matrix)==16
    for bits in ['101','110','111']:
        assert matrix[f'FT_ir_{bits}_s0_e72_raw_unavailable']==matrix['CG3_source_RGB']
    print(table(matrix))
