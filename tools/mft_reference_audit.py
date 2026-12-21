"""Recheck previously published immutable Test references. No model selection."""
import csv
import hashlib
import json
from tools.mft_report_matrix import DOC,ROOT,audit

HISTORY = DOC.parent
OFFICIAL = HISTORY/'perceptual_20261122_official_tables/structural_full_train_test'
PUBLISHED = HISTORY/'perceptual_20261127_protected_peripheral/evaluation/test'
SOURCES = {
    'ByteTrack':OFFICIAL/'FTT_source_RGB_canonical.csv',
    'SORT':HISTORY/'perceptual_20261125_public_tracker_comparison/test__sort__source_RGB_fresh.csv',
    'OC-SORT':HISTORY/'perceptual_20261125_public_tracker_comparison/test__ocsort__source_RGB_fresh.csv',
    'BoT-SORT':HISTORY/'perceptual_20261126_additional_public_tracker_results/test__botsort__source_RGB_fresh.csv',
    'HybridSORT':HISTORY/'perceptual_20261126_additional_public_tracker_results/test__hybridsort__source_RGB_fresh.csv',
    'S+C':OFFICIAL/'FTT_no_R_Dev_best.csv',
    'Ours':PUBLISHED/'PP_original_paired_t025/trackeval_output/pedestrian_detailed.csv',
    'RGB Gate':PUBLISHED/'PP_original_RGB_t025/trackeval_output/pedestrian_detailed.csv',
    'Count Gate':PUBLISHED/'PP_original_count_t025/trackeval_output/pedestrian_detailed.csv'
}


def main():
    seqs = json.loads((ROOT/'configs/cfp/protocol_v2.json').read_text())['historical_test']
    matrix = {name:audit(path,seqs,15985) for name,path in SOURCES.items()}
    out = DOC/'historical_test'
    out.mkdir(exist_ok=True)
    with (out/'metrics47.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,['method','seq',*matrix['ByteTrack']['COMBINED']],lineterminator='\n')
        writer.writeheader()
        for name,rows in matrix.items():
            for seq,row in rows.items():
                writer.writerow(dict(method=name,seq=seq,**row))
    sources = {name:dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
               for name,p in SOURCES.items()}
    (out/'sources.json').write_text(json.dumps(sources,indent=2))
    for name,rows in matrix.items():
        print(name,*[round(rows['COMBINED'][k],3) for k in ['HOTA','DetA','AssA','IDF1','MOTA','IDSW']])


if __name__=='__main__':
    main()
