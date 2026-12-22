"""Export the pre-registered 30 Test cases after the second evaluation."""
import csv
import json
from math import comb
import shutil
from tools.mft_report_matrix import ROOT,OUT,DOC,audit
from tools.mft_independent_test_audit import sha


def main():
    base = OUT/'matrix'
    test = base/'test'
    independent = json.loads((base/'independent_audit.json').read_text())
    seqs = json.loads((ROOT/'configs/cfp/protocol_v2.json').read_text())['historical_test']
    data = json.loads((test/'audit.json').read_text())
    dest = DOC/'matrix_test'
    raw = dest/'raw'
    raw.mkdir(parents=True,exist_ok=True)
    assert len(data)==len(independent)==30
    for name in data:
        path = test/name/'trackeval_output/pedestrian_detailed.csv'
        assert sha(path)==independent[name]['csv276_sha256']
        assert audit(path,seqs,15985)==data[name]
        shutil.copyfile(path,raw/(name+'.csv'))
    shutil.copyfile(base/'independent_audit.json',dest/'independent_audit.json')
    fields = list(data['RGB']['COMBINED'])
    with (dest/'metrics47.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,['model','seq',*fields],lineterminator='\n')
        writer.writeheader()
        for name,rows in data.items():
            for seq,row in rows.items():
                writer.writerow(dict(model=name,seq=seq,**row))
    keys = ['HOTA','DetA','AssA','IDF1','MOTA','IDSW']
    lines = ['# 30 组冻结对象的完整 Test7 结果','',
             '固定 7 段 15,985 帧。下表使用官方 COMBINED，HOTA 差值相对指定基线 29.529。RGB 行为本次 fresh 复现。配置顺序沿用预注册清单。','',
             '|配置|HOTA|DetA|AssA|IDF1|MOTA|IDSW|Δ HOTA|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,rows in data.items():
        r = rows['COMBINED']
        values = [f'{r[k]:.3f}' for k in keys[:-1]]+[str(int(r['IDSW'])),f"{r['HOTA']-29.529:+.3f}"]
        lines.append('|'+name+'|'+'|'.join(values)+'|')
    lines.extend(['','## 对齐效果的逐段方向','',
        '差值为左侧方法减去右侧对照。按序列计胜负，完全相同的序列从双侧精确符号检验剔除。七段来自有限场景，检验只描述方向，未校正多重比较，不能据此宣称模块显著。','',
        '|方法|对照|Δ COMBINED HOTA|胜|平|负|双侧 p|','|---|---|---:|---:|---:|---:|---:|'])
    for name,controls in [('SC_IR',['SC_RGB','SC_Gray','SC_roll','SC_missing']),
                          ('M1',['M1_RGB','M1_Gray','M1_roll','M1_missing']),
                          ('Full',['Full_RGB','Full_Gray','Full_roll','Full_missing','M2_RGB','M2_Gray',
                                   'M2_roll','M2_missing','M3_RGB','M3_Gray','M3_roll','M3_masked'])]:
        for other in controls:
            diff = [data[name][s]['HOTA']-data[other][s]['HOTA'] for s in seqs]
            pos,neg = sum(d>1e-10 for d in diff),sum(d< -1e-10 for d in diff)
            n = pos+neg
            pval = min(1.,2*sum(comb(n,k) for k in range(min(pos,neg)+1))/2**n)
            delta = data[name]['COMBINED']['HOTA']-data[other]['COMBINED']['HOTA']
            lines.append(f'|{name}|{other}|{delta:+.4f}|{pos}|{7-n}|{neg}|{pval:.5f}|')
    lines.extend(['','[配置与冻结](../matrix_dev/README.md) · [全部 47 项](metrics47.csv) · [原始 276 列](raw/) · [独立复核](independent_audit.json)'])
    (dest/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
