"""Generate paper tables exclusively from the published 47-metric CSVs."""
import csv
import json
from math import comb
from pathlib import Path

DOC=Path(__file__).resolve().parents[1]/'docs/fusion_research/mft_gpu5_final'
KEYS='HOTA DetA AssA IDF1 MOTA IDSW'.split()
HEAD='HOTA ↑|DetA ↑|AssA ↑|IDF1 ↑|MOTA ↑|IDSW ↓'
ALL='COMBINED'


def load(folder):
    rows={}
    with (DOC/folder/'metrics47.csv').open() as f:
        for r in csv.DictReader(f):
            rows.setdefault(r['model'],{})[r['seq']]=[float(r[k]) for k in KEYS]
    return rows


def numeric(row):
    return [f'{x:.3f}' for x in row[:-1]]+[str(int(row[-1]))]


def table(header,rows):
    lines=['|'+header+'|','|---|'+'---:|'*header.count('|')]
    for r in rows:
        assert len(r)==header.count('|')+1
        lines.append('|'+'|'.join(r)+'|')
    return '\n'.join(lines)


def compare(a,b):
    delta=[a[s][0]-b[s][0] for s in a if s!=ALL]
    w=sum(x>0 for x in delta)
    l=sum(x<0 for x in delta)
    p=min(1.,2*sum(comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
    return [f'{a[ALL][0]-b[ALL][0]:+.3f}',f'{w}/{len(delta)-w-l}/{l}',f'{p:.6g}']


def tables():
    t=load('.')
    old=load('../mft_four_gpu_v1/matrix_test')
    dev=load('validation_dev')
    full=t['Ours'][ALL]
    result={}
    prior={'SORT':[22.796,47.090,11.168,22.838,52.773,1081],
           'OC-SORT':[27.709,46.821,16.509,30.306,52.263,631],
           'BoT-SORT':[27.957,46.493,16.904,30.257,51.333,487],
           'HybridSORT':[29.985,49.623,18.207,31.010,50.924,784],
           'ByteTrack':[29.529,46.187,18.968,33.072,50.898,450],
           'PP':[32.496,49.854,21.278,36.481,52.940,653],
           '上一轮 minus_M1':old['minus_M1'][ALL],'**Ours**':full}
    result['main']=table('方法|'+HEAD+'|Δ HOTA vs ByteTrack',
        [[name,*numeric(row),f'{row[0]-29.529:+.3f}'] for name,row in prior.items()])
    result['seq']=table('序列|方法|'+HEAD+'|Δ HOTA',
        [[s,k,*numeric(t[k][s]),f'{t[k][s][0]-t["ByteTrack"][s][0]:+.3f}'] for s in t['Ours']
         for k in ['ByteTrack','Ours']])
    stages=['ByteTrack','SC','SC_Archive_Shape','Ours']
    labels=['ByteTrack','+ S+C','+ RGB Archive 与 Shape','+ 受保护双流（Ours）']
    result['steps']=table('递进|'+HEAD+'|较上一步 Δ HOTA',
        [[labels[i],*numeric(t[k][ALL]),f'{t[k][ALL][0]-t[stages[i-1]][ALL][0]:+.3f}' if i else '—']
         for i,k in enumerate(stages)])
    result['ablation']=table('移除项|'+HEAD+'|加入该项 Δ HOTA|加入该项 Δ IDSW',
        [[label,*numeric(t[k][ALL]),f'{full[0]-t[k][ALL][0]:+.3f}',f'{int(full[-1]-t[k][ALL][-1]):+d}']
         for label,k in zip(['SOC','ICH','CDG','Archive','Shape','碎片控制'],
                            ['no_SOC','no_ICH','no_CDG','no_archive','no_shape','no_fragment'])])
    modes={'Ours':'RGB + Pseudo-IR','Ours_rgb':'RGB + RGB','Ours_gray':'RGB + Gray',
           'Ours_roll':'RGB + IR-roll','Ours_missing':'IR-missing'}
    result['modes']=table('集合|输入|'+HEAD+'|对齐 IR 优势|胜/平/负|双侧 p',
        [[split,label,*numeric(a[k][ALL]),*(compare(a['Ours'],a[k]) if k!='Ours' else ['—']*3)]
         for split,a in [('Dev',dev),('Test7',t)] for k,label in modes.items()])
    result['paired']=table('集合|序列|对齐 IR HOTA|Δ vs 重复 RGB|Δ vs Gray|Δ vs roll|Δ vs missing',
        [[split,s,f'{v[0]:.3f}',*[f'{v[0]-a[k][s][0]:+.3f}' for k in modes if k!='Ours']]
         for split,a in [('Dev',dev),('Test7',t)] for s,v in a['Ours'].items() if s!=ALL])
    result['select']=table('集合|候选|'+HEAD,[[split,k,*numeric(v[ALL])]
        for split in ['train','dev'] for k,v in load('selection_'+split).items()])
    timings=json.loads((DOC/'online.json').read_text())['timings']
    result['time']=table('方法|平均 ms/帧|P95 ms/帧|FPS',
        [[name,*[f'{row[k]:.3f}' for k in ('mean_ms','p95_ms','fps')]] for name,row in timings.items()])
    return result


if __name__=='__main__':
    for key,value in tables().items():print(key,value,sep='\n')
