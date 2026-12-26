"""Segment human recordings into causal observation sequences, offline only."""
import gzip,io,os,json,hashlib,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=Path(os.environ.get("CRAFTPILOT_INSTANCE",r"D:\H\soft\pcl2\.minecraft\versions\26.2-CraftPilot-Smart"))/'CraftPilotMemory'/'demonstrations'
def segments(path):
    topic=None;last=-1;bag={};scene={};history=[];events=[];n=0
    with path.open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            t=r['tick'];d=r['data'];k=r['type']
            if not isinstance(t,int) or t<last:raise ValueError('unordered')
            last=t
            if k=='start':
                if topic or d.get('schema')!=1 or d.get('source')!='human':raise ValueError('invalid source')
                topic=d['topic']
            elif k=='end':
                if not topic or d['frames']!=n or d['reason'] not in ('manual','time_limit','session_change') or f.read(1):raise ValueError('incomplete')
                return
            elif not topic:raise ValueError('missing header')
            elif k=='gap':history=[];events=[];bag={};scene={}
            elif k=='inventory':
                if not d['reset']:
                    delta={item:d['items'].get(item,0)-bag.get(item,0) for item in set(d['items'])|set(bag)}
                    events.append(dict(tick=t,kind='bag_change',delta={k:v for k,v in delta.items() if v},menu=d['menu']))
                bag=d['items']
            elif k in ('craftPreview','blockGone'):events.append(dict(tick=t,kind=k,detail=d))
            elif k=='frame':
                n+=1
                if d['resume']:history=[];scene={}
                if 'drops' in d:scene=dict(tick=t,drops=d['drops'],neighbors=d['neighbors'])
                point=dict(tick=t,frame=d,bag=bag,nearby=scene if not d['menu'] and t-scene.get('tick',-100)<=8 else {})
                # No game judgement and no guessed task label: predict subsequent observable controls.
                if len(history)>=4 and 0<t-history[-1]['tick']<=5:
                    yield dict(topic=topic,history=history[-8:],next=dict(tick=t,keys=d['keys'],slot=d['slot'],menu=d['menu'],tool=d['tool']),observed=events)
                events=[];history=history[-7:]+[point]
    raise ValueError('no closing record')
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--dir',type=Path,default=DEFAULT)
    directory=cli.parse_args().dir
    if directory==DEFAULT and not directory.is_dir():directory=ROOT/"data/human"
    out=ROOT/'data'/'processed';count=0
    for src in sorted(directory.glob('*.jsonl')):
        if src.is_symlink():continue
        out.mkdir(exist_ok=True,parents=True)
        label=hashlib.sha256(src.name.encode()).hexdigest()[:16]
        tmp=out/(label+'.tmp');target=out/(label+'.jsonl.gz')
        try:
            n=0
            with tmp.open('wb') as raw, gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz, io.TextIOWrapper(gz,encoding='utf8',newline='\n') as f:
                for sample in segments(src):
                    sample['session']=label
                    f.write(json.dumps(sample,ensure_ascii=False,separators=(',',':'))+'\n');n+=1
            if n:tmp.replace(target);count+=n;print(src.name,n)
            else:tmp.unlink(missing_ok=True)
        except (ValueError,KeyError,TypeError,OSError) as e:
            tmp.unlink(missing_ok=True);print('跳过录制中或不完整的文件',src.name,str(e))
    print('本机时序样本',count,'未更新模型')
if __name__=='__main__':main()
