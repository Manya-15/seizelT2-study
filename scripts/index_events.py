import csv, re, collections, sys, json
from pathlib import Path
raw=Path(sys.argv[1]); out=Path(sys.argv[2]); out.parent.mkdir(parents=True,exist_ok=True)
man={}
for r in csv.DictReader(open('manifest/manifest.csv',encoding='utf-8')):
    m=re.search(r'(sub-\d+)_ses-01_task-szMonitoring_run-(\d+)_(eeg|ecg|emg|mov)\.edf$',r['key'])
    if m: man[(m.group(1),int(m.group(2)),m.group(3))]=int(r['size'])
rows=[]; runs=[]
for f in sorted(raw.glob('sub-*/*_events.tsv')):
    sub=f.parent.name; run=int(re.search(r'run-(\d+)',f.name).group(1))
    ev=list(csv.DictReader(open(f,encoding='utf-8'),delimiter='\t'))
    rd=float(ev[0]['recordingDuration']) if ev else float('nan'); dt=ev[0]['dateTime'] if ev else ''
    runs.append(dict(sub=sub,run=run,rec_dur=rd,dateTime=dt,n_rows=len(ev),**{m:man.get((sub,run,m),0) for m in ('eeg','ecg','emg','mov')}))
    for e in ev: rows.append(dict(sub=sub,run=run,**e))
cols=['sub','run','onset','duration','eventType','lateralization','localization','vigilance','confidence','channels','dateTime','recordingDuration']
with open(out,'w',newline='',encoding='utf-8') as fh:
    w=csv.DictWriter(fh,cols,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
with open(out.with_name('runs.csv'),'w',newline='',encoding='utf-8') as fh:
    w=csv.DictWriter(fh,list(runs[0])); w.writeheader(); w.writerows(runs)
C=collections.Counter
print('runs:',len(runs),'events rows:',len(rows),'empty event files:',sum(r['n_rows']==0 for r in runs))
print('eventType:',C(r['eventType'] for r in rows).most_common(40))
sz=[r for r in rows if r['eventType'].startswith('sz')]; print('seizures (sz*):',len(sz))
bck=[r for r in rows if r['eventType']=='bckg']; print('bckg rows:',len(bck))
print('dateTime distinct:',C(r['dateTime'] for r in runs).most_common(8), 'n distinct',len(set(r['dateTime'] for r in runs)))
print('channels (sz):',C(r['channels'] for r in sz).most_common(15))
print('vigilance (sz):',C(r['vigilance'] for r in sz).most_common(10))
print('confidence (sz):',C(r['confidence'] for r in sz).most_common(10))
print('lateralization (sz):',C(r['lateralization'] for r in sz).most_common(10))
d=sorted(float(r['duration']) for r in sz); print('sz duration s min/med/mean/max:',d[0],d[len(d)//2],round(sum(d)/len(d),1),d[-1])
neg=[r for r in rows if float(r['duration'])<0]; print('negative durations:',len(neg),C(r['eventType'] for r in neg))
ps=C(r['sub'] for r in sz); hrs=collections.defaultdict(float); gb=collections.defaultdict(float)
for r in runs:
    hrs[r['sub']]+=r['rec_dur']/3600 if r['rec_dur']==r['rec_dur'] else 0; gb[r['sub']]+=(r['eeg']+r['ecg']+r['emg']+r['mov'])/1e9
print('total hours:',round(sum(hrs.values())),'subjects:',len(hrs),'with >=1 sz:',len(ps),'>=3:',sum(v>=3 for v in ps.values()),'>=5:',sum(v>=5 for v in ps.values()))
tr=[s for s in hrs if int(s[4:])<=96]; te=[s for s in hrs if int(s[4:])>96]
print('train subs',len(tr),'sz',sum(ps[s] for s in tr),'h',round(sum(hrs[s] for s in tr)),'| test subs',len(te),'sz',sum(ps[s] for s in te),'h',round(sum(hrs[s] for s in te)))
nomod=[(r['sub'],r['run']) for r in runs if not(r['ecg'] and r['emg'] and r['mov'])]; print('runs missing a non-EEG signal:',len(nomod),'in subjects',sorted(set(s for s,_ in nomod))[:30])
print('per-subject: sub nsz hours GB runs')
nr=C(r['sub'] for r in runs)
for s in sorted(hrs): print(s,ps[s],round(hrs[s],1),round(gb[s],2),nr[s],sep='\t')
