import csv, re, collections, sys
rows=[(r['key'],int(r['size'])) for r in csv.DictReader(open(sys.argv[1],encoding='utf-8'))]
by_ext=collections.Counter(); by_mod=collections.Counter(); by_sub=collections.Counter(); n_ext=collections.Counter()
sub_mod=collections.defaultdict(collections.Counter); ses=set(); runs=collections.Counter()
for k,s in rows:
    p=k.split('/')
    ext=k.rsplit('.',1)[-1] if '.' in p[-1] else '(none)'
    by_ext[ext]+=s; n_ext[ext]+=1
    if len(p)>1 and p[1].startswith('sub-'):
        by_sub[p[1]]+=s
        m=re.search(r'_(eeg|ecg|emg|mov|events|channels|scans)\.(\w+)$',p[-1])
        if m:
            by_mod[m.group(1)+'.'+m.group(2)]+=s; sub_mod[p[1]][m.group(1)+'.'+m.group(2)]+=s
        if len(p)>2: ses.add(p[2])
        r=re.search(r'_run-(\d+)_eeg\.edf$',p[-1])
        if r: runs[p[1]]+=1
print('by ext (GB, n):',{e:(round(v/1e9,2),n_ext[e]) for e,v in by_ext.most_common()})
print('by modality (GB):',{e:round(v/1e9,2) for e,v in by_mod.most_common()})
print('sessions:',sorted(ses)[:10])
v=sorted(by_sub.values()); print('per-subject GB min/median/max:',round(v[0]/1e9,2),round(v[len(v)//2]/1e9,2),round(v[-1]/1e9,2))
rv=sorted(runs.values()); print('eeg runs per subject min/median/max, total:',rv[0],rv[len(rv)//2],rv[-1],sum(rv))
print('example keys:'); [print('  ',k,s) for k,s in rows if '/sub-001/' in k][:14]
print('non-subject keys:',[k for k,s in rows if not k.split('/')[1].startswith('sub-')][:30])
