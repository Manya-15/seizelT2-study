import sys, glob, pyedflib, numpy as np, collections
seen=collections.Counter()
for f in sorted(glob.glob(sys.argv[1]+'/sub-*/*.edf')):
    r=pyedflib.EdfReader(f)
    try:
        labs=r.getSignalLabels(); fs=[r.getSampleFrequency(i) for i in range(r.signals_in_file)]
        key=(f.split('_')[-1], tuple(labs), tuple(fs), tuple(r.getPhysicalDimension(i) for i in range(r.signals_in_file)))
        seen[key]+=1
        if seen[key]==1 or 'sub-090' in f:
            print(f[-34:], 'start',r.getStartdatetime(), 'dur_s',r.getFileDuration(), 'labels',labs,'fs',fs, 'dim',key[3], 'patient',repr(r.getPatientCode()), repr(r.getPatientAdditional()),'rec',repr(r.getRecordingAdditional()), 'annots',len(r.readAnnotations()[0]))
    finally: r.close()
print('--- distinct layouts'); [print(n,k) for k,n in seen.items()]
f=sorted(glob.glob(sys.argv[1]+'/sub-004/*eeg.edf'))[0]; r=pyedflib.EdfReader(f); x=r.readSignal(0); r.close()
print('sub-004 eeg ch0: n',x.size,'std',round(float(x.std()),2),'min',round(float(x.min()),1),'max',round(float(x.max()),1),'frac zero',round(float((x==0).mean()),4))
