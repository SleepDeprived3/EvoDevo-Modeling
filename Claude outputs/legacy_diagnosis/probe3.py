import sys, json, os, shutil, numpy as np, subprocess
sys.path.insert(0,'.')
import devtools as dt
variant=sys.argv[1]
io=f'/home/claude/w/io_probe_{variant}/'
io0=f'/home/claude/w/io_probe_{variant}_rigid0/'
os.makedirs(io0, exist_ok=True)
for f in os.listdir(io):
    if f.startswith('j_bf_'):
        L=[]
        for line in open(io+f):
            p=line.strip().split(',')
            if p[9]==p[10]: p[9]=p[10]='0.0'
            L.append(','.join(p))
        open(io0+f,'w').write('\n'.join(L)+'\n')
    elif f.endswith('.dat') and not f.startswith('sim_'):
        shutil.copy(io+f, io0+f)
def energy(trace):
    a=np.loadtxt(trace, delimiter=',', usecols=(4,5), ndmin=2)
    E=a[:,0]+a[:,1]
    return float(E.max()), float(E[-1])
def pe0(i, d):
    pe=0
    for line in open(f'{d}b_bf_{i}.dat'):
        p=[float(x) for x in line.split(',')]
        pe+=6*p[4]**3*10*(p[2]-p[4])
    return pe
R=json.load(open(f'/home/claude/w/probe_{variant}.json'))
rows=[]
for r in R:
    if not r: continue
    i=r['i']; row={'i':i,'nb':r['nb'],'E0':pe0(i,io)}
    for name,d,flags in [('base',io,[]),('nomotor',io,['--no-motor']),('nolinked',io,['--no-linked-collide']),('rigid0',io0,[]),('nolinked_nomotor',io,['--no-linked-collide','--no-motor'])]:
        res=dt.run_legacy(d,i,-10,flags=flags,trace='/tmp/tr.csv')
        Emax,Eend=energy('/tmp/tr.csv')
        row[name]=res['fitness']; row[name+'_Egain']=Emax/max(row['E0'],1e-6)
    rows.append(row)
json.dump(rows,open(f'/home/claude/w/probe3_{variant}.json','w'))
import statistics as st
for k in ['base','nomotor','nolinked','rigid0','nolinked_nomotor']:
    f=[r[k] for r in rows]; g=[r[k+'_Egain'] for r in rows]
    print(f"{k:18s} mean fit {np.mean(f):7.2f} median {np.median(f):6.2f} max {max(f):6.1f} | median Emax/E0 {np.median(g):7.2f}  frac(Emax>2*E0) {np.mean([x>2 for x in g]):.2f}")
