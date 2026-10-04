import sys, json, numpy as np, os
sys.path.insert(0,'.')
import devtools as dt
tag, dev = sys.argv[1], sys.argv[2]
dt.setup(dev)
D=json.load(open(f'/home/claude/w/runs/{tag}/final_gen.json'))
io=f'/home/claude/w/runs/{tag}/replay/'
order=sorted(range(60), key=lambda i:-D['fits'][i])[:15]
def pe0(i):
    return sum(6*p[4]**3*10*(p[2]-p[4]) for p in ([float(x) for x in l.split(',')] for l in open(f'{io}b_bf_{i}.dat')))
rows=[]
for i in order:
    bp=dt.build(D['genomes'][i][1], 0.005, D['seeds'][i], io, i)
    if bp is None: continue
    row={'i':i,'fit_logged':D['fits'][i],'nb':len(bp[0]),'motor':sum(j.motor for j in bp[1]),'rigid':sum(j.lower_limit==j.upper_limit for j in bp[1]),'E0':pe0(i)}
    for name,fl in [('base',[]),('nomotor',['--no-motor']),('nolinked',['--no-linked-collide'])]:
        r=dt.run_legacy(io,i,-10,flags=fl,trace='/tmp/tra.csv')
        a=np.loadtxt('/tmp/tra.csv',delimiter=',',ndmin=2)
        row[name]=round(r['fitness'],1); row[name+'_Emax/E0']=round(float((a[:,4]+a[:,5]).max()/max(row['E0'],1)),1)
        row[name+'_sensorfires']=r['sensor_fires']
    rows.append(row); print(row, flush=True)
json.dump(rows,open(f'/home/claude/w/runs/{tag}/final_analysis.json','w'))
