import sys, json, numpy as np, pybullet as p
sys.path.insert(0,'.')
import devtools as dt
tag, dev = sys.argv[1], sys.argv[2]
N=int(sys.argv[3]) if len(sys.argv)>3 else 12
FLAGS=sys.argv[4:]
dt.setup(dev)
import physics_engine_MULTI as pe, pyablate
pyablate.apply(pe, FLAGS)
D=json.load(open(f'/home/claude/w/runs/{tag}/final_gen.json'))
io=f'/home/claude/w/runs/{tag}/replay/'
REC={}
orig_step=pe.PyBulletWorld.step
def step(self, headless=True):
    orig_step(self, headless)
    pos,_=p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
    REC.setdefault('pos',[]).append(pos)
    REC.setdefault('targets',[]).append([self.last_motor_targets.get(k) for k in sorted(self.last_motor_targets)])
    REC['fires']=REC.get('fires',0)+sum(self.sensor_touches)
    REC.setdefault('neur',[]).append(float(np.sqrt(np.mean(np.square(self.neuron_state)))) if self.neuron_state else 0.0)
pe.PyBulletWorld.step=step
orig_act=pe.PyBulletWorld.actuate_joint
PASSIVE={'on':False}
def act(self,*a,**k):
    if PASSIVE['on']:
        self.last_motor_targets[a[0]]=a[1]; return
    return orig_act(self,*a,**k)
pe.PyBulletWorld.actuate_joint=act
order=sorted(range(60), key=lambda i:-D['fits'][i])[:N]
rows=[]
for i in order:
    bp=dt.build(D['genomes'][i][1],0.005,D['seeds'][i],io,i)
    if bp is None: continue
    REC.clear(); PASSIVE['on']=False
    r=dt.run_py(io,i,-10)
    pos=np.array(REC.get('pos',[[0,0,0]])); T=REC.get('targets',[])
    horiz=np.linalg.norm(pos[:,:2]-pos[0,:2],axis=1) if len(pos)>1 else np.zeros(1)
    tstd=[float(np.nanstd([t[j] for t in T[60:] if t and len(t)>j and t[j] is not None])) for j in range(len(T[-1]) if T and T[-1] else 0)]
    free_motor=sum(1 for j in bp[1] if j.motor and j.lower_limit!=j.upper_limit)
    row=dict(i=i,free_motor=free_motor,fit=round(r['fitness'],2),nb=len(bp[0]),motor=sum(j.motor for j in bp[1]),
             rigid=sum(j.lower_limit==j.upper_limit for j in bp[1]),
             disp_by_2s=round(float(horiz[min(120,len(horiz)-1)]/max(horiz[-1],1e-9)),2),
             last_move_step=int(np.max(np.nonzero(np.abs(np.diff(horiz))>1e-3)[0])) if np.any(np.abs(np.diff(horiz))>1e-3) else 0,
             max_base_z=round(float(pos[:,2].max()),2), start_base_z=round(float(pos[0,2]),2),
             target_std_after_1s=[round(x,4) for x in tstd], sensor_fires=REC.get('fires',0),
             neuron_rms_end=REC['neur'][-1] if REC.get('neur') else None)
    REC.clear(); PASSIVE['on']=True
    row['fit_passive']=round(dt.run_py(io,i,-10)['fitness'],2)
    rows.append(row); print(row, flush=True)
json.dump(rows,open(f'/home/claude/w/runs/{tag}/final_analysis_py.json','w'))
