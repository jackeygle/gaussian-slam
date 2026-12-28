import os, sys, json, pickle
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
from gslam.data import TUM
from gslam.posegraph import match_edges
cv2.setNumThreads(1); s=sys.argv[1]; data=TUM("data/tum/"+s)
with Pool(len(os.sched_getaffinity(0))) as pool:
    for run in sorted(Path("results/final").glob(s+"_s?")):
        z=np.load(run/"trajectory.npz"); est,gt=z["est"].astype(float),z["gt"]
        lost=set(json.loads((run/"metrics.json").read_text())["lost_frames"])
        fr=np.array([i for i in range(0,len(est),5) if i not in lost])
        E,_=match_edges(data,fr,est,data.K,"walking" in s,pool=pool)
        pickle.dump((fr,E),open(run/"edges.pkl","wb"))
        def err(P,T,a,b): return 100*np.linalg.norm((np.linalg.inv(P[fr[b]])@P[fr[a]]@np.linalg.inv(T))[:3,3])
        far=[e for e in E if e[1]-e[0]>60]; near=[e for e in E if e[1]-e[0]<=3]
        q=lambda v:np.round(np.percentile(v,[50,75,90]),1).tolist() if len(v) else None
        print(f"DIAG {run.name} loops: disagree with trajectory {q([err(est,e[2],e[0],e[1]) for e in far])} cm, true edge error {q([err(gt,e[2],e[0],e[1]) for e in far])} | neighbours: disagree {q([err(est,e[2],e[0],e[1]) for e in near])}, true error {q([err(gt,e[2],e[0],e[1]) for e in near])}")
        if s=="fr1_room":
            have=np.zeros(len(fr)-1,int)
            for a,b,*_ in E: have[a:b]+= (b-a<=3)
            print("  steps with no neighbour edge at frames",fr[:-1][have==0].tolist())
            step=[err(est,np.linalg.inv(gt[fr[k+1]])@gt[fr[k]],k,k+1) for k in range(len(fr)-1)]
            print("  steps where tracking is off by >3 cm:",[(int(fr[k]),round(step[k],1),int(have[k])) for k in np.nonzero(np.array(step)>3)[0]])
