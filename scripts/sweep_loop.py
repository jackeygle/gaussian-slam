import pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from gslam.metrics import ate_rmse
from gslam.posegraph import optimise, spread, tracking_edges
V={"tight.003 loose.05 loop.02":(.003,.05,.02),"tight.003 all":(.003,.003,.02),"tight.002 loose.05 loop.02":(.002,.05,.02),"tight.001 loose.05":(.001,.05,.02),"tight.003 loose.02":(.003,.02,.02),"tight.005 loose.05":(.005,.05,.02)}
def job(a):
    run,(k,(t,l,o))=a; z=np.load(run/"trajectory.npz"); est,gt=z["est"].astype(float),z["gt"]; fr,E=pickle.load(open(run/"edges.pkl","rb"))
    X,_=optimise(est[fr],tracking_edges(est[fr],E,t,l)+[(i,j,T,o) for i,j,T,_ in E]); return run.name,k,100*ate_rmse(est,gt)[0],100*ate_rmse(spread(est,fr,X),gt)[0]
if __name__=="__main__":
    runs=sorted(Path("results/final").glob("*_s?"))
    with Pool(32) as p: R=p.map(job,[(r,v) for r in runs for v in V.items()],chunksize=1)
    print("%-28s %6s  "%("run","before"),*[f"{k:>28s}" for k in V])
    for r in runs: print("%-28s %6.2f  "%(r.name,[x[2] for x in R if x[0]==r.name][0]),*["%28.2f"%x[3] for x in R if x[0]==r.name])
