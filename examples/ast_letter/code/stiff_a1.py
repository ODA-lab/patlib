import numpy as np, hopt512 as M
from hshape import hessian
Uac,_=M.full(M.base)
for a in (1.0,):
    r=M.analyze(Uac,M.Zg,a,M.n,near_mm=6.0); Ue=a*a*Uac+M.MG*M.Zg
    Hm=hessian(Ue,tuple(r['idx']),M.H); w,v=np.linalg.eigh(Hm)
    print('a',a,'pos',r['pos_mm'],'eig/mg [1/mm]',np.round(w/M.MG*1e-3,1)); print(np.round(v,2))
    print('diag',np.round(np.diag(Hm)/M.MG*1e-3,1))
