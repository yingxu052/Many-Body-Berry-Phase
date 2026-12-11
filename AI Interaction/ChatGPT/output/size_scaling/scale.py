"""Physical relative phase by integrating from the straight lambda=0 anchor.
Use: python scale.py --size 50 --mass -2 --phi 12 --freq 16 --hom 4
All momenta on the finite torus are retained. Only the integrals are discretized.
"""
import argparse, os, json, time
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
from defect import _defect,SY,SZ
SX=np.array([[0,1],[1,0]])
D=.25
LAM=.1
def adj(x): return x.conj().swapaxes(-1,-2)
def trprod(a,b): return np.einsum('...ij,...ji->...',a,b)
def quad(n,a,b):
    x,w=np.polynomial.legendre.leggauss(n)
    return a+(x+1)*(b-a)/2,w*(b-a)/2
def bond(axis,ph,lam,der=0):
    hop=-SZ+1j*(SX,SY)[axis]
    pair=D*(1j,1)[axis]*SZ/2
    z=np.exp(1j*ph)
    f=np.cos(ph)+1j*lam*np.sin(ph)
    if der==1: z,f=1j*z,-np.sin(ph)+1j*lam*np.cos(ph)
    if der==2: z,f=0,1j*np.sin(ph)
    return np.block([[z*hop,f*pair],[-(f*pair).conj(),-(z*hop).conj()]])
def seam(t):
    zero=np.zeros((4,4),complex)
    return np.block([[zero,t],[adj(t),zero]])
def bulk(L,m,axis,trans,sites):
    # site order in the projected Green function starts with the two seam ends.
    coords=list(dict.fromkeys([L-1,0]+[r[axis] for r in sites]))
    indices=np.array([4*coords.index(r[axis])+i for r in sites for i in range(4)])
    tang=np.repeat([r[1-axis] for r in sites],4)
    p=2*np.pi*np.arange(L)/L
    k=p+trans/L
    onsite=np.block([[-m*SZ,-1j*D*SY/2],[1j*D*SY/2,m*SZ]])
    def hop(a,q):
        v=np.exp(1j*q[:,None,None])*bond(a,0,0)
        return v+adj(v)
    e,w=np.linalg.eigh(onsite+hop(axis,p)[None,:]+hop(1-axis,k)[:,None])
    phases=np.exp(1j*k[:,None]*tang)
    diff=(np.array(coords)[:,None]-coords)%L
    def evaluate(omega):
        inv=1/(1j*omega-e)
        def projected(weight):
            blocks=np.fft.ifft((w*weight[...,None,:])@adj(w),axis=1)
            return blocks[:,diff].transpose(0,1,3,2,4).reshape(L,4*len(coords),-1)
        return projected(inv),projected(inv**2)
    return evaluate,indices,phases

def dress_seam(g,h,change,idx=None):
    base=g[:,:8,:8]
    T=np.linalg.solve(np.eye(8)-change@base,np.broadcast_to(change,base.shape))
    left=g[:,:,:8]@T
    right=T@g[:,:8,:]
    return (g+left@g[:,:8,:],
            h+left@h[:,:8,:]+h[:,:,:8]@right+left@h[:,:8,:8]@right)
def setup(L,m,axis,trans,phis,ss,sw):
    chi=np.zeros((L,L),int)
    if axis==0:
        chi[1:4,L-1]=-1;chi[2,L-2]=-1
    else:
        chi[L-1,1:4]=-1;chi[L-2,1]=-1
    configs=[]
    for phi in phis:
        sites,V,Vp,weights=_defect(L,D,axis,trans,phi,chi,LAM)
        base=bond(axis,0,0)
        def params(lam):
            return seam(bond(axis,phi,lam)-base),seam(bond(axis,phi,lam,1))
        configs.append((V,Vp,weights,*params(LAM),seam(LAM*bond(axis,phi,0,2)),
                        [params(LAM*s) for s in ss]))
    return configs,bulk(L,m,axis,trans,sites)
def integrand(g,h,idx,phase,config,ss,sw):
    V,Vp,weights,change,dphi,dlam,lamconfigs=config
    # Forward-overlap curvature. Each transverse k contributes its trace.
    straight=0.
    for weight,(ch,dp) in zip(sw,lamconfigs):
        gs,hs=dress_seam(g[:,:8,:8],h[:,:8,:8],ch)
        straight-=weight*np.sum(trprod(dlam,gs@dp@hs-hs@dp@gs)).imag/4
    G,H=dress_seam(g,h,change)
    # Fourier project the two defect legs to real-space sites.
    def compress(M):
        return np.einsum('ki,kij,kj->ij',phase,M,phase.conj(),optimize=False)/len(phase)
    gl=compress(G[:,idx[:,None],idx]); hl=compress(H[:,idx[:,None],idx])
    left=G[:,idx,:8]; right=G[:,:8,idx]
    left2=H[:,idx,:8]; right2=H[:,:8,idx]
    b=compress(left@dphi@right)
    kdiff=compress(left@dphi@right2-left2@dphi@right)
    eye=np.eye(len(V))
    curv=0.
    for s,wt in zip(ss,sw):
        r=np.linalg.solve(eye-s*V@gl,eye)
        t=r@(s*V)
        l=eye+gl@t
        response=kdiff+b@t@hl-hl@t@b+s*(gl@Vp@l@hl-hl@r@Vp@gl)
        curv-=wt*trprod(r@V@l,response).imag/4
    gb=np.linalg.solve(eye-gl@V,gl)
    gauge=weights@np.diag(gb).real
    # All three have a common factor 1/pi from frequency integration.
    return np.array([straight,curv+gauge])/np.pi

def run(L,m,np_,nw,ns):
    start=time.monotonic()
    ss,sw=quad(ns,0,1)
    angles,aw=quad(np_,0,np.pi)
    z,zw=quad(nw,0,np.pi/2)
    legs={}
    for axis in (0,1):
        phis=angles+(np.pi if axis==0 else 0)
        for trans in (0,np.pi):
            configs,(ev,idx,phase)=setup(L,m,axis,trans,phis,ss,sw)
            result=np.zeros(2)
            for om,ow in zip(2*np.tan(z),zw*2/np.cos(z)**2):
                g,h=ev(om)
                for w,cfg in zip(aw,configs):
                    result+=ow*w*integrand(g,h,idx,phase,cfg,ss,sw)
            legs[str((axis,round(trans/np.pi)))]=result.tolist()
    # Both surviving legs enter as antiperiodic minus periodic.
    corr=sum(np.array(legs[str((a,1))])-legs[str((a,0))] for a in (0,1))
    straight=-corr[0]/np.pi
    bent=straight-corr[1]/np.pi
    data=dict(L=L,m=m,lam=LAM,phi=np_,freq=nw,hom=ns,straight_residual=straight,
              bent_residual=bent,legs=legs,seconds=time.monotonic()-start)
    folder=Path(__file__).parent/'data'
    folder.mkdir(exist_ok=True)
    (folder/f'{L}_{m}_{np_}_{nw}_{ns}.json').write_text(json.dumps(data))
    print(L,m,straight,bent,data['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['size','mass','phi','freq','hom']:p.add_argument('--'+name,type=int,required=True)
    a=p.parse_args();run(a.size,a.mass,a.phi,a.freq,a.hom)
