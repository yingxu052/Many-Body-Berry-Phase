"""Reproduce the free-fermion calculation in Eqs. (A1)-(A3).

Units t=1, t1=1, Delta_p=Delta, Delta_s=Delta/2. The real-space
Fourier convention is a_r = sum_k exp(i k.r) a_k / sqrt(N).
Run with Python 3, numpy, scipy and matplotlib installed.
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.diag([1., -1.]).astype(complex)
OUT = Path(__file__).resolve().parent


def bloch(kx, ky, m, delta):
    kx, ky = np.broadcast_arrays(kx, ky)
    h = (-m-2*np.cos(kx)-2*np.cos(ky))[..., None, None]*SZ
    h = h - 2*np.sin(kx)[..., None, None]*SX - 2*np.sin(ky)[..., None, None]*SY
    hm = (-m-2*np.cos(kx)-2*np.cos(ky))[..., None, None]*SZ
    hm = hm + 2*np.sin(kx)[..., None, None]*SX + 2*np.sin(ky)[..., None, None]*SY
    d = -delta*(np.sin(kx)-1j*np.sin(ky))[..., None, None]*SZ - 1j*delta/2*SY
    return np.concatenate((np.concatenate((h,d),axis=-1),
        np.concatenate((d.swapaxes(-1,-2).conj(),-hm.conj()),axis=-1)),axis=-2)


def bulk_chern(m, delta, nk=60):
    """FHS determinant-link Chern number of the two negative BdG bands.

    Plaquette orientation +kx,+ky and links <u(k)|u(k+dk)>.
    The sign agrees with Fig. 2: nu_M=+2 at m=-2.
    """
    k = np.arange(nk)*2*np.pi/nk
    e, v = np.linalg.eigh(bloch(k[:,None], k[None,:], m, delta))
    w = v[...,:2]
    links=[]
    for axis in [0,1]:
        overlap = w.swapaxes(-1,-2).conj() @ np.roll(w,-1,axis=axis)
        z = np.linalg.det(overlap)
        links.append(z/np.abs(z))
    ux, uy = links
    flux = np.angle(ux*np.roll(uy,-1,axis=0)*np.roll(ux,-1,axis=1).conj()*uy.conj())
    return float(flux.sum()/(2*np.pi)), float(np.min(np.abs(e)))


def analytic_chern(m, delta, tol=1e-10):
    """Valid in plotted weak-pairing range 0 <= Delta <= .25."""
    s=delta/2
    masses = np.array([-4-m, -m, 4-m])
    if np.min(np.abs(np.abs(masses)-s)) < tol:
        return np.nan
    # Two Dirac-mass branches: each has Chern -sum chi sign(M)/2.
    return float(-sum(np.sum(np.array([1,-2,1])*np.sign(masses+q*s))/2 for q in [-1,1]))


class Torus:
    def __init__(self, L=6):
        self.L=L
        self.n=2*L*L
        self.mass=np.kron(np.eye(L*L),-SZ)
        self.h_bulk=np.zeros((self.n,self.n),complex)
        self.d_bulk=np.kron(np.eye(L*L),-1j*SY/2)
        self.h_seams=[]
        self.d_seams=[]
        for axis, (hop, pair) in enumerate([
                (-SZ+1j*SX, 1j*SZ/2),
                (-SZ+1j*SY, SZ/2)]):
            hs=np.zeros_like(self.h_bulk)
            ds=np.zeros_like(self.d_bulk)
            for x in range(L):
                for y in range(L):
                    a=2*(x+L*y)
                    xx,yy=( (x+1)%L,y ) if axis==0 else (x,(y+1)%L)
                    b=2*(xx+L*yy)
                    seam=(x==L-1) if axis==0 else (y==L-1)
                    target_h=hs if seam else self.h_bulk
                    target_d=ds if seam else self.d_bulk
                    target_h[a:a+2,b:b+2]+=hop
                    if not seam:
                        target_h[b:b+2,a:a+2]+=hop.conj().T
                    target_d[a:a+2,b:b+2]+=pair
                    target_d[b:b+2,a:a+2]-=pair.T
            self.h_seams.append(hs)
            self.d_seams.append(ds)

    def matrix(self,m,delta,px=0.,py=0.):
        h=self.h_bulk+m*self.mass
        d=self.d_bulk.copy()
        for phi,hs,ds in zip([px,py],self.h_seams,self.d_seams):
            z=np.exp(1j*phi)
            h=h+z*hs+z.conjugate()*hs.conj().T
            d=d+np.cos(phi)*ds
        d*=delta
        return np.block([[h,d],[d.conj().T,-h.conj()]])


def twist_path(steps=40):
    if steps%4:
        raise ValueError('steps must be divisible by 4')
    vertices=np.pi*np.array([[0,0],[1,0],[1,1],[2,1],[2,2]])
    return np.concatenate([np.linspace(a,b,steps//4,endpoint=False)
        for a,b in zip(vertices[:-1],vertices[1:])])


def verify_model():
    tor=Torus(6)
    rng=np.random.default_rng(741)
    worst={'hermiticity':0.,'particle_hole':0.,'fourier_spectrum':0.}
    for m,delta in [(-5.,0.),(-4.,.25),(-2.,.25)]:
        h=tor.matrix(m,delta,.31,.72)
        n=tor.n
        swapped=np.r_[np.arange(n,2*n),np.arange(n)]
        worst['hermiticity']=max(worst['hermiticity'],float(np.max(abs(h-h.conj().T))))
        worst['particle_hole']=max(worst['particle_hole'],float(np.max(abs(h.conj()[np.ix_(swapped,swapped)]+h))))
        for px,py in [(0,0),(np.pi,0),(np.pi,np.pi),(0,np.pi)]:
            h=tor.matrix(m,delta,px,py)
            kx=(2*np.pi*np.arange(6)+px)/6
            ky=(2*np.pi*np.arange(6)+py)/6
            e=np.linalg.eigvalsh(bloch(kx[:,None],ky[None,:],m,delta)).ravel()
            worst['fourier_spectrum']=max(worst['fourier_spectrum'],
                float(np.max(abs(np.linalg.eigvalsh(h)-np.sort(e)))))
    assert max(worst.values())<1e-10, worst
    return worst


def berry_loop(m,delta,L=6,steps=40,save_spectrum=False):
    """Appendix-B Gaussian Wilson loop (Berry phase modulo pi).

    The determinant of occupied-BdG overlaps is the square of the physical
    Gaussian overlap around the closed loop. Return the principal half-angle;
    phases differing by pi need the independent Pfaffian calculation.
    A parity change at a corner invalidates adiabatic ground-state evolution.
    """
    tor=Torus(L)
    frames=[]
    spectra=[]
    parities=[]
    for j,(px,py) in enumerate(twist_path(steps)):
        e,v=np.linalg.eigh(tor.matrix(m,delta,px,py))
        frames.append(v[:,:tor.n])
        spectra.append(e)
        if j%(steps//4)==0:
            p=v[:,tor.n:]
            u,w=p[:tor.n],p[tor.n:]
            bog=np.block([[u,w.conj()],[w,u.conj()]])
            parities.append(int(np.linalg.slogdet(bog)[0].real < 0))
    angles=[]
    logabs=[]
    for a,b in zip(frames,frames[1:]+frames[:1]):
        sign,la=np.linalg.slogdet(a.conj().T @ b)
        angles.append(np.angle(sign))
        logabs.append(la/2)
    gap=float(np.min(np.abs(spectra)))
    adiabatic=(len(set(parities))==1 and gap>1e-9 and min(logabs)>-20)
    # Express the modulo-pi result on [0,1) in units of pi, rounding at endpoints.
    phase=(sum(angles)/(2*np.pi))%1
    if min(phase,1-phase)<1e-8:
        phase=0.
    result=dict(berry_mod_pi=phase if adiabatic else None,
                min_sampled_gap=gap,min_overlap=float(np.exp(min(logabs))),
                corner_parity=parities,adiabatic_sampled=adiabatic)
    if save_spectrum:
        result['spectrum']=np.asarray(spectra)
    return result


def run_scan():
    import csv
    start=time.time()
    checks=verify_model()
    rows=[]
    # Extra points around the narrow odd-Chern wedge supplement the regular mesh.
    deltas=np.linspace(0,.25,21)
    for delta in deltas:
        masses=np.unique(np.r_[np.linspace(-5,-2,41),
            [-4-delta*.75,-4-delta*.25,-4+delta*.25,-4+delta*.75] if delta>0 else [-4]])
        for m in masses:
            nu=analytic_chern(m,delta)
            if np.isnan(nu):
                continue
            numerical,gap=bulk_chern(m,delta,nk=60)
            assert abs(numerical-nu)<1e-6,(m,delta,numerical,nu)
            result=berry_loop(m,delta)
            valid=result['adiabatic_sampled']
            assert valid==(int(nu)%2==0),(m,delta,nu,result)
            if valid:
                expected=(nu/4)%1
                err=abs((result['berry_mod_pi']-expected+.5)%1-.5)
                assert err<1e-6,(m,delta,nu,result)
            rows.append(dict(m_over_t=float(m),delta_over_t=float(delta),
                chern=numerical,bulk_mesh_gap=gap,
                berry_over_pi_mod_1=result['berry_mod_pi'],
                twist_sampled_gap=result['min_sampled_gap'],
                min_neighbor_overlap=result['min_overlap'],
                corner_parity=''.join(map(str,result['corner_parity']))))
        print(f'Delta={delta:.4f}: {len(rows)} points, elapsed {time.time()-start:.1f}s',flush=True)
    with (OUT/'phase_diagram_data.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    checks.update(points=len(rows),nk=60,L=6,path_steps=40,elapsed_seconds=time.time()-start)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scan',action='store_true')
    args=parser.parse_args()
    if args.scan:
        run_scan()
    else:
        print(json.dumps(verify_model(),indent=2))
        for m in [-5,-4,-2]:
            print(m,bulk_chern(m,.25),berry_loop(m,.25))
