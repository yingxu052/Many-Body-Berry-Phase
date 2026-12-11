"""Move the two spatial branch cuts while retaining the original twist cycle.

Integer cochains A_mu on oriented bonds specify a cut. Adding a discrete
gradient displaces it without changing torus homology. At the four pi-twist
sectors this is exactly a local Z2 gauge transformation. At intermediate
angles we use the same normal exp(i angle) and pairing cos(angle) prescription.
"""
from pathlib import Path
import json
import numpy as np
from reproduce_free_fermion import SX,SY,SZ,Torus,twist_path
from gaussian_overlap import gaussian_berry

OUT=Path(__file__).resolve().parent


class SpatialCuts:
    def __init__(self,L=6,chi_x=None,chi_y=None):
        self.L=L;self.n=2*L*L
        self.cx=np.zeros((L,L),int) if chi_x is None else np.asarray(chi_x,int)
        self.cy=np.zeros((L,L),int) if chi_y is None else np.asarray(chi_y,int)
        self.mass=np.kron(np.eye(L*L),-SZ)
        self.onsite=np.kron(np.eye(L*L),-1j*SY/2)
        self.bonds=[]
        for axis,(hop,pair) in enumerate([(-SZ+1j*SX,1j*SZ/2),(-SZ+1j*SY,SZ/2)]):
            for y in range(L):
                for x in range(L):
                    xx,yy=((x+1)%L,y) if axis==0 else (x,(y+1)%L)
                    ax=int(axis==0 and x==L-1)+int(self.cx[y,x]-self.cx[yy,xx])
                    ay=int(axis==1 and y==L-1)+int(self.cy[y,x]-self.cy[yy,xx])
                    self.bonds.append((2*(x+L*y),2*(xx+L*yy),hop,pair,ax,ay))

    def matrix(self,m,delta,px=0.,py=0.):
        h=m*self.mass.copy();d=self.onsite.copy()
        for a,b,hop,pair,ax,ay in self.bonds:
            phi=ax*px+ay*py
            z=np.exp(1j*phi)
            h[a:a+2,b:b+2]+=z*hop
            h[b:b+2,a:a+2]+=z.conjugate()*hop.conj().T
            pair1=np.cos(phi)*pair
            d[a:a+2,b:b+2]+=pair1
            d[b:b+2,a:a+2]-=pair1.T
        d*=delta
        return np.block([[h,d],[d.conj().T,-h.conj()]])

    def endpoint_gauge(self,nx,ny):
        signs=np.repeat((-1.)**(nx*self.cx.ravel()+ny*self.cy.ravel()),2)
        return np.r_[signs,signs]


def cut_shapes(L=6):
    zero=np.zeros((L,L),int)
    one=zero.copy();one[1,L-1]=-1
    two=zero.copy();two[1:3,L-1]=-1
    jag=zero.copy();jag[1:4,L-1]=-1;jag[2,L-2]=-1
    yb=zero.copy();yb[L-1,2:4]=-1
    yj=zero.copy();yj[L-1,1:4]=-1;yj[L-2,1]=-1
    return {'straight':(zero,zero),'one_plaquette_x':(one,zero),
            'two_plaquettes_x':(two,zero),'both_bent':(two,yb),
            'both_jagged':(jag,yj)}


def verify_endpoints(torus):
    base=Torus(torus.L)
    worst=0.
    for nx,ny in [(0,0),(1,0),(1,1),(0,1)]:
        h=torus.matrix(-2,.25,nx*np.pi,ny*np.pi)
        g=torus.endpoint_gauge(nx,ny)
        expected=g[:,None]*base.matrix(-2,.25,nx*np.pi,ny*np.pi)*g[None,:]
        worst=max(worst,float(np.max(abs(h-expected))))
    assert worst<1e-12,worst
    return worst


def main():
    results=[]
    for name,(cx,cy) in cut_shapes().items():
        torus=SpatialCuts(6,cx,cy)
        residual=verify_endpoints(torus)
        for mass in [-5.,-2.]:
            matrices=[torus.matrix(mass,.25,*phi) for phi in twist_path(80)]
            r={'shape':name,'mass':mass,'delta':.25,'L':6,'steps':80,
                'endpoint_gauge_residual':residual,**gaussian_berry(matrices)}
            r['phase_over_pi']=r['phase']/np.pi
            results.append(r)
            print(json.dumps(r),flush=True)
    (OUT/'spatial_cut_results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()
