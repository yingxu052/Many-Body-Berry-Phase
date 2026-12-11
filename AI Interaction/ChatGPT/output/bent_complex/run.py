"""Run with python run.py MASS LAMBDA [--size L] [--steps N], t=1."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lattice_bond'))
from simulate import DP, DS, X, Y, Z, nambu, references, wrap, model
from large import C, R, leg

def cut_model(L,m,lam,straight=False):
    sx={(L-1,1),(L-1,2),(L-1,3),(L-2,2)}
    sy={(1,L-1),(2,L-1),(3,L-1),(1,L-2)}
    if straight:
        sx,sy=set(),set()
    groups={}
    counts=np.zeros((2,2),int)
    n=2*L**2
    for y in range(L):
        for x in range(L):
            r=(x,y)
            for axis in range(2):
                xp=(x+(axis==0))%L
                yp=(y+(axis==1))%L
                rp=(xp,yp)
                ax=int(x==L-1 and axis==0)-int(r in sx)+int(rp in sx)
                ay=int(y==L-1 and axis==1)-int(r in sy)+int(rp in sy)
                assert abs(ax)+abs(ay)<=1
                for a,v in enumerate((ax,ay)):
                    if v: counts[a,int(v<0)]+=1
                key=(ax,ay)
                if key not in groups:
                    groups[key]=[np.zeros((n,n),complex) for _ in range(2)]
                h,d=groups[key]
                i=2*(L*y+x)
                j=2*(L*yp+xp)
                ij=np.s_[i:i+2,j:j+2]
                h[ij]+=-Z+1j*(X,Y)[axis]
                d[ij]+=DP/2*(1j,1)[axis]*Z
    assert np.all(counts==([L,0] if straight else [L+2,2]))
    static=nambu(np.kron(np.eye(L*L),-m*Z),np.kron(np.eye(L*L),-1j*DS*Y))
    coeff=np.zeros((4,2*n,2*n),complex)
    for (ax,ay),(h,d) in groups.items():
        pair=d-d.T
        even=nambu(h+h.conj().T,pair)
        if ax==ay==0:
            static+=even
            continue
        j=0 if ax else 2
        coeff[j]+=even
        coeff[j+1]+=(ax+ay)*nambu(1j*(h-h.conj().T),1j*lam*pair)
    def matrix(x,y,unused=0):
        return static+np.cos(x)*coeff[0]+np.sin(x)*coeff[1]+np.cos(y)*coeff[2]+np.sin(y)*coeff[3]
    assert np.allclose(matrix(0,0),model(L,m)(0,0))
    return matrix

def run(L,m,lam,N,straight=False):
    matrix=cut_model(L,m,lam,straight)
    refs=references(matrix(0,0))
    cache={}
    def path(vertices):
        legs=[]
        for a,b in zip(vertices,vertices[1:]):
            if (a,b) not in cache:
                cache[a,b]=leg(matrix,refs,a,b,0,N)
            legs.append(cache[a,b])
        return sum(z[0] for z in legs),min(z[2] for z in legs)
    c,gc=path(C)
    r,gr=path(R)
    dest=Path(__file__).with_name(('straight_' if straight else '')+f'L{L}_m{m}_lambda{lam:g}.csv')
    with dest.open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow('L m lambda links_per_pi C_over_pi R_over_pi relative_over_pi chart2_C_over_pi chart2_R_over_pi min_sampled_gap_C min_sampled_gap_R'.split())
        for i,stride in enumerate((4,2,1)):
            row=[L,m,lam,N//stride,wrap(c[i,0])/np.pi,wrap(r[i,0])/np.pi,wrap(c[i,0]-r[i,0])/np.pi,wrap(c[i,1])/np.pi,wrap(r[i,1])/np.pi,gc,gr]
            w.writerow(row)
            print(row,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mass',type=int)
    p.add_argument('lam',type=float)
    p.add_argument('--size',type=int,default=10)
    p.add_argument('--steps',type=int,default=256)
    p.add_argument('--straight',action='store_true')
    a=p.parse_args()
    run(a.size,a.mass,a.lam,a.steps,a.straight)
