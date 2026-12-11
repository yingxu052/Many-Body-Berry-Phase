"""Stream occupied BdG frames, reuse shared legs, compare two gauges and meshes."""
import argparse
import csv
from pathlib import Path
import numpy as np
from simulate import model, references, excursion, wrap

C=[(0,0),(1,0),(1,1),(2,1),(2,2)]
R=[(0,0),(1,0),(2,0),(2,1),(2,2)]

def phase_det(a,b):
    phase,_=np.linalg.slogdet(a.conj().T@b)
    if phase==0:
        raise ArithmeticError('Singular overlap')
    return phase

def leg(matrix, refs, a,b,rho,steps):
    last={}
    accum=np.zeros((3,2))
    largest=np.zeros((3,2))
    gap=np.inf
    for k in range(steps+1):
        x,y=np.array(a)+(np.array(b)-a)*k/steps
        e,v=np.linalg.eigh(matrix(np.pi*x,np.pi*y,rho*excursion(x,y)))
        n=len(e)//2
        gap=min(e[n],gap)
        v=np.ascontiguousarray(v[:,:n])
        r=np.array([phase_det(ref,v) for ref in refs])
        for i,stride in enumerate((4,2,1)):
            if k%stride: continue
            if k:
                u,s=last[i]
                angles=np.angle(phase_det(u,v)*s*r.conj())
                accum[i]-=.5*angles
                largest[i]=np.maximum(largest[i],np.abs(angles))
            last[i]=(v,r)
    return accum,largest,gap

def main(mass,steps):
    matrix=model(10,mass)
    refs=references(matrix(0,0))
    cache={}
    def path(vertices,rho):
        result=[]
        for a,b in zip(vertices,vertices[1:]):
            strength=rho if (a,b)==((1,1),(2,1)) else 0
            key=(a,b,strength)
            if key not in cache:
                cache[key]=leg(matrix,refs,a,b,strength,steps)
                print('completed',mass,key,flush=True)
            result.append(cache[key])
        return sum(row[0] for row in result),np.maximum.reduce([row[1] for row in result]),min(row[2] for row in result)
    rr,mr,gr=path(R,0)
    dest=Path(__file__).with_name(f'results_L10_m{mass}.csv')
    with dest.open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow('L m rho links_per_pi physical_C_over_pi physical_R_over_pi relative_over_pi min_sampled_gap_C min_sampled_gap_R chart2_C_over_pi chart2_R_over_pi max_chart_link_angle_rad'.split())
        for rho in (0,.5,1,2):
            cc,mc,gc=path(C,rho)
            for i,stride in enumerate((4,2,1)):
                writer.writerow([10,mass,rho,steps//stride,wrap(cc[i,0])/np.pi,wrap(rr[i,0])/np.pi,wrap(cc[i,0]-rr[i,0])/np.pi,gc,gr,wrap(cc[i,1])/np.pi,wrap(rr[i,1])/np.pi,max(*mc[i],*mr[i])])
            out.flush()
            print(rho,wrap(cc[-1]-rr[-1])/np.pi,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mass',type=int)
    parser.add_argument('--steps',type=int,default=256)
    args=parser.parse_args()
    main(args.mass,args.steps)
