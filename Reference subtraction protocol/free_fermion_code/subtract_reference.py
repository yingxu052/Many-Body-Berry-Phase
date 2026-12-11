"""Subtract noninterleaved full-cut cycles from the interleaved twist cycle.

Keep both spatial cuts fixed. The crossing protocol interleaves their two
pi-twist operations, X Y X Y. The reference completes X X and then Y Y.
Each cut undergoes the same oriented 0->2pi twist. On the twist torus the
reference is the concatenation of two closed loops based at (0,0).
"""
from pathlib import Path
import argparse
import json
import numpy as np
from spatial_cut_deformation import SpatialCuts,cut_shapes
from reproduce_free_fermion import twist_path
from gaussian_overlap import gaussian_berry

OUT=Path(__file__).resolve().parent


def protocols(steps=160):
    if steps%4:raise ValueError('steps must be divisible by four')
    phi=np.arange(steps//2)*4*np.pi/steps
    zero=np.zeros_like(phi)
    x=np.column_stack([phi,zero]);y=np.column_stack([zero,phi])
    return {'crossing':twist_path(steps),'x_only':x,'y_only':y,
            'reference':np.concatenate([x,y+np.array([2*np.pi,0])])}


def signed_difference(*phases):
    return float(np.angle(np.exp(1j*(phases[0]-sum(phases[1:])))))


def compute(m=-2.,delta=.25,L=6,shape='both_jagged',steps=160,
            concatenate_check=False,background=(0,0)):
    cx,cy=cut_shapes(L)[shape]
    torus=SpatialCuts(L,cx,cy)
    paths=protocols(steps)
    paths={key:path+np.pi*np.asarray(background) for key,path in paths.items()}
    data={}
    for key in ['crossing','x_only','y_only']+(['reference'] if concatenate_check else []):
        result=gaussian_berry([torus.matrix(m,delta,*p) for p in paths[key]])
        data[key]=result
    connected=signed_difference(data['crossing']['phase'],data['x_only']['phase'],data['y_only']['phase'])
    phase_ref=float(np.angle(np.exp(1j*(data['x_only']['phase']+data['y_only']['phase']))))
    r=dict(m=m,delta=delta,L=L,shape=shape,steps=steps,background=list(background),
           crossing_over_pi=data['crossing']['phase']/np.pi,
           x_only_over_pi=data['x_only']['phase']/np.pi,
           y_only_over_pi=data['y_only']['phase']/np.pi,
           reference_over_pi=phase_ref/np.pi,subtracted_over_pi=connected/np.pi,
           minimum_gap=min(x['minimum_gap'] for x in data.values()),diagnostics=data)
    if concatenate_check:
        error=signed_difference(data['reference']['phase'],phase_ref)
        assert abs(error)<1e-10,error
        r['concatenation_phase_residual']=error
    return r


def four_backgrounds(m=-2.,delta=.25,L=6,shape='both_jagged',steps=160):
    """Matched subtraction in all four pi-flux backgrounds, with lifted phases.

    Each difference is a clockwise pi-by-pi rectangle Wilson phase. The four
    rectangles tile the twist torus. Choose the branch of each difference
    continuously near 0 (trivial) or -pi/2 (topological), as in the tested
    parameter range. The sum measures the integer Chern number; its average
    is consequently fixed to -pi*C_twist/2. It is an additional sector average,
    not a claim that one subtracted loop is already quantized.
    """
    rows=[compute(m=m,delta=delta,L=L,shape=shape,steps=steps,background=b)
          for b in [(0,0),(1,0),(0,1),(1,1)]]
    average=sum(r['subtracted_over_pi'] for r in rows)/4
    return dict(m=m,delta=delta,L=L,shape=shape,steps=steps,
                average_over_pi=average,twist_chern=-2*average,backgrounds=rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,nargs='+',default=[80,160,320,640])
    parser.add_argument('--sizes',type=int,nargs='+',default=[6])
    parser.add_argument('--shapes',nargs='+',default=['straight','both_jagged'])
    parser.add_argument('--output',default='reference_subtraction.json')
    parser.add_argument('--four-backgrounds',action='store_true')
    args=parser.parse_args()
    rows=[]
    for L in args.sizes:
        for shape in args.shapes:
            for m in [-5.,-2.]:
                for N in args.steps:
                    if args.four_backgrounds:
                        r=four_backgrounds(m=m,L=L,shape=shape,steps=N)
                    else:
                        r=compute(m=m,L=L,shape=shape,steps=N,concatenate_check=N==args.steps[0])
                    rows.append(r)
                    print(json.dumps({k:v for k,v in r.items() if k not in ['diagnostics','backgrounds']}),flush=True)
                    (OUT/args.output).write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
