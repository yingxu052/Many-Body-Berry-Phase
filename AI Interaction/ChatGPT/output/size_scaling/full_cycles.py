"""The two common legs needed to recover individual C and R phases."""
from concurrent.futures import ProcessPoolExecutor
from scale import quad,setup,integrand,Path,json,np
def common(spec):
    L,m=spec
    ss,sw=quad(4,0,1)
    angles,aw=quad(12,0,np.pi)
    z,zw=quad(18,0,np.pi/2)
    total=np.zeros(2)
    for axis in (0,1):
        configs,(ev,idx,phase)=setup(L,m,axis,0,angles+axis*np.pi,ss,sw)
        for om,ow in zip(2*np.tan(z),zw*2/np.cos(z)**2):
            g,h=ev(om)
            for w,cfg in zip(aw,configs):
                total+=ow*w*integrand(g,h,idx,phase,cfg,ss,sw)
    (Path(__file__).parent/'data'/f'common_{L}_{m}.json').write_text(json.dumps(total.tolist()))
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(common,[(L,m) for L in range(6,51,2) for m in (-5,-2)]))
