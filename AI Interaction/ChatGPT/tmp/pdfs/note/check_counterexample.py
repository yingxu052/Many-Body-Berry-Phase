import numpy as np

def S(x):
    x=np.asarray(x,dtype=float); y=np.zeros_like(x); y[x>=1]=1
    m=(x>0)&(x<1); a=np.exp(-1/x[m]); b=np.exp(-1/(1-x[m])); y[m]=a/(a+b)
    return y

def states(a,b,t0):
    u=(a-np.pi)/np.pi
    f=S(3*u)*S(3*(1-u)); phi=2*np.pi*S(3*u-1)
    theta=t0*f*(1-np.cos(b))/2
    return np.array([np.cos(theta/2),np.exp(1j*phi)*np.sin(theta/2)]).T

def phase(path,t0,N):
    a=[];b=[]
    for p,q in zip(path[:-1],path[1:]):
        t=np.arange(N)/N
        a.extend(p[0]+t*(q[0]-p[0])); b.extend(p[1]+t*(q[1]-p[1]))
    v=states(np.array(a)*np.pi,np.array(b)*np.pi,t0)
    overlaps=np.sum(v.conj()*np.roll(v,-1,axis=0),axis=1)
    return -np.angle(np.prod(overlaps/np.abs(overlaps)))
C=[(0,0),(1,0),(1,1),(2,1),(2,2)];R=[(0,0),(2,0),(2,2)]
for n in [2000,4000]:
    for ratio in [1/6,1/3,1/2,2/3]:
        t0=np.pi*ratio; measured=phase(C,t0,n)-phase(R,t0,n)
        expected=-np.pi*(1-np.cos(t0))
        error=abs(np.exp(1j*measured)-np.exp(1j*expected))
        print(f'N={n}, theta0/pi={ratio:.6f}, holonomy error={error:.3g}')
        assert error<3e-5
# Full two-mode Fock space: even basis |00>,|11>; odd basis |10>,|01>.
tx=np.zeros((4,4),complex);ty=tx.copy();tz=tx.copy()
tx[0,1]=tx[1,0]=1;ty[0,1]=-1j;ty[1,0]=1j;tz[0,0]=1;tz[1,1]=-1
for theta in np.linspace(0,np.pi,25):
    for phi in np.linspace(0,2*np.pi,17):
        h=-(np.sin(theta)*np.cos(phi)*tx+np.sin(theta)*np.sin(phi)*ty+np.cos(theta)*tz)
        assert np.allclose(np.linalg.eigvalsh(h),[-1,0,0,1])
print('Fock-space spectrum and physical Berry-phase sign verified.')
