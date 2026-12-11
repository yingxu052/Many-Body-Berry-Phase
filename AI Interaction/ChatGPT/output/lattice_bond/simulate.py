"""Two-orbital BdG torus. Python 3 + numpy. Energies in t, phases in pi."""
import csv
from pathlib import Path
import numpy as np

X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
DP = .25
DS = .125


def nambu(h, d):
    return np.block([[h, d], [d.conj().T, -h.T]])


def model(L, mass):
    n = 2*L**2
    blocks = [np.zeros((2*n, 2*n), complex) for _ in range(7)]
    def idx(x, y):
        k = 2*(L*y+x)
        return np.arange(k, k+2)
    blocks[0] += nambu(np.kron(np.eye(L**2), -mass*Z),
                        np.kron(np.eye(L**2), -1j*DS*Y))
    for y in range(L):
        for x in range(L):
            for axis in range(2):
                i = idx(x, y)
                j = idx((x+(axis==0))%L, (y+(axis==1))%L)
                seam = x==L-1 if axis==0 else y==L-1
                T = -Z+1j*(X,Y)[axis]
                D = DP/2*(1j,1)[axis]*Z
                h = np.zeros((n,n),complex)
                d = h.copy()
                h[np.ix_(i,j)] = T
                d[np.ix_(i,j)] = D
                blocks[1+2*axis if seam else 0] += nambu(h+h.conj().T,d-d.T)
                if seam:
                    blocks[2+2*axis] += nambu(1j*(h-h.conj().T),0*d)
    i,j = idx(L-1,0)[0],idx(0,0)[0]
    d = np.zeros((n,n),complex)
    d[i,j],d[j,i] = 1,-1
    blocks[5],blocks[6] = nambu(d*0,d),nambu(d*0,1j*d)
    def matrix(x,y,delta=0):
        return (blocks[0]+np.cos(x)*blocks[1]+np.sin(x)*blocks[2]
                +np.cos(y)*blocks[3]+np.sin(y)*blocks[4]
                +delta.real*blocks[5]+delta.imag*blocks[6])
    # Independent zero-twist Bloch check, including the pairing normalization.
    levels=[]
    for kx in 2*np.pi*np.arange(L)/L:
        for ky in 2*np.pi*np.arange(L)/L:
            z=(-2*np.cos(kx)-2*np.cos(ky)-mass)*Z
            v=-2*(np.sin(kx)*X+np.sin(ky)*Y)
            p=-DP*(np.sin(kx)-1j*np.sin(ky))*Z-1j*DS*Y
            levels.extend(np.linalg.eigvalsh(np.block([[z+v,p],[p.conj().T,-(z-v).T]])))
    assert np.allclose(np.sort(levels),np.linalg.eigvalsh(matrix(0,0)))
    return matrix


def smooth(u):
    u=np.clip(u,0,1)
    return u**3*(10-15*u+6*u*u)


def excursion(x,y):
    u=x-1
    return (smooth(3*u)*smooth(3*(1-u))*np.sin(np.pi*y/2)**2
            *np.exp(2j*np.pi*smooth(3*u-1)))


def references(h):
    # Two generic Gaussian reference vacua in the starting parity sector.
    n=len(h)//2
    refs=[]
    for seed in (17,59):
        rng=np.random.default_rng(seed)
        a,b=(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)) for _ in range(2))
        w=nambu(a+a.conj().T,b-b.T)
        ew,uw=np.linalg.eigh(w)
        rot=(uw*np.exp(2j*ew/np.max(abs(ew))))@uw.conj().T
        _,v=np.linalg.eigh(h)
        refs.append(rot@v[:,:n])
    return refs


def wrap(angle):
    return np.angle(np.exp(1j*angle))


def cycle(matrix, refs, vertices, rho, steps):
    # Each pi-length leg gets steps links. Gamma is the physical Berry sign.
    n=refs[0].shape[1]
    frames=[]
    gap=np.inf
    for a,b in zip(vertices,vertices[1:]):
        for t in np.arange(steps)/steps:
            x,y=np.asarray(a)+t*(np.asarray(b)-a)
            e,v=np.linalg.eigh(matrix(np.pi*x,np.pi*y,rho*excursion(x,y)))
            frames.append(v[:,:n])
            gap=min(gap,e[n])
    results=[]
    for stride in (4,2,1):
        v=frames[::stride]
        links=np.array([np.linalg.slogdet(a.conj().T@b)[0] for a,b in zip(v,v[1:]+v[:1])])
        phases=[]
        maxlink=0.
        for ref in refs:
            # Fix the many-body gauge by real positive overlap with a
            # reference Gaussian vacuum. The corrected determinant link
            # is the square of the normalized many-body overlap phase.
            r=np.array([np.linalg.slogdet(ref.conj().T@a)[0] for a in v])
            assert np.all(np.abs(r)>.99)
            angles=np.angle(links*r*np.roll(r,-1).conj())
            phases.append(wrap(-.5*sum(angles)))
            maxlink=max(maxlink,np.max(abs(angles)))
        assert abs(wrap(phases[0]-phases[1]))<1e-7
        results.append((steps//stride,phases[0],maxlink))
    return results,gap


def main():
    C=[(0,0),(1,0),(1,1),(2,1),(2,2)]
    R=[(0,0),(1,0),(2,0),(2,1),(2,2)]
    with Path(__file__).with_name('results.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow('L m rho links_per_pi physical_C_over_pi physical_R_over_pi relative_over_pi min_sampled_gap_C min_sampled_gap_R max_abs_chart_link_angle_rad'.split())
        for L,m in [(4,-5),(4,-2)]:
            matrix=model(L,m)
            refs=references(matrix(0,0))
            ref,gr=cycle(matrix,refs,R,0,256)
            for rho in (0,.5,1,2):
                c,gc=cycle(matrix,refs,C,rho,256)
                for (steps,cc,mc),(_,rr,mr) in zip(c,ref):
                    row=[L,m,rho,steps,cc/np.pi,rr/np.pi,wrap(cc-rr)/np.pi,gc,gr,max(mc,mr)]
                    writer.writerow(row)
                print(row,flush=True)
if __name__=='__main__':
    main()
