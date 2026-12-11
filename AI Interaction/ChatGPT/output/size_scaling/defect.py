"""Local bend matrices adapted from the supplied scaling_engine.py."""
import numpy as np
SY=np.array([[0,-1j],[1j,0]])
SZ=np.diag([1.,-1.])
_PAIRS=(1j*SZ/2,SZ/2)
def _defect(L, delta, axis, transverse, phi, chi, lam):
    twist=lambda x:np.cos(x)+1j*lam*np.sin(x)
    df=lambda x:-np.sin(x)+1j*lam*np.cos(x)
    support = set()
    for y, x in np.argwhere(chi != 0):
        support.add((int(x), int(y)))
        for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            support.add(((int(x)+dx)%L, (int(y)+dy)%L))
    sites = sorted(support, key=lambda xy: xy[0]+L*xy[1])
    index = {xy: j for j, xy in enumerate(sites)}
    ns = len(sites)
    d, dp = np.zeros((2*ns,2*ns),complex), np.zeros((2*ns,2*ns),complex)
    for (x,y), j in index.items():
        c = int(chi[y,x])
        base = -1j*delta*SY/2
        f = np.exp(-2j*c*phi)
        d[2*j:2*j+2,2*j:2*j+2] += (f-1)*base
        dp[2*j:2*j+2,2*j:2*j+2] += (-2j*c*f)*base
    for direction in [0,1]:
        for y in range(L):
            for x in range(L):
                xx, yy = ((x+1)%L,y) if direction == 0 else (x,(y+1)%L)
                ca, cb = int(chi[y,x]), int(chi[yy,xx])
                if ca == cb == 0:
                    continue
                a, b = index[x,y], index[xx,yy]
                seam = int((direction == 0 and x == L-1) or (direction == 1 and y == L-1))
                active = seam if direction == axis else 0
                # Transverse holonomy is real (0 or pi), so its sign commutes
                # with the pairing gauge and remains the straight-model sign.
                sign = np.cos(transverse*seam) if direction != axis else 1.
                power, total = active+ca-cb, ca+cb
                exponential = np.exp(-1j*total*phi)
                factor = sign*(twist(power*phi)*exponential-twist(active*phi))
                derivative = sign*((power*df(power*phi)-1j*total*twist(power*phi))*exponential
                                   -active*df(active*phi))
                pair = delta*_PAIRS[direction]
                for target, coeff in [(d,factor),(dp,derivative)]:
                    target[2*a:2*a+2,2*b:2*b+2] += coeff*pair
                    target[2*b:2*b+2,2*a:2*a+2] -= coeff*pair.T
    # Convert separate particle/hole blocks to site-Nambu local ordering.
    order = [i for j in range(ns) for i in [2*j,2*j+1,2*ns+2*j,2*ns+2*j+1]]
    zero = np.zeros_like(d)
    def nambu(pairing):
        return np.block([[zero,pairing],[pairing.conj().T,zero]])[np.ix_(order,order)]
    weights = np.array([w for x,y in sites for w in [chi[y,x],chi[y,x],0,0]],float)
    return sites, nambu(d), nambu(dp), weights


