"""Independent small-system calculations for the four drafts.

Run with Python 3.10+ and numpy, scipy. All tolerances below concern numerical
identities on finite systems. None of these tests establishes an asymptotic law.
"""
from itertools import product, combinations
from math import exp, comb, log
from collections import deque
import numpy as np
from scipy.linalg import expm
from scipy.special import expit, ive
from scipy.integrate import quad

def check(label, x, y, atol=2e-10):
    err = np.max(np.abs(np.asarray(x) - np.asarray(y)))
    print(f"  {label}   max absolute error {err:.3g}")
    if err >= atol:
        raise ArithmeticError(label)

def arw():
    print("ARW, wired 2 by 2 square, sleep rate 3/2")
    m = 4
    p, q = .6, .4
    I = np.eye(1 << m)
    P = np.zeros((m,m))
    for i in range(m):
        P[i,[i^1, i^2]] = .25
    # Build each addition law directly by legal topplings. States have a
    # sleeping particle (-1), no particle (0) or a positive number of actives.
    def add(s, i):
        z = list(s)
        z[i] = abs(z[i])+1
        return tuple(z)
    stable = [tuple(-((i>>j)&1) for j in range(m)) for i in range(1<<m)]
    idx = {s:i for i,s in enumerate(stable)}
    queue = deque()
    def visit(s):
        if s not in idx:
            idx[s] = len(idx)
            queue.append(s)
        return idx[s]
    roots = [[visit(add(s,j)) for s in stable] for j in range(m)]
    edges = []
    while queue:
        s = queue.popleft()
        i = next(j for j,v in enumerate(s) if v>0)
        z = list(s)
        jump = 1.
        if s[i]==1:
            z[i]=-1
            edges.append((idx[s],visit(tuple(z)),p))
            jump = q
        z[i] = s[i]-1
        edges.append((idx[s],visit(tuple(z)),jump*.5))
        for j in (i^1, i^2):
            edges.append((idx[s],visit(add(z,j)),jump*.25))
    A = np.eye(len(idx))
    for i,j,w in edges:
        A[i,j] -= w
    out = np.linalg.solve(A,np.eye(len(idx),len(stable)))
    operators = np.array([out[r] for r in roots])
    bar = np.einsum("ij,jab->iab",P,operators)+.5*I
    signed = (operators-q*bar)/p
    check("row sums",operators.sum(axis=2),1)
    check("company identity",operators@operators,operators@bar)
    check("signed insertion identity",operators@signed,operators@operators)
    check("commuting additions",[op@operators for op in operators],
          [operators@op for op in operators])
    def occupied(k):
        return [i for i in range(m) if (k>>i)&1]
    def apply(ops, k):
        v = I
        for i in occupied(k):
            v = v@ops[i]
        return v
    check("configuration reconstruction",[apply(signed,k)[0] for k in range(16)],I)
    settle = np.array([apply(operators,k) for k in range(16)])
    pi = settle[-1,0]
    check("full product",settle[-1],pi)
    K = operators.mean(axis=0)
    check("stationarity",pi@K,pi)
    F = np.empty((15,16))
    ev = []
    T = np.zeros((16,16))
    for k in range(16):
        free = occupied(15^k)
        stop = np.eye(m)-P
        stop[free] = np.eye(m)[free]
        U = np.zeros((m,m))
        U[free] = np.eye(m)[free]
        J = np.linalg.solve(stop,U)
        for i in free:
            T[k,k+(1<<i)] = J[:,i].mean()
        T[k,k]=1-T[k].sum()
        if free:
            ell = 1-J.sum(axis=1)
            w = (ell-q*(P@ell+.5))/p
            F[k] = [np.prod(w[occupied(b)]) for b in range(16)]
            ev.append(ell.mean())
    check("all 15 product eigenfunctions",K@F.T,F.T*np.array(ev))
    check("IDLA expansion",[np.linalg.matrix_power(K,n) for n in range(10)],
          [np.einsum("i,iab->ab",np.linalg.matrix_power(T,n)[0],settle) for n in range(10)])
    check("worst separation",[1-(np.linalg.matrix_power(K,n)/pi).min() for n in range(10)],
          [1-np.linalg.matrix_power(T,n)[0,-1] for n in range(10)])

def asep():
    print("Open ASEP, product systems, nonzero gamma and delta")
    n, q, gamma, delta = 5,.4,.21,.13
    def mats(z):
        c=1-q
        u=c*z+gamma*z/(1-z)
        v=c*(1-z)+delta*(1-z)/z
        Q,B,C = (np.zeros((2**n,2**n)) for _ in range(3))
        for a in range(2**n):
            def step(b,r,d=0):
                Q[a,b]+=r
                Q[a,a]-=r
                B[a,b]+=r*d
                C[a,b]+=r*d*d
            step(a^1,gamma if a&1 else u,-1 if a&1 else 1)
            step(a^(1<<(n-1)),v if a>>(n-1) else delta)
            for i in range(n-1):
                pair=(a>>i)&3
                if pair in (1,2):
                    step(a^(3<<i),1 if pair==1 else q)
        pi = np.array([z**a.bit_count()*(1-z)**(n-a.bit_count()) for a in range(2**n)])
        return Q,B,C,pi
    for z in (.23,.77):
        Q,B,C,pi=mats(z)
        check(f"product balance at {z}",pi@Q,0)
    z=.23
    Q,B,C,pi=mats(z)
    m,t=2**n,7.25
    zero=Q*0
    H=expm(t*np.block([[Q,B,C],[zero,Q,2*B],[zero,zero,Q]]))
    EJ=pi@H[:m,m:2*m].sum(axis=1)
    EJ2=pi@H[:m,2*m:].sum(axis=1)
    check("mean left current",EJ,t*(1-q)*z*(1-z))
    H2=np.zeros((m+2,m+2))
    H2[:m,:m]=Q
    H2[:m,m]=B.sum(axis=1)
    H2[m,m+1]=1
    h = expm(t*H2)
    def discrepancy(i,col):
        s=np.array([b for b in range(m) if not (b>>i)&1])
        return (pi[s]/(1-z))@(h[s,col]-h[s+(1<<i),col])
    chi=z*(1-z)
    expected=chi*(1-q)*(1-2*z)*t+2*chi*(
        sum(discrepancy(i,m) for i in range(n))
        +z*((1-q)+delta/z**2)*discrepancy(n-1,m+1))
    check("variance by discrepancy derivatives",EJ2-EJ*EJ,expected)
    # A deterministic enumeration for the range formula of synchronous reflection.
    count=0
    for steps in product((-2,-1,0,1,2),repeat=6):
        lo,hi=0,5
        for s in steps:
            lo,hi=(max(0,min(5,x+s)) for x in (lo,hi))
        if hi-lo!=max(0,5-np.ptp(np.cumsum((0,)+steps))):
            raise ArithmeticError("projection")
        count+=1
    print(f"  range formula   {count} drivers checked")

def fractal():
    print("Planar orthant paths, depth 2, p=1/2")
    # All 65,536 fine configurations, integrated over random coarse retention.
    n=4
    masks = np.arange(1<<(n*n),dtype=np.uint32)
    weights = np.ones(masks.size)
    for i,j in product(range(2),repeat=2):
        block=sum(1<<((2*i+di)*n+2*j+dj) for di,dj in product(range(2),repeat=2))
        weights*=np.where((masks&block)==0,17/32,1/32)
    check("hierarchical normalization",weights.sum(),1)
    bits=np.fromiter((i.bit_count() for i in range(2**16)),np.uint8)
    def maxpath(side, closed):
        score=np.zeros_like(bits)
        for subset in combinations(range(2*(side-1)),side-1):
            i,j,path=0,0,0
            for k in range(2*side-1):
                for x,y in (product((i-1,i),(j-1,j)) if closed else [(i,j)]):
                    if 0<=x<n and 0<=y<n:
                        path|=1<<(x*n+y)
                if k in subset:
                    i+=1
                else:
                    j+=1
            score=np.maximum(score,bits[masks&path])
        return score
    L=maxpath(4,False)
    H=maxpath(5,True)
    # Closed witnesses can be rounded down to vertices, preserving membership.
    if not (np.all(L<=H) and np.all(H<=4*L)):
        raise ArithmeticError("cone rounding")
    q=(.5+.5*(.5**4))**4
    check("probability of extinction by depth 2",weights[L==0].sum(),q)
    print(f"  all {len(masks)} masks satisfy L <= H <= 4 L")
    print(f"  E[L]={weights@L:.9f}, E[H]={weights@H:.9f}")

def spins():
    print("Logistic heat bath, six sites, directed weighted influence")
    n=6
    m=2**n
    v=np.arange(m)
    states=((v[:,None]>>np.arange(n))&1)
    J=np.array([[([0,.4,.7,0,.2,.05][(j-i)%n]) for j in range(n)] for i in range(n)])
    p=expit((2*states-1)@J.T)
    rates=np.where(states,1-p,p)
    Q=np.zeros((m,m))
    flips=np.array([v^(1<<j) for j in range(n)])
    for j in range(n):
        Q[v,flips[j]]=rates[:,j]
    Q[v,v]=-rates.sum(axis=1)
    T=.75
    rho=.6
    pi=(rho**states*(1-rho)**(1-states)).prod(axis=1)
    f=(states[:,0]*states[:,1]+states[:,2]>0).astype(float)
    pt=pi@expm(T*Q)
    var=pt@(f**2)-(pt@f)**2
    var0=pi@(expm(T*Q)@f)**2-(pt@f)**2
    def diff(y):
        return (y[flips]-y)**2
    def integrand(s):
        mu=pi@expm(s*Q)
        u=expm((T-s)*Q)@f
        return np.sum(mu[None,:]*rates.T*diff(u))
    nodes,weights=np.polynomial.legendre.leggauss(18)
    vv=T/2*sum(w*integrand((z+1)*T/2) for w,z in zip(weights,nodes))
    check("variance decomposition",var,var0+vv)
    W=J.sum(axis=1).max()
    H=np.eye(n)*(1+W/2+W**2/(4*expit(-W)))+J.T/2
    for s in np.linspace(0,T,25):
        mu=pi@expm(s*Q)
        u=expm((T-s)*Q)@f
        dot=-Q@u
        a=diff(u)@mu
        aprime=diff(u)@(mu@Q)+(2*(u[flips]-u)*(dot[flips]-dot))@mu
        if (aprime+H@a).min()<-1e-11:
            raise ArithmeticError("gradient comparison")
    print("  gradient inequality at all sites and 25 times")

def cube_constants():
    print("Illustrative orthant quadrature, not interval estimates")
    print("  d    maximizing k     beta_d       beta_d / 2")
    # Integrate on finite pieces and use u=1/v^2 in the tail.
    # The small v expansion below removes loss of precision at infinity.
    def scaled(i,u):
        if u<1e6:
            return ive(i,u)
        return (1-(4*i*i-1)/(8*u)+(4*i*i-1)*(4*i*i-9)/(128*u*u))/np.sqrt(2*np.pi*u)
    def integ(f):
        main=quad(f,0,10,epsabs=1e-12,epsrel=1e-12)[0]
        tail=quad(lambda v:f(1/v**2)*2/v**3,0,1/np.sqrt(10),epsabs=1e-12,epsrel=1e-12)[0]
        return main+tail
    def ratio(d,k):
        A=integ(lambda u:(scaled(0,u)+scaled(1,u))**k)
        B=integ(lambda u:(2*scaled(1,u)/u)**k*scaled(0,u)**(d-k))
        return (d-k)*B/A
    for d in range(4,13):
        beta,k=max((ratio(d,k),k) for k in range(3,d))
        print(f" {d:2}       {k:2}         {beta:.8f}    {beta/2:.8f}")

if __name__=='__main__':
    arw()
    asep()
    fractal()
    spins()
    cube_constants()
