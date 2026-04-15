import numpy as np
import time
import thinqpbo as tq


def QPBO(D, V, cyclic):
    print('(constructing graph in', end='...')
    t0 = time.time()
    shape = D.shape[1:]
    numNodes = np.prod(shape)
    strides = np.zeros(shape, dtype=bool).strides
    D = D.reshape(2, numNodes)
    V = V.reshape(4, len(shape), numNodes)

    graph = tq.QPBOFloat()
    graph.add_node(numNodes)
    
    # Add unary terms:
    for i in range(numNodes):
        graph.add_unary_term(i, D[0, i], D[1, i])
    
    # Add binary terms:
    for dim in range(len(shape)):
        for i in range(numNodes):
            j = i + strides[dim]
            if (j//strides[dim])%shape[dim]==0: # at edge
                if not cyclic[dim]:
                    continue
                j -= shape[dim] * strides[dim] # cycle over edge
            graph.add_pairwise_term(i, j, V[0, dim, i], V[1, dim, i], V[2, dim, i], V[3, dim, i])
    print('{:.3f} seconds)'.format(time.time()-t0))

    print('(solving graph in', end='...')
    t0 = time.time()
    graph.solve()
    print('{:.3f} seconds)'.format(time.time()-t0))

    label = np.zeros(numNodes)
    for i in range(numNodes):
        label[i] = graph.get_label(i)

    return label.reshape(shape)


def betaJumpMove(p, beta, wD, D, wV, V, cyclic):
    pb = p + beta
    D[0,...] = wD * p**2
    D[1,...] = wD * pb**2
    for dim in range(4):
        V[:, dim, ...] = wV[dim] * [
            (p  - np.roll(p , -1, axis=dim))**2,
            (p  - np.roll(pb, -1, axis=dim))**2,
            (pb - np.roll(p , -1, axis=dim))**2,
            (pb - np.roll(pb, -1, axis=dim))**2
        ]
    label = QPBO(D, V, cyclic)
    p[label==1] += beta
    return p


def getWeights(m, mu):
    M2p = m**2
    wD = M2p / max(mu) # Data cost weights (to avoid global jumps)
    wV = np.zeros([4]+list(m.shape))
    for dim in range(4):
        M2q = np.roll(M2p, -1, axis=dim)
        with np.errstate(divide='ignore', invalid='ignore'): # suppress divide-by-zero warning
            wV[dim] = M2p * M2q / (M2p + M2q) * mu[dim] / max(mu)
    wV[np.isnan(wV)] = 0.
    return wD, wV


def getEnergyWithWeights(p, wD, wV, cyclic):
    e = np.sum(wD * p**2)
    for dim in range(4):
        e += np.sum(wV[dim] * (p  - np.roll(p , -1, axis=dim))**2)
        if not cyclic[dim]:
            e -= np.sum(wV[dim].take(-1, axis=dim) * (p.take(-1, axis=dim) - p.take(0, axis=dim))**2)
    return e


def getEnergy(p, m, mu):
    wD, wV = getWeights(m, mu)
    cyclic = [False, False, False, True] # which dims are cyclic?
    return getEnergyWithWeights(p, wD, wV, cyclic)


def removeDrift(p, m, period):
    meanPhase = np.mean(m * p) / np.mean(m)
    nDriftedPeriods = int(round(meanPhase/period))
    return p - nDriftedPeriods * period


def iterativeGraphCuts(p, mu, m=None, dataCost=True):
    t0 = time.time()
    print('Preparing weights in', end='...')

    if m is None:
        m = np.ones_like(p)
    
    wD, wV = getWeights(m, mu)
    if not dataCost:
        wD *= 0

    D = np.zeros(shape=[2]+list(p.shape), dtype=float)
    V = np.zeros([4,4]+list(p.shape))
    cyclic = [False, False, False, True] # which dims are cyclic?

    print('{:.3f} seconds'.format(time.time()-t0))

    minEnergy = getEnergyWithWeights(p, wD, wV, cyclic)
    improved = True
    while improved:
        improved = False
        for beta in [2 * np.pi, -2 * np.pi]: # 2pi jump moves with alternating sign
            p_updated = betaJumpMove(p, beta, wD, D, wV, V, cyclic)
            energy = getEnergyWithWeights(p_updated, wD, wV, cyclic)
            if energy < minEnergy:
                improved = True
                p = p_updated
                minEnergy = energy
    if not dataCost:
        p = removeDrift(p, m, period=2*np.pi)
    return p


def ROMEO(p, m=None):
    import romeo as ROMEO
    # from julia import ROMEO

    t0 = time.time()
    print('ROMEO unwrapping in', end='...')

    shape = p.shape
    p = p.squeeze()
    if p.ndim>3:
        raise NotImplementedError('ROMEO supports at maximum three dimensions')

    if m is not None:
        up = ROMEO.unwrap(p, mag=m)
    else:
        up = ROMEO.unwrap(p)
    
    print('{:.3f} seconds'.format(time.time()-t0))
    return up.reshape(shape)


def laplace(img, kernel, forward=True):
    k = np.fft.fftn(img)
    if forward:
        k = np.multiply(k, kernel)
    else: # inverse transform
        kernel[0] = 1.
        k = np.divide(k, kernel)
    return np.real(np.fft.ifftn(k))


def laPlaceUnwrap(p, mu):
    # LaPlacian-based phase unwrapping described in:
    # Loecher M et al. JMRI 2016; 43:833--842.
    
    t0 = time.time()
    print('LaPlace unwrapping in', end='...')

    kernel = np.zeros_like(p)
    for dim, N in enumerate(p.shape):
        vec = (np.cos(np.fft.fftfreq(N) * np.pi) - 1) * mu[dim] / max(mu)
        reps = [n if d!=dim else 1 for d, n in enumerate(p.shape)]
        kernel += np.tile(np.expand_dims(vec, axis=[d for d in range(p.ndim) if d!=dim]), reps)

    lap_wrapped = laplace(p, kernel)
    lap = np.multiply(np.cos(p), laplace(np.sin(p), kernel)) - np.multiply(np.sin(p), laplace(np.cos(p), kernel))
    ilap_diff = laplace(lap-lap_wrapped, kernel, forward=False)

    p += 2 * np.pi * np.round(ilap_diff / (2 * np.pi)) # truncate to 2pi jumps
    
    print('{:.3f} seconds'.format(time.time()-t0))
    return p


def unwrap(arr, dy, dx, dz, dt, lambda_s=100., lambda_t=1000., method='iterativeGraphCuts', useMagnitude=True, dataCost=True):
    '''Unwrap phase contrast MRI data

    Args:
        arr: Complex input array where first three dims are spatial and the fourth is temporal (heart phase). The phase angle of the array corresponds to the phase contrast velocity to be unwrapped.
        dy, dx, dz: spatial distance between neighbour voxels [mm]
        dt: temporal distance along heart phase dimension [msec]
        lambda_s: spatial weight [mm]
        lambda_t: temporal weight [msec]
        method: unwrapping technique ('iterativeGraphCuts' and 'LaPlace' are implemented)
        useMagniude: wether to use the magnitude of arr in the iterativeGraphCuts method
    
    Returns:
        arr: input array but with unwrapped phase angle
        vencFactor: the output phase angle will be downscaled with this factor to fit in the ±π range
    '''
    
    mu = [lambda_s/dy, lambda_s/dx, lambda_s/dz, lambda_t/dt]

    match method:
        case 'iterativeGraphCuts':
            p = iterativeGraphCuts(np.angle(arr), mu, np.abs(arr) if useMagnitude else None, dataCost)
        case 'Laplace':
            p = laPlaceUnwrap(np.angle(arr), mu)
        case 'ROMEO':
            p = ROMEO(np.angle(arr), np.abs(arr) if useMagnitude else None)
        case other:
            raise NotImplementedError('Method {} as not been implemented'.format(method))
    
    vencFactor = np.ceil(np.max(np.abs(p)) / np.pi)
    p /= vencFactor
    arr = np.abs(arr) * np.exp(1j*p)

    return arr, vencFactor