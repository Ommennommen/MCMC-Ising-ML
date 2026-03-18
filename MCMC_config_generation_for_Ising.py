import numpy as np
from numpy.random import rand
import matplotlib.pyplot as plt
from tqdm import tqdm


def initial_state(N):
    # random +1/-1 lattice
    return 2 * np.random.randint(2, size=(N, N)) - 1


def mcmc(config, N, beta):
    # one sweep of N*N single-spin Metropolis updates
    for i in range(N):
        for j in range(N):
            a = np.random.randint(0, N)
            b = np.random.randint(0, N)
            s = config[a, b]
            nb = config[(a+1)%N, b] + config[a,(b+1)%N] + config[(a-1)%N, b] + config[a,(b-1)%N]
            cost = 2 * s * nb
            if cost < 0:
                s *= -1
            elif rand() < np.exp(-cost * beta):
                s *= -1
            config[a, b] = s
    return config


def calcEnergy(config, N):
    # divide by 2 to compensate for double-counting neighbour pairs
    energy = 0
    for i in range(N):
        for j in range(N):
            S = config[i, j]
            nb = config[(i+1)%N, j] + config[i,(j+1)%N] + config[(i-1)%N, j] + config[i,(j-1)%N]
            energy += -nb * S
    return energy / 2.


def calcMag(config):
    return np.sum(config)


def plot_configs(N, eqSteps, out_path='Temp_plots.png'):
    # shows spin configurations across the phase transition
    temp = np.linspace(4.0, 1.0, 9)
    fig, axs = plt.subplots(2, 2)
    X, Y = np.meshgrid(range(N), range(N))

    for k in range(len(temp)):
        iT = 1.0 / temp[k]
        config = initial_state(N)
        for j in range(eqSteps):
            config = mcmc(config, N, iT)

        if k == 0:
            axs[0, 0].pcolormesh(X, Y, config, cmap=plt.cm.Greys)
            axs[0, 0].set_title('Temperature={:0.2f}K'.format(temp[k]))
        if k == 2:
            axs[0, 1].pcolormesh(X, Y, config, cmap=plt.cm.Greys)
            axs[0, 1].set_title('Temperature={:0.2f}K'.format(temp[k]))
        if k == 4:
            axs[1, 0].pcolormesh(X, Y, config, cmap=plt.cm.Greys)
            axs[1, 0].set_title('Temperature={:0.2f}K'.format(temp[k]))
        if k == 6:
            axs[1, 1].pcolormesh(X, Y, config, cmap=plt.cm.Greys)
            axs[1, 1].set_title('Temperature={:0.2f}K'.format(temp[k]))

    for ax in axs.flat:
        ax.label_outer()

    plt.savefig(out_path)
    plt.show()


# ---- parameters ----
N       = 16
nT      = 21
temp    = np.linspace(1.0, 4.0, nT)
NC      = 2000
eqSteps = 2**8
mcSteps = 2**9

T           = np.linspace(1.0, 4.0, nT)
E, M, C, X  = np.zeros(nT), np.zeros(nT), np.zeros(nT), np.zeros(nT)
n1, n2      = 1.0/(mcSteps*N*N), 1.0/(mcSteps*mcSteps*N*N)

plot_configs(N, eqSteps)

data = []

for i in tqdm(range(nT)):
    iT = 1.0 / temp[i]

    for k in range(NC):
        config = initial_state(N)
        for j in range(eqSteps):
            config = mcmc(config, N, iT)
        data.append(np.array(config).flatten())

    E1 = M1 = E2 = M2 = 0
    iT2    = iT * iT
    config = initial_state(N)
    for tt in range(mcSteps):
        config = mcmc(config, N, iT)
        Ene    = calcEnergy(config, N)
        Mag    = calcMag(config)
        E1    += Ene
        M1    += Mag
        M2    += Mag * Mag
        E2    += Ene * Ene

    E[i] = n1 * E1
    M[i] = n1 * M1
    C[i] = (n1*E2 - n2*E1*E1) * iT2
    X[i] = (n1*M2 - n2*M1*M1) * iT

data = np.array(data)


# ---- plot thermodynamic observables ----
fig = plt.figure(figsize=(18, 10))

fig.add_subplot(2, 2, 1)
plt.scatter(T, E, s=50, marker='o', color='IndianRed')
plt.xlabel("Temperature (T)", fontsize=20); plt.ylabel("Energy", fontsize=20); plt.axis('tight')

fig.add_subplot(2, 2, 2)
plt.scatter(T, abs(M), s=50, marker='o', color='RoyalBlue')
plt.xlabel("Temperature (T)", fontsize=20); plt.ylabel("Magnetization", fontsize=20); plt.axis('tight')

fig.add_subplot(2, 2, 3)
plt.scatter(T, C, s=50, marker='o', color='IndianRed')
plt.xlabel("Temperature (T)", fontsize=20); plt.ylabel("Specific Heat", fontsize=20); plt.axis('tight')

fig.add_subplot(2, 2, 4)
plt.scatter(T, X, s=50, marker='o', color='RoyalBlue')
plt.xlabel("Temperature (T)", fontsize=20); plt.ylabel("Susceptibility", fontsize=20); plt.axis('tight')

plt.show()

np.savetxt('ising_configs.csv', data, fmt="%s", delimiter=',')
np.savetxt('ising_temps.csv', temp, fmt="%s", delimiter=',')