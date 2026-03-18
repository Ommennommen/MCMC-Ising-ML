import tensorflow as tf
import keras
from keras import backend as K
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy


def encode(x):
    # maps temperature range [1.0, 4.0] to class labels [0, 20]
    return ((x - 1) * 20 / 3)


# ---- load training data ----
x_train_flat = np.genfromtxt('ising_configs.csv', delimiter=',', filling_values=0)
y_train       = np.genfromtxt('ising_temps.csv',   delimiter=',', filling_values=0)

n_train          = len(x_train_flat)
configs_per_temp = n_train // len(y_train)
N                = int(np.sqrt(x_train_flat.shape[1]))
x_train          = x_train_flat.reshape(n_train, N, N)

y_train = np.array([i for i in y_train for _ in range(configs_per_temp)])
y_train = encode(y_train).round(0).astype(int)

# ---- load test data ----
x_test_flat       = np.genfromtxt('test_ising_configs.csv', delimiter=',', filling_values=0)
y_test            = np.genfromtxt('test_ising_temps.csv',   delimiter=',', filling_values=0)

n_test                 = len(x_test_flat)
test_configs_per_temp  = n_test // len(y_test)
x_test                 = x_test_flat.reshape(n_test, N, N)

y_test = np.array([i for i in y_test for _ in range(test_configs_per_temp)])
y_test = encode(y_test).round(0).astype(int)


# ---- model ----
# three conv layers reduce the 16x16 lattice down to 3 learned features
mdl = keras.Sequential([
    keras.layers.Conv2D(64, (2, 2), strides=(2, 2), activation='relu',
                        input_shape=(N, N, 1), padding='same'),
    keras.layers.Conv2D(32, (2, 2), strides=(2, 2), activation='relu',
                        padding='same'),
    keras.layers.Conv2D(3,  (4, 4), strides=(4, 4), activation='relu',
                        padding='same'),
    keras.layers.Flatten(),
    keras.layers.Dense(21, activation='softmax')
])

# from_logits=False because we are using softmax activations
mdl.compile(optimizer='adam',
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False),
            metrics=['accuracy'])

history = mdl.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=8)

test_loss, test_acc = mdl.evaluate(x_test, y_test)
print("Loss=%.3f" % test_loss)
print("Accuracy=%.3f" % test_acc)


# ---- get bottleneck output (3-dimensional representation) ----
get_0 = K.function([mdl.layers[0].input], [mdl.layers[0].output])
get_1 = K.function([mdl.layers[1].input], [mdl.layers[1].output])
get_2 = K.function([mdl.layers[2].input], [mdl.layers[2].output])
get_3 = K.function([mdl.layers[3].input], [mdl.layers[3].output])
mdl_out = get_3(get_2(get_1(get_0(x_train)[0])[0])[0])[0]


# ---- bottleneck vs magnetisation ----
M = np.sum(x_train, axis=(1, 2)) / (N * N)

plt.scatter(M, mdl_out[:, 0], label='a=0', s=5)
plt.scatter(M, mdl_out[:, 1], label='a=1', s=5)
plt.scatter(M, mdl_out[:, 2], label='a=2', s=5)
plt.legend()
plt.xlabel('Magnetisation')
plt.ylabel('First Layer Output')
plt.show()


# ---- extract final dense layer weights ----
first_layer_weights  = mdl.layers[1].get_weights()[0]
second_layer_weights = mdl.layers[4].get_weights()[0]

plt.imshow(second_layer_weights, extent=(0, 1, 0, 1), cmap='Greys')
plt.yticks([])
plt.ylabel('Hidden Layers')
plt.xlabel('K')
plt.show()

tempBins = 1 / np.linspace(1, 4, 21)

plt.plot(tempBins, second_layer_weights[0], marker='.', label='0')
plt.plot(tempBins, second_layer_weights[1], marker='.', label='1')
plt.plot(tempBins, second_layer_weights[2], marker='.', label='2')
plt.legend()
plt.ylabel('Weight')
plt.xlabel('K')
plt.show()


# ---- energy per spin for each config ----
def calcEnergy(config, N):
    # divide by 2 to compensate for double-counting neighbour pairs
    energy = 0
    for i in range(N):
        for j in range(N):
            S = config[i, j]
            nb = config[(i+1)%N, j] + config[i,(j+1)%N] + config[(i-1)%N, j] + config[i,(j-1)%N]
            energy += -nb * S
    return energy / 2.

n1 = 1.0 / (N * N)
E  = np.zeros(n_train)

for i in tqdm(range(n_train)):
    E[i] = n1 * calcEnergy(x_train[i], N)


# ---- bottleneck vs energy ----
plt.scatter(E, mdl_out[:, 0], label='a=0', s=5)
plt.scatter(E, mdl_out[:, 1], label='a=1', s=5)
plt.scatter(E, mdl_out[:, 2], label='a=2', s=5)
plt.legend()
plt.xlabel('Energy')
plt.ylabel('First Layer Output')
plt.show()


# ---- compare learned weights to Onsager free energy ----
K_vals = 1 / np.linspace(1, 4, 21)

def f(x, K):
    return np.log(1 + np.sqrt(1 - (((2*np.sinh(2*K)) / (np.cosh(2*K))**2) * np.cos(x))**2))

I    = np.array([scipy.integrate.quad(f, 0, np.pi, args=(k,))[0] for k in K_vals])
func = (-np.log(2)/2) - np.log(np.cosh(2*K_vals)) - (1/(2*np.pi))*I

# scaled free energy curves fitted to match the learned weights
D  = (5.91 / (2 * 1.2)) * func + 2.3
DD = 7.43 * func + 15.2 * K_vals + 0.1

plt.plot(tempBins, second_layer_weights[0], marker='.', label='0')
plt.plot(tempBins, second_layer_weights[1], marker='.', label='1')
plt.plot(tempBins, second_layer_weights[2], marker='.', label='2')
plt.plot(tempBins, D,  color='orange', label='Theory (scaled)')
plt.plot(tempBins, DD, color='green',  label='Theory (linear + free energy)')
plt.ylabel('Weight')
plt.xlabel('K')
plt.legend()
plt.show()