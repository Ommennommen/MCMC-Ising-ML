import tensorflow as tf
import keras
from keras import backend as K
import numpy as np
import matplotlib.pyplot as plt


def encode(x):
    # maps temperature range [1.0, 4.0] to class labels [0, 20]
    return ((x - 1) * 20 / 3)


# ---- load training data ----
x_train = np.genfromtxt('ising_configs.csv', delimiter=',', filling_values=0)
y_train = np.genfromtxt('ising_temps.csv',   delimiter=',', filling_values=0)

configs_per_temp = len(x_train) // len(y_train)
y_train = np.array([i for i in y_train for _ in range(configs_per_temp)])
y_train = encode(y_train).round(0).astype(int)

# ---- load test data ----
x_test = np.genfromtxt('test_ising_configs.csv', delimiter=',', filling_values=0)
y_test = np.genfromtxt('test_ising_temps.csv',   delimiter=',', filling_values=0)

test_configs_per_temp = len(x_test) // len(y_test)
y_test = np.array([i for i in y_test for _ in range(test_configs_per_temp)])
y_test = encode(y_test).round(0).astype(int)


# ---- model ----
# small bottleneck forces the network to learn a compact representation
model = keras.Sequential([
    keras.layers.Dense(3,  activation='softmax'),
    keras.layers.Dense(21, activation='softmax')
])

# from_logits=False because we are using softmax activations
model.compile(optimizer='adam',
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False),
              metrics=['accuracy'])

history = model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=10)

test_loss, test_acc = model.evaluate(x_test, y_test)
print("Loss=%.3f" % test_loss)
print("Accuracy=%.3f" % test_acc)


# ---- extract weights ----
first_layer_weights  = model.layers[0].get_weights()[0]
second_layer_weights = model.layers[1].get_weights()[0]
B_Input_Hidden       = model.layers[0].get_weights()[1]
B_Output_Hidden      = model.layers[1].get_weights()[1]


# ---- hidden layer activations ----
get_first_layer_output  = K.function([model.layers[0].input], [model.layers[0].output])
layer_output            = get_first_layer_output(x_train)[0]

get_second_layer_output = K.function([model.layers[1].input], [model.layers[1].output])
layer_output_2          = get_second_layer_output(layer_output)[0]


# ---- second layer weights vs inverse temperature ----
T_c      = 2 / np.log(1 + np.sqrt(2))
tempBins = 1 / np.linspace(1, 4, 21)

plt.plot(tempBins, second_layer_weights[0], marker='.', label='a=0')
plt.plot(tempBins, second_layer_weights[1], marker='.', label='a=1')
plt.plot(tempBins, second_layer_weights[2], marker='.', label='a=2')
plt.axvline(1/T_c, color='r')
plt.legend()
plt.show()

plt.imshow(second_layer_weights, extent=(0, 1, 0, 1), cmap='Greys')
plt.yticks([])
plt.ylabel('Hidden Layers')
plt.xlabel('K')
plt.show()


# ---- manual forward pass ----
def softmax(x):
    return np.exp(x) / sum(np.exp(x))

z = [softmax(x_train[i] @ first_layer_weights + B_Input_Hidden) for i in range(len(x_train))]
y = [softmax(z[i]       @ second_layer_weights + B_Output_Hidden) for i in range(len(x_train))]


# ---- hidden layer vs magnetisation ----
x_train_2d = x_train.reshape(-1, 16, 16)
M = np.sum(x_train_2d, axis=(1, 2)) / (16 * 16)

kappa = np.array([x_train[i] @ first_layer_weights + B_Input_Hidden for i in range(len(x_train))])

plt.scatter(M, kappa[:, 0], label='a=0', s=5)
plt.scatter(M, kappa[:, 1], label='a=1', s=5)
plt.scatter(M, kappa[:, 2], label='a=2', s=5)
plt.legend()
plt.xlabel('Magnetisation')
plt.ylabel('First Layer Output')
plt.show()

for a in range(3):
    slope, intercept = np.polyfit(M, kappa[:, a], 1)
    plt.plot(M, slope * M + intercept)
plt.show()


# ---- coarse-grain weight matrix ----
SLW_3x3 = np.array([
    [second_layer_weights[i][:7].mean(),
     second_layer_weights[i][7:14].mean(),
     second_layer_weights[i][14:21].mean()]
    for i in range(3)
])

plt.imshow(SLW_3x3, extent=(0, 1, 0, 1), cmap='Greys')
plt.yticks([])
plt.ylabel('Hidden Layers')
plt.xlabel('K')
plt.show()