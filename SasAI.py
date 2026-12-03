import numpy as np
np.random.seed(1)
X = np.array([[0, 0],[0, 1],[1, 0],[1, 1]])
Y = np.array([[0], [1], [1], [0]])
def sigmoid(z):
    return 1 / (1 + np.exp(-z)) #sigmo
W1 = np.random.rand(2, 4) - 0.5
b1 = np.zeros(4)
W2 = np.random.rand(4, 1) - 0.5
b2 = np.zeros(1)
alpha = 0.5
epo = 10000
for epoch in range(epo):
    a1 = sigmoid(X @ W1 + b1) #inv slot
    a2 = sigmoid(a1 @ W2 + b2) #out slot
    error = Y - a2
    delta2 = error * a2 * (1 - a2)
    error1 = delta2 @ W2.T
    delta1 = error1 * a1 * (1 - a1)
    W2 += alpha * a1.T @ delta2 #gamble
    b2 += alpha * delta2.sum(axis=0)
    W1 += alpha * X.T @ delta1
    b1 += alpha * delta1.sum(axis=0)
    if epoch % 2000 == 0:
        print(f"epoch {epo}, error: {np.mean(error ** 2):5f}")
print("\nResult:")
a2 = sigmoid(sigmoid(X @ W1 + b1) @ W2 + b2)
for x, y, a in zip(X, Y, a2):
    print(f"{x} -> {a[0]:3f} (needed {y[0]})")
