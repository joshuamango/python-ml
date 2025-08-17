import numpy as np
import random


def train(X, w):
    # Calculate loss for each observation using
    # current and new weights
    loss = 0
    next_loss = 0
    gradient = np.array([])
    started = False
    for x in X:
        target = x[-1]
        prediction = np.dot(x[:-1], w)
        loss += (target - prediction) ** 2
        grad_der = -2 * (target - prediction)
        if not started:
            gradient = grad_der * x[:-1]
            started = True
        else:
            gradient = np.vstack((gradient, grad_der * x[:-1]))

    gradient = np.mean(gradient, axis=0)
    w[:] = w - (0.02 * gradient)
    return loss


def main():
    # Data with last column as target
    X = np.array([
            [1, 2, 3, 4],
            [2, 3, 4, 5],
            [2, 4, 5, 6],
            [4, 5, 6, 7]
        ])

    # Starting weights
    w = np.array([.1, .1, .1])

    # Print initial predictions 
    print(np.dot(X[:, :-1], w))

    # Train
    prev_loss = train(X, w)
    while True:
        new_loss = train(X, w)
        if abs(prev_loss - new_loss) < 1e-20:
            break
        prev_loss = new_loss

    # Print final predictions and associated weights
    print(np.dot(X[:, :-1], w))
    print(f"final weights: {w}")


if __name__ == "__main__":
    main()
