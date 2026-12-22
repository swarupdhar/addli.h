import os

import numpy as np
import torch


os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

DEVICE = torch.device("cpu")
torch.set_default_device(DEVICE)
torch.set_default_dtype(torch.float32)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

x_train_np = np.load("data/x_train.npy")
y_train_np = np.load("data/y_train.npy")

x_train = torch.from_numpy(x_train_np).float().reshape(-1, 28 * 28) / 255.0
y_labels = torch.from_numpy(y_train_np).long()
y_train = torch.zeros(y_labels.size(0), 10)
y_train.scatter_(1, y_labels.unsqueeze(1), 1.0)

num_samples = x_train.shape[0]
BATCH_SIZE = 100
in_dim = 28 * 28
hidden_dim = 64
out_dim = 10
num_epochs = 100
learning_rate = 0.00000001

w1 = torch.ones((in_dim, hidden_dim), requires_grad=True)
b1 = torch.ones((1, hidden_dim), requires_grad=True)
w2 = torch.ones((hidden_dim, out_dim), requires_grad=True)
b2 = torch.ones((1, out_dim), requires_grad=True)

x = x_train[0: 0 + BATCH_SIZE]
y = y_train[0 : 0 + BATCH_SIZE]
l1_aff = (x @ w1) + b1
l1_act = torch.relu(l1_aff)
out = (l1_act @ w2) + b2
loss = (y - out).pow(2).sum()

print(f"Initial loss: {loss.item()}")


for epoch in range(num_epochs):
    epoch_loss = 0.0

    for i in range(0, num_samples, BATCH_SIZE):
        x = x_train[i: i + BATCH_SIZE]
        y = y_train[i : i + BATCH_SIZE]

        l1_aff = (x @ w1) + b1
        l1_act = torch.relu(l1_aff)

        out = (l1_act @ w2) + b2

        loss = (y - out).pow(2).sum()
        loss.backward()

        with torch.no_grad():
            w1 -= learning_rate * w1.grad
            w2 -= learning_rate * w2.grad
            b1 -= learning_rate * b1.grad
            b2 -= learning_rate * b2.grad

            w1.grad.zero_()
            w2.grad.zero_()
            b1.grad.zero_()
            b2.grad.zero_()

        epoch_loss += loss.item()

    if epoch % 10 == 0:
        print(f"Epoch {epoch + 1:3} / {num_epochs} | Total loss: {epoch_loss:16.4f}")

print(f"Epoch {epoch + 1:3} / {num_epochs} | Total loss: {epoch_loss:16.4f}")
