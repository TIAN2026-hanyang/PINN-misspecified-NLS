# PINN-misspecified-NLS

This repository contains the forward and inverse PINN implementations
for the 1W and 2W soliton solutions.

## Forward

The forward problems employ a fully connected neural network with
six hidden layers and 40 neurons per layer, Latin hypercube sampling
(LHS), an adaptive activation function, and a decaying learning rate.

The scripts reconstruct the physical fields and evaluate the
reconstruction errors and PDE residual losses against the analytical
solutions.

## Inverse

The inverse problems are organized into four directories.

- Noise

  Cubic-coefficient identification under zero model mismatch,
  considering three initializations (0, -1, and -3), three observation
  noise levels (0%, 1%, and 5%), and five random seeds.

- The derivative-dependent operator (Case A)

  Identification of the compensation coefficient associated with
  the derivative-dependent operator under cubic-coefficient
  misspecification.

- The saturable operator (Case B)

  Identification of the compensation coefficient associated with
  the saturable operator under cubic-coefficient misspecification.

- The quintic operator (Case C)

  Identification of the compensation coefficient associated with
  the quintic operator under cubic-coefficient misspecification.

All three compensation cases consider seven prescribed cubic
coefficients, three initializations of the compensation coefficient,
and three observation noise levels (0%, 1%, and 5%), using a fixed
random seed.

## Training settings

All forward and inverse experiments employ the same network
architecture and optimization schedule, consisting of 10,000 Adam
iterations followed by a maximum of 30,000 L-BFGS iterations.

Each directory contains separate Python scripts for the 1W and 2W
soliton solutions.
