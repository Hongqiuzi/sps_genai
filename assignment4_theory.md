# Assignment 4 - Theory

## Question 1

A sinusoidal embedding represents time at several frequencies. For an even embedding dimension D and maximum period P, let h = D/2. I use the convention in Module 8 Practical 3:

    omega_j = exp(-log(P) * j / (h - 1)),     j = 0, ..., h - 1
    e_i(t) = sin(t * omega_i),               0 <= i < h
    e_i(t) = cos(t * omega_(i-h)),           h <= i < D

Here indices start at zero and D >= 4. The sine values come first, followed by the cosine values. The different frequencies let the network distinguish times at different scales. This encoding itself has no learned parameters.

The ordering and frequency convention matter when giving a numerical vector. Some implementations interleave sine and cosine or divide the frequency exponent by h rather than h-1. I use the stated classroom convention consistently in Questions 1 and 2. The separate Practical 2 implementation encodes continuous noise variance with its own frequency range.

## Question 2

For D = 8, h = 4, t = 1 and max period 10000:

    omega = [1, 10000^(-1/3), 10000^(-2/3), 10000^(-1)]
          = [1, 0.0464158883, 0.0021544347, 0.0001]

Applying sine to these four angles, then cosine:

    e(1) = [0.8414709848, 0.0463992235, 0.0021544330, 0.0001000000,
            0.5403023059, 0.9989229760, 0.9999976792, 0.9999999950]

## Question 3

Both encodings use sine and cosine at several frequencies to turn a scalar into a vector. In a transformer, the scalar identifies a token's position in a sequence, so the encoding supplies information about token order. In diffusion, the scalar identifies a noise level or diffusion time, so the embedding tells the denoiser how much corruption it should expect. A diffusion time conditions the image as a whole; it is not a token's position or a pixel's location.

## Question 4

Each downsampling block halves the spatial dimensions:

    64 x 64 -> 32 x 32 -> 16 x 16 -> 8 x 8
    64 / 2^3 = 8

The bottleneck resolution is **8 x 8**, using the usual padding that makes each stride-2 block halve the size. This is the 64 x 64 calculation in the question. My 32 x 32 CIFAR-10 input instead reaches 4 x 4 after three downsampling blocks.

## Question 5

In a noise-prediction diffusion model, the UNet outputs an estimate of the added noise, epsilon_hat_theta(x_t, t), with the same spatial dimensions and number of channels as x_t. It does not output a class label.

During training, I sample a clean image x_0, a time t and Gaussian noise epsilon. With signal rate s_t and noise rate n_t:

    x_t = s_t * x_0 + n_t * epsilon

The target noise is known because it was sampled when creating x_t. A usual squared-error objective is:

    L_MSE = mean((epsilon - epsilon_hat_theta(x_t, t))^2)

In the Practical 2 pipeline used for my implementation, the criterion is instead:

    L_L1 = mean(abs(epsilon - epsilon_hat_theta(x_t, t)))

Both compare predicted noise with the actual sampled noise, averaging over the batch, channels and pixels. The timestep is supplied through the embedding of n_t^2 in this implementation. At generation time the noise estimate gives:

    x_0_hat = (x_t - n_t * epsilon_hat) / s_t

The sampler uses this estimate and the next time's rates to construct a less noisy image.

## Question 6

**a)** For y = x^2 + 3x, dy/dx = 2x + 3. At x = 2, the derivative is 4 + 3 = **7**, so the code prints `x.grad = tensor([7.])`.

**b)** With `requires_grad=False`, this calculation has no input that requires gradients, so PyTorch does not build a backward graph for y. Calling `y.backward()` raises a RuntimeError. It does not successfully calculate a zero gradient.

**c)** `torch.tensor` defaults to `requires_grad=False`. A floating-point tensor must have gradient tracking enabled when its gradients are needed.

## Question 7

**a)** The original code prints `w.grad = None` because w was created with the default `requires_grad=False`. The calculation still tracks x, whose gradient is w[0] * 2x + w[1] = 1 * 4 + 3 = 7.

**b)** Enable tracking on w before constructing y:

```python
import torch
x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([1.0, 3.0], requires_grad=True)
y = w[0] * x**2 + w[1] * x
y.backward()
print(w.grad)  # tensor([4., 2.])
```

The two partial derivatives are dy/dw[0] = x^2 = 4 and dy/dw[1] = x = 2. Therefore the weight gradient is **[4, 2]**.

**c)** The default remains `requires_grad=False`. Naming a tensor w does not make it a trainable parameter automatically.

## Question 8

`detach()` disconnects z from the computation that produced y. Consequently w = z * 2 also has no backward graph, and `w.backward()` raises an error. I can keep a separate z variable without detaching it:

```python
import torch
x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y.clone()
w = z * 2
w.backward()
print(x.grad)  # tensor([6.])
```

By the chain rule, dw/dx = 2 * 3 = **6**. `clone()` preserves the connection to x. Setting `requires_grad_(True)` on an already detached z would only start a new graph at z; it would not reconnect x.

## Question 9

The first backward call adds dy1/dx = 2 to x.grad. The second adds dy2/dx = 3 to the existing value, giving **2 + 3 = 5**. PyTorch accumulates gradients rather than replacing them on every backward call.

To obtain only the second derivative, clear the stored gradient before the second call:

```python
x = torch.tensor([1.0], requires_grad=True)
(x * 2).backward()
print(x.grad)  # tensor([2.])
x.grad = None
(x * 3).backward()
print(x.grad)  # tensor([3.])
```

`x.grad.zero_()` also clears an existing gradient tensor. For model training, I call `optimizer.zero_grad(set_to_none=True)` before each new weight update, unless accumulation is intentional.

Sources: [Module 8 Practical 3](https://courseworks2.columbia.edu/courses/253746/files/28915258?wrap=1) for Questions 1-2; [Module 8 Practical 2](https://courseworks2.columbia.edu/courses/253746/files/28042604?wrap=1) for the implemented diffusion loss; PyTorch documentation for [torch.tensor](https://docs.pytorch.org/docs/stable/generated/torch.tensor.html) and [Tensor.detach](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html). The calculations in Questions 6-9 are also checked by `check_assignment4.py`.
