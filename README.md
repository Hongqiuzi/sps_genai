# APANPS 5560 - Assignments 1-4

I extended the class FastAPI project with word embeddings, a CIFAR-10 classifier, an MNIST GAN, and CIFAR-10 energy-based and diffusion generators.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from this directory:

```powershell
uv sync --frozen
uv run fastapi dev app/main.py
```

Open <http://127.0.0.1:8000/docs> to try the API. The first install downloads spaCy's English large model and CPU versions of PyTorch and torchvision. The trained CNN weights are included, so retraining is not required to start the API.

## Run with Docker

```powershell
docker build -t sps-genai .
docker run --rm -p 8000:80 sps-genai
```

Open <http://127.0.0.1:8000/docs> after the container starts.

## API calls

```powershell
curl.exe http://127.0.0.1:8000/
curl.exe -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" -d '{"start_word":"we","length":5}'
curl.exe "http://127.0.0.1:8000/embedding?word=king"
```

`POST /generate` returns text from a simple bigram model. `GET /embedding` returns a word's 300-dimensional vector from `en_core_web_lg`, with the word and vector length.

## Assignment 2 CNN

I used the architecture specified in the assignment:

| Operation | Output shape, excluding the batch dimension |
| --- | --- |
| RGB input | 3 x 64 x 64 |
| Conv2d(3, 16, kernel=3, stride=1, padding=1), ReLU | 16 x 64 x 64 |
| MaxPool2d(kernel=2, stride=2) | 16 x 32 x 32 |
| Conv2d(16, 32, kernel=3, stride=1, padding=1), ReLU | 32 x 32 x 32 |
| MaxPool2d(kernel=2, stride=2) | 32 x 16 x 16 |
| Flatten | 8192 |
| Linear(8192, 100), ReLU | 100 |
| Linear(100, 10) | 10 |

CIFAR-10 images are originally 32 x 32. I resize them to 64 x 64 to match the assignment input. Training and prediction share the same transform: resize, convert to a tensor, and normalize each RGB channel with mean 0.5 and standard deviation 0.5. The model returns raw logits; CrossEntropyLoss receives these directly, and argmax selects the predicted class.

### Reproduce training

```powershell
uv run python train_cnn.py
```

The default run uses all 50,000 training images for five epochs, Adam with learning rate 0.001, batch size 64, seed 42, and CPU. The 10,000 test images are evaluated after training and are not used to select settings. It saves `models/cifar10_cnn.pt`, `training_results.json`, and the first test image as `assets/cifar10_sample.png`. The results file contains measured losses, accuracies and the sample prediction. No pretrained model or data augmentation is used.

For the included checkpoint, test accuracy was **65.45%** and test loss was **1.0203**. The first test image has the label `cat`, and the model predicted `cat`.

### Classify an image

```powershell
curl.exe -X POST "http://127.0.0.1:8000/classify" -F "file=@assets/cifar10_sample.png"
```

The multipart field is named `file`. The response contains `class_id` and `class_name`. Class IDs 0-9 correspond to airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. Uploaded images are converted to RGB before preprocessing.

The API returns 422 for a missing file, 400 for an empty or invalid image, 413 for a file above 5 MiB, and 503 if the trained weights are unavailable. Images must have at most 16 million pixels. Inference uses `model.eval()` and `torch.inference_mode()`.

### Check the implementation

```powershell
uv run python check_assignment2.py
```

This checks the architecture, batch shape, checkpoint reload, real image inference, input errors and previous endpoints. The Docker workflow calls the running container over HTTP and compares classification with the recorded sample prediction. Accuracy is assessed separately using the full test set; a working API does not imply every prediction is correct.

## Assignment 3 GAN

I implemented the architecture in Assignment 3. The generator maps a 100-value noise vector to a 28 x 28 grayscale image. The discriminator returns one real-image probability. I trained a standard GAN with binary cross-entropy: the discriminator learns real=1 and fake=0, while the generator tries to make its images receive real=1. The Module 6 practical used a Wasserstein GAN on CelebA; this assignment specifies a probability output and MNIST, so I used the assignment architecture and loss.

MNIST is loaded with `torchvision.datasets.MNIST(train=True, download=True)`. I use all 60,000 training images, which are already 28 x 28 grayscale, and do not resize them. `ToTensor()` converts pixels to 0-1; normalization with mean 0.5 and standard deviation 0.5 maps them to -1 to 1 for the generator's Tanh output. The digit labels are not used by this unconditional GAN, so its API cannot request a particular digit.

### Reproduce training

```powershell
uv run python train_gan.py
```

The defaults are seed 42, batch size 128, 10 epochs, CPU, and Adam for each network with learning rate 0.0002 and betas (0.5, 0.999). Training saves `models/mnist_gan_generator.pt`, `gan_training_results.json`, and a 16-image sample grid at `assets/mnist_gan_sample.png`. The included checkpoint is used by the API without retraining. The training results file records the actual losses; GAN losses are not classification accuracy.

### Generate images through the API

```powershell
curl.exe "http://127.0.0.1:8000/generate-image?num_samples=10&seed=42" --output digits.png
```

`GET /generate-image` returns a PNG grid of 1-16 generated images. `seed` is optional; using the same seed and checkpoint produces the same image. The API returns 422 for an invalid count or seed, and 503 if the trained generator weights are unavailable. To check the implementation after training, run `uv run python check_assignment3.py` and `uv run python check_assignment2.py`.

## Assignment 4: Energy and diffusion models

Both models use the original **32 x 32 RGB CIFAR-10** images. I split the official 50,000-image training set into 45,000 training and 5,000 validation images with seed 42. The separate 10,000-image test set is evaluated after checkpoint selection. Labels are not used. Torchvision checks the CIFAR-10 files against its checksums. There are no pretrained weights, resizing, cropping or flipping. As in Practical 1, EBM training adds Gaussian pixel noise with standard deviation 0.005 to real images.

### Models and training

The original energy network follows Module 8 Practical 1 with three input channels and widths 16/32/64/64. A wider candidate uses 32/64/128/128 with the same four convolution blocks, Swish activations and a 64-unit linear hidden layer. Images are scaled to [-1, 1]. The objective is `mean(E(real)) - mean(E(fake)) + 0.1 * (mean(E(real)^2) + mean(E(fake)^2))`. Adam uses learning rate 0.0001, betas (0, 0.999), and batch size 128. The wider run uses 120 negative-sampling steps, step size 10, noise standard deviation 0.005, input-gradient clipping at 0.03, an 8,192-image replay buffer and 5% fresh starts. Parameter gradient norm is clipped to 0.1. Final EBM selection is still in progress; the wider run is being extended to at most 20 epochs.

During sampling, `torch.autograd.grad` computes derivatives with respect to input images. The images are updated and detached between steps. Parameter gradient tracking is temporarily disabled and then restored. The sampler does not update model weights. API generation starts from fresh uniform noise and uses the checkpoint's sampling settings. It does not return stored training or replay-buffer images.

The diffusion model follows the unconditional pipeline in Module 8 Practical 2: residual UNet widths 32/64/96, a 128-channel bottleneck, two residual blocks per level, average-pooling downsampling, and bilinear upsampling with skip connections. Its bottleneck is 4 x 4. A 32-dimensional sinusoidal embedding of noise variance uses frequencies 1 to 1000. The model retains the offset-cosine schedule (signal rates 0.95 to 0.02), L1 noise-prediction loss and EMA decay 0.8. After the initial run became unstable after epoch 5, I restored that checkpoint, reset AdamW with learning rate 0.0001 and weight decay 0.0001, and clipped gradient norm to 1.0.

The selected diffusion model contains five initial epochs and five recovery epochs, with batch size 64 and seed 42. Failed initial epochs 6-10 are preserved separately. Normalization uses training-only channel means and population standard deviations. Validation uses fixed noise and times (seed 1234); the lowest validation L1 selects the EMA checkpoint. The selected held-out test L1 is 0.16317. EBM energy values and diffusion noise-prediction loss are diagnostics, not image-quality scores. Complete grids must also be reviewed.

```powershell
uv run python train_assignment4.py --run-dir runs/fresh
```

The script trains EBM and diffusion sequentially on CPU with eight threads by default. It saves an atomic checkpoint after each epoch in `runs/assignment4/`, including optimizer, random-generator state and the EBM replay buffer. Re-running the same command resumes at the next epoch. The results files record actual epochs, settings, data split, measured losses and checkpoint hashes. Inference weights go to `models/cifar10_energy.pt` and `models/cifar10_diffusion.pt`. Sample grids use seeds 42 and 2026. Training data, intermediate checkpoints and the local environment are excluded from Git and Docker.

### Generate images

```powershell
curl.exe "http://127.0.0.1:8000/generate-energy?num_samples=10&seed=42" --output energy.png
curl.exe "http://127.0.0.1:8000/generate-diffusion?num_samples=10&seed=42" --output diffusion.png
```

Both endpoints return `image/png`. `num_samples` defaults to 10 and must be 1-16. The optional seed is an integer from 0 to 2^63-1. A local random generator makes repeated requests with the same seed reproducible without changing the global training random state. The diffusion endpoint performs 100 deterministic reverse steps, matching the Module 8 helper-library activity's default. It predicts noise at each step and reconstructs the image before undoing normalization.

The PNG keeps each generated image at 32 x 32 and places it in a grid with two-pixel padding; four images produce a 70 x 70 PNG. Invalid parameters return 422. Missing, incompatible or damaged checkpoints return 503. The API loads saved weights and never trains at startup. The existing Dockerfile includes the model directory, so the instructor does not need to download CIFAR-10 or retrain to query the container.

### Verification

```powershell
uv run python check_assignment4.py
uv run python check_assignment3.py
uv run python check_assignment2.py
```

The Assignment 4 checker verifies model shapes, the direction of an input-gradient update, unchanged model weights during sampling, finite training updates, checkpoint reload, PNG dimensions, seed behavior and failure responses. `--structural-only` checks the implementation before trained weights are available. The GitHub workflow builds the Docker image, calls all old and new endpoints over HTTP, and checks 503 responses in a second container with an empty model directory. A passing implementation check does not by itself establish image quality.

Class sources: [Practical 1](https://courseworks2.columbia.edu/courses/253746/files/28042565?wrap=1), [Practical 2](https://courseworks2.columbia.edu/courses/253746/files/28042604?wrap=1), and [helper-library activity](https://courseworks2.columbia.edu/courses/253746/files/28042563?wrap=1). The original practical uses MNIST for EBM and Flowers102 for diffusion; Assignment 4 specifies CIFAR-10 for both, so the dataset and image shapes are changed here.
