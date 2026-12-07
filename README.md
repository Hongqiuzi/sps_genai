# APANPS 5560 - Assignments 1-5

I extended the class FastAPI project with word embeddings, a CIFAR-10 classifier, an MNIST GAN, CIFAR-10 image generators, and GPT-2 question answering.

See [Assignment 5](#assignment-5-from-generation-to-reasoning) for the GPT-2 endpoint and training commands.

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

I used the original 32 x 32 RGB CIFAR-10 images, downloaded and checksum-verified by torchvision. With seed 42, the official 50,000 training images were split into 45,000 training and 5,000 validation images. Labels were unused, with no resizing, cropping or flipping. EBM training adds small Gaussian noise (standard deviation 0.005) to real images, following Practical 1. The 10,000 test images were evaluated after checkpoint selection.

### Models and recorded training

The energy model uses the Module 8 Practical 1 CNN with three input channels, widths 32/64/128/128, Swish activations and linear layers 512/64/1. Pixels are scaled to [-1, 1]. The loss is mean(E(real)) - mean(E(fake)) + 0.1 * (mean(E(real)^2) + mean(E(fake)^2)). Adam uses learning rate 0.0001, betas (0, 0.999) and batch size 128. Negative sampling uses 120 Langevin steps, step size 10, noise standard deviation 0.005, an 8,192-image replay buffer and 5% fresh starts. Input gradients are clipped to 0.03 and parameter gradient norm to 0.1. Sampling uses autograd.grad with respect to images and does not update model weights.

The diffusion model retains the unconditional Practical 2 residual UNet: widths 32/64/96, a 128-channel bottleneck, two residual blocks per level, average-pooling downsampling and bilinear upsampling with skip connections. Its bottleneck is 4 x 4 for CIFAR-10. It embeds noise variance with 32 sinusoidal dimensions and frequencies from 1 to 1000. The offset-cosine schedule has signal rates 0.95 to 0.02, L1 noise-prediction loss and EMA decay 0.8. Normalization uses training-only channel means and population standard deviations.

The initial diffusion run diverged after epoch 5. I restored epoch 5, reset AdamW, lowered its learning rate from 0.001 to 0.0001 and clipped gradient norm to 1.0. The recovery phase completed 5 epochs; I selected recovery epoch 5. Failed epochs 6-10 are preserved separately. Validation uses fixed noise/times (seed 1234); it does not use test data. The selected test L1 is 0.16317.

The EBM completed 20 epochs in the retained training stages, and its selected checkpoint is epoch 20. Its test mean energies are 0.00247 on real images and 3.31139 on uniform noise. Energy values and noise-prediction loss do not measure visual realism. Complete generated grids, including seeds 7 and 123 checked after development, are in assets/. Observations: The EBM captures varied colors and local textures, but its images remain noisy and do not reliably form recognizable CIFAR-10 objects. Diffusion produces more coherent shapes and backgrounds, although fine details remain blurred. I selected recovery epoch 5, which had the lowest validation L1 in the five-epoch recovery run. Across the four complete grids, the diffusion model produces varied colors, backgrounds and coarse object shapes. Fine details remain blurred, and individual categories are not always recognizable. I did not find a grid-wide collapse to one repeated image.

### Run and retrain

The included weights run directly with the Docker commands above. No dataset download or training is needed for inference. To train new models from random initialization with the final architecture and stable settings:

```powershell
uv run python train_assignment4.py --energy-width 32 --sampling-steps 120 --energy-epochs 20 --diffusion-epochs 10 --run-dir runs/fresh
```

This starts a new experiment; it does not reconstruct the optimizer trajectory of the earlier recovery run. The local recovery script documents that procedure and requires its original checkpoints. Training history files preserve each experiment's settings and actual losses. Healthy resume checkpoints include optimizer/random state and replay samples. Inspect generated grids before accepting a new model.

The class helper entry points are get_model("Diffusion"), train_diffusion(model, data_loader, criterion, optimizer, device='cpu', epochs=10), and generate_samples(model, device='cpu', num_samples=10, diffusion_steps=100). This adaptation's training loader supplies uint8 CIFAR-10 batches; normalization happens inside the trainer. Existing GAN calls still work.

### Generate and verify

```powershell
curl.exe "http://127.0.0.1:8000/generate-energy?num_samples=10&seed=42" --output energy.png
curl.exe "http://127.0.0.1:8000/generate-diffusion?num_samples=10&seed=42" --output diffusion.png
uv run python check_assignment4.py
uv run python check_assignment3.py
uv run python check_assignment2.py
```

Both endpoints return PNG grids with 1-16 images; seed is optional (0 to 2^63-1). Four images produce a 70 x 70 PNG including padding. EBM inference starts from fresh uniform noise and uses 1024 steps with noise standard deviation 0.005; diffusion starts from Gaussian noise and uses 100 deterministic reverse steps. They do not return stored dataset or replay images. Invalid inputs return 422; missing, damaged or numerically unstable weights return 503.

Checks cover shapes, backward passes, input-gradient direction, unchanged weights during sampling, checkpoint reloads, PNG dimensions, seeds and error responses. The GitHub workflow separately builds Docker and queries old and new routes over HTTP. Passing code checks is distinct from reviewing generated images.

Class sources: [Practical 1](https://courseworks2.columbia.edu/courses/253746/files/28042565?wrap=1), [Practical 2](https://courseworks2.columbia.edu/courses/253746/files/28042604?wrap=1), [Practical 3](https://courseworks2.columbia.edu/courses/253746/files/28915258?wrap=1), and [helper-library activity](https://courseworks2.columbia.edu/courses/253746/files/28042563?wrap=1). Assignment 4 specifies CIFAR-10 for both models, overriding the datasets used in the practicals.
## Assignment 5: From Generation to Reasoning

I rebuilt my Module 9 QA checkpoint with GPT-2 small and Nectar. I used the top-ranked answer for each training question and trained rank-8 LoRA adapters on the answer tokens. The prompt and padding do not contribute to the supervised loss.

I used the Module 11 policy gradient loop to reward the format of complete replies. The final target is one line in the form **The &lt;body&gt;.** I give 0.35 for the opening word, 0.4 for the final period on a single line, and 1.5 for the full format. I subtract 0.75 for a repeated three-word sequence. REINFORCE weights the log probabilities of the generated tokens by the reply's reward minus the running baseline.

`assignment5_training_results.json` has the weight hashes, split, and scores. On the original 40 test questions, greedy format passes went from 2 to 38. The two sampled runs went from 0/80 to 70/80. Both checkpoints matched the expected keyword on 1 of the 8 short fact questions.

### Run the API

Build and start the container with these commands.

```sh
docker build -t sps-genai .
docker run --rm -p 8000:80 sps-genai
```

The build downloads the fixed public GPT-2 base revision. Inference uses the submitted RL adapter and the local base inside the image. The QA and starting RL adapters are included for reproducing the evaluation and the final training stage.

```sh
curl -sS -X POST http://localhost:8000/generate_with_llm \
  -H 'Content-Type: application/json' \
  -d '{"start_word":"What is the capital of France?","length":32}'
```

`start_word` is the complete question, using the field name from the Module 9 API. `length` is an optional token cap from 1 to 64 and defaults to 32. The endpoint returns the decoded completion in `generated_text` and a separate `format_ok` flag. Very short token caps may cut off a response.

```sh
python check_assignment5.py --url http://localhost:8000
```

The check calls all eight fixed prompts and verifies that a one-token reply is marked as incomplete.

### Rerun the final training stage

Save the [pinned Nectar parquet](https://huggingface.co/datasets/berkeley-nest/Nectar/blob/3c6b4c47fa1cc38869f9f32dce1699f7abad8b06/data/rlaif.parquet) as `rlaif.parquet`. The model download command fetches the pinned GPT-2 base. The training script checks both hashes and reconstructs the 640 training, 40 validation, and 40 test questions. New weights and results are written under the chosen output directory.

```sh
uv sync --locked --extra training
uv run --no-sync python -m app.llm_model
uv run --no-sync python train_assignment5.py --nectar rlaif.parquet --stage rl \
  --initial-rl-adapter models/gpt2-rl-start --rl-steps 12 --threads 4 \
  --output-dir runs/assignment5/replay
```

### Rebuild all three stages

The first RL run used the longer opening `The answer is`. The script saves the best validation checkpoint from that run in `gpt2-rl-start` and records its SHA-256 and QA parent. The last command continues it with the shorter opening.

```sh
uv run --no-sync python train_assignment5.py --nectar rlaif.parquet --stage sft \
  --threads 6 --output-dir runs/assignment5/rebuild
uv run --no-sync python train_assignment5.py --nectar rlaif.parquet --stage rl \
  --opening "The answer is" --rl-steps 96 --threads 6 --output-dir runs/assignment5/rebuild
uv run --no-sync python train_assignment5.py --nectar rlaif.parquet --stage rl \
  --initial-rl-adapter runs/assignment5/rebuild/gpt2-rl-start --rl-steps 12 --threads 4 \
  --output-dir runs/assignment5/rebuild
```

### Check the saved models on more questions

The original test questions are checked at 32 and 64 tokens. The extra set contains the next 40 eligible questions after the original split, with the same deduplication. Both models use greedy decoding. The recorded counts are in `assignment5_recheck.json`.

```sh
uv run --no-sync python check_assignment5.py --recheck-nectar rlaif.parquet
```
