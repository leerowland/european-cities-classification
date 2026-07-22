# European Cities Classification — A Cross-Modal Explainability Study

**MSc Neural Networks & Deep Learning group coursework — 77%**

> This repo contains **Part B** of a two-part assignment (open-ended model/dataset experimentation). Part A (a fixed CIFAR-10 architecture spec) was a separate, more evenly-shared group deliverable and isn't included here — Part B is where individual contribution was clearest and the more interesting work happened.

## The idea

Rather than just training one model well, we used three differently-abled "views" of the same 5-city image classification task to interrogate *what* each model was actually learning:

1. **MobileNetV3 (RGB)** — standard transfer learning baseline
2. **MobileNetV3 (Greyscale)** — same architecture, first conv layer adapted to single-channel input, to see what survives without colour
3. **EfficientAT (Greyscale)** — a model pretrained for *audio* classification on AudioSet, repurposed to classify greyscale images. Deliberately unconventional: a model with no visual priors, but a very different feature-extraction hierarchy.

We then implemented **Grad-CAM from scratch** (via forward/backward hooks) to visualise attention for all three models on the same images, and ran a structured manual annotation study — coding each heatmap against a defined feature taxonomy (edges, geometry, cables, road/shopfront, etc.) — to turn qualitative attention maps into comparable data across models.

## Results

| Model | Accuracy |
|---|---|
| MobileNetV3 (RGB) | 72.0% |
| MobileNetV3 (Greyscale) | 67.9% |
| EfficientAT (Audio, on greyscale images) | 56.9% |

- **Colour turned out to be a smaller factor than pre-training domain.** The RGB→greyscale drop was modest (~4 points), but the gap to the audio-pretrained model was much larger — suggesting *what* a model was pretrained on matters more than whether it sees colour.
- **The audio model still beat random chance (20%) by ~3x**, despite having never seen a natural image before. This supports the idea that early convolutional layers learn generic, transferable features (edges, gradients) regardless of source domain.
- **Grad-CAM confirmed *why*:** the greyscale (visually-pretrained) model focused on sharp edges and structural geometry — building architecture, road edges — while the audio-pretrained model focused on broader texture and horizontal banding, consistent with a spectrogram-trained model looking for repeating patterns rather than objects.

## Key finding

All three models disproportionately attended to **overhead cables/wires** — a feature that correlates with certain cities but isn't semantically meaningful for "what city is this." That's a shortcut-learning signature: the models were likely latching onto early-layer, high-contrast edge patterns rather than genuine city characteristics. Cable presence was tracked and highlighted rates compared directly between the greyscale and audio-derived models.

## My contribution

- Proposed Grad-CAM/XAI as the experimental focus for Part B
- Built the Grad-CAM implementation and the quantitative evaluation pipeline
- Designed and ran the manual heatmap review study: built the shared coding questionnaire, briefed the team, selected the annotation sample (based on 6 confidence categories), and covered a teammate's review section during illness
- Noticed the overhead-cable pattern mid-study, added extra coding questions to test it specifically, and re-reviewed the full sample to gather that data
- Managed study outputs (published the annotated dataset to Hugging Face for the team to analyse independently)
- Led the write-up and figures for the Part B results/conclusion
- Optimised the Grad-CAM pipeline to use batch processing instead of a per-image loop, so it would reliably run on CPU inside a Colab session

## Stack

PyTorch, torchvision (MobileNetV3), [EfficientAT](https://github.com/fschmid56/EfficientAT), Grad-CAM (custom), Hugging Face Datasets/Hub, pandas, seaborn

## Model weights

All three trained models are hosted on Hugging Face:
- [MobileNetV3 (RGB)](https://huggingface.co/LeeRowland1996/european-cities-mobilenet-efficientat/resolve/main/mobilenet_rgb_weights.pth)
- [MobileNetV3 (Greyscale)](https://huggingface.co/LeeRowland1996/european-cities-mobilenet-efficientat/resolve/main/mobilenet_greyscale_weights.pth)
- [EfficientAT (Audio, on greyscale)](https://huggingface.co/LeeRowland1996/european-cities-mobilenet-efficientat/resolve/main/efficientAT_audio_weights.pth)

## Full report

See [`european-cities-classification-report-excerpt.pdf`](./european-cities-classification-report-excerpt.pdf) for the complete write-up, methodology, and results (Part 2 only, student ID numbers removed).
