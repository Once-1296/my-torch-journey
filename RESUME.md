# Resume snippet: Pixel Flowers

Copy-paste text for a CV's **Projects** section. Each bullet follows action verb + technology + measurable result.
It's written as plain text with standard bullets so applicant tracking systems (ATS) parse it cleanly. Before
sending, swap in the exact phrases from the job description (see "Tailoring").

---

## Full entry (5 bullets)

**Pixel Flowers: Generative AI Desktop App** | PyTorch, GANs, Diffusion Models, ONNX, GitHub Actions | Dec 2026
github.com/Once-1296/my-torch-journey

- Designed and trained a class-conditional GAN in PyTorch (self-attention, spectral-normalized projection discriminator, hinge loss, DiffAugment, EMA) generating 128x128 images across 5 classes; reduced Frechet distance by 54% (54.9 to 25.5) and reached 93.3% classification accuracy against a 94.5% real-data ceiling.
- Built a computer vision data-curation pipeline using OWLv2 object detection, U2-Net background removal and CLIP zero-shot filtering, converting 4,317 noisy photos into 2,446 clean training images and cutting the worst class's error 5x (FD 151 to 28).
- Benchmarked a DDPM/DDIM diffusion model with classifier-free guidance against the GAN under identical data and compute; the GAN achieved 2x lower Frechet distance (52.9 vs 111.9), and debugged a sampler clipping error that had dropped diffusion accuracy to 59%.
- Developed a model evaluation framework (accuracy, diversity and FID-style Frechet distance using a fine-tuned ResNet18) to select checkpoints; trained on a 6 GB laptop GPU in 2.25 hours with bf16 mixed precision (1.75x faster, half the memory).
- Deployed a cross-platform Python desktop app by exporting models to ONNX and running ONNX Runtime on CPU; removed PyTorch and OpenCV dependencies to shrink the bundle from ~4 GB to ~110 MB, and automated Linux, Windows and macOS builds with self-tests in a GitHub Actions CI/CD pipeline.

## Short entry (3 bullets)

**Pixel Flowers: Generative AI Desktop App** | PyTorch, GAN, ONNX, CI/CD | github.com/Once-1296/my-torch-journey

- Trained a class-conditional GAN in PyTorch with self-attention, spectral normalization and DiffAugment on 2,446 curated images, reducing Frechet distance by 54% and reaching 93.3% classification accuracy (real-data ceiling 94.5%).
- Built the training data with OWLv2 object detection, U2-Net segmentation and CLIP filtering, and showed the GAN beat a DDPM/DDIM diffusion model with classifier-free guidance by 2x on Frechet distance under the same compute budget.
- Shipped a CPU-only desktop app via ONNX Runtime and PyInstaller (bundle ~4 GB to ~110 MB) with automated Linux, Windows and macOS builds and self-tests in GitHub Actions.

## One line (for a summary or a tight projects section)

Built and shipped Pixel Flowers, a PyTorch GAN that generates pixel-art scenes, trained on 2,446 curated images (54% lower Frechet distance than the previous version, 2x better than a diffusion baseline) and deployed via ONNX Runtime as a ~110 MB cross-platform desktop app with GitHub Actions CI/CD.

## Skills line

**Machine Learning:** PyTorch, Deep Learning, Generative AI, GANs, Diffusion Models (DDPM, DDIM, Classifier-Free Guidance), Convolutional Neural Networks, Transfer Learning, Self-Attention, Mixed Precision Training, Model Evaluation (FID)
**Computer Vision:** Object Detection (OWLv2, Faster R-CNN), Image Segmentation (U2-Net), CLIP, Data Augmentation, Image Processing (NumPy, Pillow)
**MLOps / Deployment:** ONNX, ONNX Runtime, Model Export, PyInstaller, GitHub Actions, CI/CD, Cross-Platform Packaging (Linux, Windows, macOS)
**Tools:** Python, NumPy, Matplotlib, Tkinter, Git, Linux, LaTeX, MkDocs

---

## Tailoring (this is where ATS scores are won)

An ATS scores a resume against **one specific job description**, so no fixed text has a guaranteed score. To raise
the match:

1. **Mirror the posting's exact wording.** If it says "deep neural networks", "computer vision", "model deployment",
   "MLOps" or "TensorFlow/PyTorch", use those exact strings in a bullet or the skills line. ATS matching is mostly
   literal.
2. **Keep both forms of acronyms** the first time: "Generative Adversarial Network (GAN)", "Continuous Integration (CI/CD)",
   "Frechet Inception Distance (FID)".
3. **Pick the bullets that match the role:**

| role | lead with |
|---|---|
| ML engineer / research | GAN training, diffusion benchmark, evaluation framework |
| Computer vision | data-curation pipeline (detection, segmentation, CLIP) |
| MLOps / ML platform | ONNX deployment, bundle size, GitHub Actions CI/CD |
| Software engineer | cross-platform app, CI/CD, dependency removal, debugging |

4. **Formatting that parses:** a single column, standard headings ("Projects", "Skills", "Experience"), plain bullets,
   no tables, text boxes, icons or images, dates as "Dec 2026", and a .docx or text-based PDF.
5. **Keep every number true and explainable.** Each one is backed by `pixel_flowers/README.md`, the
   [docs site](https://once-1296.github.io/my-torch-journey/) and the paper (`paper/pixel-flowers-paper.pdf`), so
   an interviewer can follow up on any of them.

### Keyword bank

Use the ones the posting asks for: PyTorch, Python, deep learning, machine learning, generative AI, generative
models, GAN, diffusion models, DDPM, DDIM, classifier-free guidance, CNN, ResNet, transfer learning, self-attention,
spectral normalization, data augmentation, mixed precision, bf16, GPU training, CUDA, model evaluation, FID, computer
vision, object detection, image segmentation, CLIP, zero-shot classification, data pipeline, data cleaning, ONNX,
ONNX Runtime, model deployment, inference optimization, MLOps, CI/CD, GitHub Actions, PyInstaller, cross-platform,
desktop application, Tkinter, NumPy, Matplotlib, Git, Linux, technical writing, LaTeX, documentation.

### Where the numbers come from

| claim | source |
|---|---|
| FD 54.9 → 25.5 (−54%), accuracy 93.3% vs 94.5% real | v4 results table, measured on the v4 heads with the v4 judge |
| 4,317 photos → 2,446 images; rose FD 151 → 28 | data pipeline and per-class results |
| GAN FD 52.9 vs diffusion 111.9; diffusion at 59% before the sampler fix | GAN vs diffusion results |
| 2 h 15 min, 6 GB GPU, bf16 1.75× faster with half the memory | training log, `train.py` |
| ~4 GB → ~110 MB, 3 OSes in GitHub Actions | release `v1.1` archives (107-113 MB), `build-app.yml` |
