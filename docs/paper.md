# Paper

**Pixel Flowers: Data-Efficient Class-Conditional GANs for Procedural Pixel-Art Scene Generation**

A research-style write-up of the project: problem statement, data pipeline, architecture diagrams, training
objective, the GAN-vs-diffusion comparison, ablations, results, limitations and conclusions.

[:material-file-pdf-box: Read the PDF](assets/pixel-flowers-paper.pdf){ .md-button .md-button--primary }
[:material-github: LaTeX source](https://github.com/Once-1296/my-torch-journey/tree/main/paper){ .md-button }

Build it from source:

```bash
python paper/make_figures.py                 # charts and images (needs outputs/ from training)
cd paper && latexmk -pdf pixel-flowers-paper.tex
```
