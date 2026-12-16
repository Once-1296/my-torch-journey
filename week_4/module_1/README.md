# Week 4 · Module 1: convolutional autoencoder

Squeeze FashionMNIST images through 32 numbers and rebuild them. The decoder half
(small vector → image) is exactly what a GAN generator is, so this is where you learn
how networks *grow* images.

## Concepts
- Encoder/decoder, bottleneck (latent space), self-supervised loss (target = input)
- Downsampling with stride-2 convs instead of MaxPool
- Upsampling two ways: `ConvTranspose2d` vs `Upsample + Conv2d`, and where checkerboard artifacts come from
- Scaling data to `[-1, 1]` to match `Tanh`
- Keeping a small dataset entirely on the GPU (`mnist_data.py`, no DataLoader)

## Files
| file | what |
|---|---|
| `mnist_data.py` | loads MNIST / FashionMNIST as GPU tensors (32×32, [-1, 1]). **Reused by all week 4 modules** |
| `model.py` | `Encoder`, `Decoder(mode)`, `AutoEncoder` |
| `train_and_save.py` | trains one AE per up-sampling mode, saves `reconstructions.png` |
| `latent.py` | interpolation between images + decoding random codes |

```bash
python train_and_save.py   # ~1 min
python latent.py
```
Outputs go to `outputs/week_4_module_1/`.

## Try / answer
1. Compare test MSE of `transpose` vs `upsample`. Zoom into `reconstructions.png`: can you see a
   grid pattern anywhere? (On FashionMNIST it's subtle. It gets obvious in GANs and on color images.)
2. Set `LATENT_DIM` to 2, 8, 128. How does reconstruction quality change? Is there a point where more stops helping?
3. In `interpolation.png`, do the in-between images look like real clothes, or like two images faded together?
4. `random_codes.png` decodes random noise. Why does it look worse than the interpolations? What would
   you need to *force* on the latent space so that any random code decodes to a real-looking item?
   (This leads to VAEs, and GANs solve the same problem in a different way.)
5. Remove the `BatchNorm2d` layers from `up_block`/`down_block`. Faster or slower to train?
