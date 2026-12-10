# Image upscaling with EDSR and LapSRN

A small Streamlit app that makes a photo four or eight times larger with two pretrained neural networks: EDSR (x4) and LapSRN (x8). You upload a picture, pick a model, see the original and the larger copy side by side, and download the result as a PNG. It runs on an ordinary laptop CPU; no graphics card is needed.

I first built it in 2023 as a learning project on image super-resolution.

Project page: https://rafsunsheikh.github.io/image_upscaling/

## How to run

You need Python 3.11 or newer (tested on Python 3.14). The two model files are already in this repository, so there is nothing else to download.

```sh
git clone https://github.com/rafsunsheikh/image_upscaling.git
cd image_upscaling
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501, choose a model, and upload a JPG or PNG.

**Stay on OpenCV 4.** OpenCV 5 can no longer read the TensorFlow `.pb` model files, so `requirements.txt` pins `opencv-contrib-python` below version 5. If you install OpenCV 5 anyway, the app stops with a message that says so.

### Run the tests

```sh
pip install pytest
python -m pytest
```

The tests check that each model makes the picture the right size, that an unknown model name or a non-image file is refused with a clear reason, that OpenCV 5 is refused with its reason, and that the Streamlit page renders.

### Make the demo pictures and numbers again

```sh
pip install scikit-image
python demo/make_demo.py
```

This shrinks two sample photos, grows them back with plain bicubic resizing and with each model, times every step, and writes the pictures to `docs/img/` and the numbers to `docs/results.json`.

## Results and limits

Measured on an Apple M1 Max CPU with OpenCV 4.14 (median of five runs). The computer was busy with other work, so read the times as rough.

| Photo | Model | Input to output | Time | Bicubic score | Model score |
|---|---|---|---|---|---|
| Cat | EDSR x4 | 112 x 74 to 448 x 296 | 0.83 s | 30.21 dB | 30.40 dB |
| Cat | LapSRN x8 | 56 x 37 to 448 x 296 | 0.09 s | 27.01 dB | 26.57 dB |
| Coffee cup | EDSR x4 | 150 x 100 to 600 x 400 | 1.35 s | 25.89 dB | 26.66 dB |
| Coffee cup | LapSRN x8 | 75 x 50 to 600 x 400 | 0.15 s | 23.65 dB | 23.74 dB |
| Coffee cup | EDSR x4 | 600 x 400 to 2400 x 1600 | 29.4 s | not measured | not measured |
| Coffee cup | LapSRN x8 | 600 x 400 to 4800 x 3200 | 10.1 s | not measured | not measured |

Scores are PSNR against the sharp original photo; higher means closer. The last two rows start from the full photo, so there is no sharper original to compare with.

- EDSR beat plain bicubic resizing on both photos, by a little. LapSRN at eight times was about level with bicubic, and on the cat it scored slightly lower.
- Neither model can invent detail that the small input never held. They make edges cleaner; they do not recover fine texture.
- EDSR is slow on large pictures: a 600 x 400 photo took about half a minute on the CPU.
- The app works on the whole picture in memory. Large uploads make large results (eight times wider and taller), which can use a lot of memory.

## What changed in this release

- Colours were swapped in the app (OpenCV gives images in blue, green, red order). The app now tells Streamlit that, so colours are right.
- The download button crashed with "Invalid binary data format". It now gets real PNG bytes.
- Model loading moved to `upscaler.py`, is cached, and gives clear messages for an unknown model, a file that is not an image, or OpenCV 5.
- `stable_diffusion_upscaler.py` saved its result with OpenCV, which cannot save that kind of image object. It now uses the image's own save method. This script is separate from the app, needs `torch` and `diffusers`, and was not run for this release.
- Added `requirements.txt`, tests, the demo script and the project page in `docs/`.

## Files

- `app.py`: the Streamlit app.
- `upscaler.py`: loads a model, reads an upload, writes a PNG.
- `EDSR_x4.pb`, `LapSRN_x8.pb`: the pretrained models (see Credits).
- `image_upscaling_with_lapsrn.py`: an early script that upscales one picture with LapSRN: `python image_upscaling_with_lapsrn.py photo.jpg`.
- `stable_diffusion_upscaler.py`: an experiment with the Stable Diffusion x4 upscaler (not used by the app).
- `demo/make_demo.py`: makes the pictures and numbers on the project page.
- `tests/`: the tests.
- `docs/`: the project page.

## Credits

- **EDSR**: "Enhanced Deep Residual Networks for Single Image Super-Resolution" by Bee Lim, Sanghyun Son, Heewon Kim, Seungjun Nah and Kyoung Mu Lee, CVPR Workshops 2017. `EDSR_x4.pb` is the same file, byte for byte, as `models/EDSR_x4.pb` in [Saafke/EDSR_Tensorflow](https://github.com/Saafke/EDSR_Tensorflow) (Apache License 2.0).
- **LapSRN**: "Deep Laplacian Pyramid Networks for Fast and Accurate Super-Resolution" by Wei-Sheng Lai, Jia-Bin Huang, Narendra Ahuja and Ming-Hsuan Yang, CVPR 2017. `LapSRN_x8.pb` is the same file, byte for byte, as `export/LapSRN_x8.pb` in [fannymonori/TF-LapSRN](https://github.com/fannymonori/TF-LapSRN) (Apache License 2.0).
- **OpenCV** `dnn_superres` module (Apache License 2.0) runs the models, and **Streamlit** (Apache License 2.0) draws the app.
- **Test photos on the project page**: "Chelsea the cat" by Stefan van der Walt and "coffee" by Rachel Michetti, both CC0, from the [scikit-image sample data](https://scikit-image.org/docs/stable/api/skimage.data.html).
- **Type on the project page**: Stack Sans by the Stack Sans Project Authors, SIL Open Font License 1.1 (`docs/fonts/OFL.txt`).

## Licence

The code in this repository is under the MIT License (see `LICENSE`). The model files, photos and fonts keep their own licences, listed in Credits.
