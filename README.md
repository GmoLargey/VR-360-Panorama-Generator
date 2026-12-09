# VR 360 Panorama Generator

Type a description, get a 360° panorama you can look around in a VR headset.

![Example panorama](docs/example.jpg)

> ⚠️ **Not for commercial use.** The free local mode uses FLUX.1-dev, which only allows
> non-commercial use. Images made with Replicate follow Replicate's and Google's terms.

## Install (once)

1. Install **uv**: open PowerShell and paste
   `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Download this project (green **Code** button → **Download ZIP**) and unzip it.
3. Double-click **`setup.bat`**. Press **2** if you have an NVIDIA graphics card, otherwise **1**.

## Use

1. Double-click **`start.bat`**. A page opens in your browser.
2. Pick **Replicate** and paste your token from [replicate.com](https://replicate.com/account/api-tokens)
   (paid, best quality), or pick **Local GPU** (free, NVIDIA cards with 12 GB+ only).
3. Type what you want to see and click **Generate**.
4. Your images are in the **`outputs`** folder. Put the `_8k` file on your headset.

## Tips

- **Generate at 4K, then upscale for free.** Leave *Free upscale on your GPU* ticked
  to get 8K at no cost, instead of paying for 8K generation.
- Use 8K for headsets. 12K and 16K won't open in many viewers.
- Text often comes out misspelled. Ask for it on only 1–3 big signs or screens.
- Put important things "at eye level". The top and bottom of a 360 image get stretched.
- Start your prompt with: `Equirectangular 360 degree panorama, 2:1 aspect ratio, seamless left-right edges,`
  If the image still comes out the wrong shape, use the `_2x1` copy the app saves for you.

## Licence

The code is open source under the MIT licence: free to use, change and share.
The AI models it downloads have their own terms: [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)
(non-commercial), [360 LoRA](https://huggingface.co/MultiTrickFox/Flux-LoRA-Equirectangular-v3),
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3).
