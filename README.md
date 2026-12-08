<p align="center"><img src="docs/images/icon.png" width="128" alt=""></p>

<h1 align="center">Photo Finish</h1>

Photo Finish is a set of ComfyUI nodes for restoring old photos and finishing them so they look like photographs
again. The finishing nodes measure each image and correct it toward a target, so one setting works for photos that
start out very different. The restoration nodes straighten a print, keep the original's detail under new color, write
edit prompts for Fibo 2, and check that faces still look like the same people. Approval gates pause a long pipeline
until you've looked at the result.

![A cabinet card of three children from about 1915, wiping between the scan and the restored color photo](docs/images/hero.webp)

*A cabinet card from about 1915, cropped off its mount, restored and colorized with Fibo 2, and finished with the
Smart nodes. Face Identity Check scores the three children 0.92 to 0.97 against the scan. Fibo also painted out the
woman half hidden behind the baby on the left, who was there to hold the baby still.*

## Install

Search for Photo Finish in ComfyUI-Manager and install it, then restart ComfyUI. To install it by hand, clone this repo
into `ComfyUI/custom_nodes/`. The nodes need no Python packages beyond the ones that ComfyUI already has.

- Describe Scene Colors and Fibo Edit Prompt use a vision model. That's a local one loaded with Load CLIP (for example
  Qwen3.5), or Claude, which needs the `anthropic` package (`pip install anthropic` with ComfyUI's Python) and an API
  key. See Credentials below.
- Face Identity Check and the QA Gate's face scores download FaceNet weights (about 110 MB) the first time they run.
  See Face recognition weights below.

## Examples

The workflows are in [examples/](examples), and the photos they use are in [examples/media/](examples/media). Copy the
photos to `ComfyUI/input/photo_finish_examples/` and drag a workflow into ComfyUI. Both photos are in the public
domain (see Photo credits below).

### Finish a faded print

[01_finish_a_faded_print.json](examples/01_finish_a_faded_print.json) needs no models and runs in about 20 seconds.
The Smart nodes take the yellow cast out of a wedding portrait from the 1920s, give it back a deep black, and add
grain sized for a medium-format negative.

![A 1920s wedding portrait, wiping between the yellowed print and the finished one](docs/images/example_print.webp)

Each node prints what it measured and what it changed. On this print, Smart Color Balance found a warm cast and
applied RGB gains of 0.88, 1.01 and 1.17, and Smart Tone moved the black point from 0.169 to 0.103. Smart Saturation
left the print alone because it's nearly monochrome, and Smart Grain added nothing because the print already has more
grain than the target.

### Restore and colorize a cabinet card

[02_restore_and_colorize_a_cabinet_card.json](examples/02_restore_and_colorize_a_cabinet_card.json) made the image at
the top. Perspective Correct crops the photo off its card, Fibo Edit Prompt writes the prompt with a local vision
model, and Fibo 2 restores and colorizes the photo at 3.3 MP. The Smart nodes finish it, and Face Identity Check
compares each face with the scan. It took 7 minutes on an RTX 5080.

![The restore workflow in ComfyUI, one row of seven groups from cropping the scan to checking faces, shown in three bands](docs/images/workflow_restore.png)

Fibo redraws everything, faces included. Turn on Use Color Only to keep the scan's detail instead, with only Fibo's
color and broad light and shade on top. Faces keep their exact features, but the dust and scratches stay too, and so
does the woman that Fibo painted out.

![Two faces from the card, as the scan, Fibo's result and Color Only's result](docs/images/color_only.jpg)

![The finished photo with a green box and a similarity score on each child's face](docs/images/face_check.jpg)

The workflow needs Fibo 2 Dev and its text encoder from [Comfy-Org/Fibo-2.0](https://huggingface.co/Comfy-Org/Fibo-2.0),
flux2-vae from [Comfy-Org/ERNIE-Image](https://huggingface.co/Comfy-Org/ERNIE-Image), and Qwen3.5 9B for the prompt
from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image). Its Models note says which folder each file
goes in.

## Nodes

### Finishing

They work best in the order listed here, from Smart Color Balance to Smart Grain.

**Smart Color Balance** removes a color cast. It reads the tint of the image's most neutral pixels and corrects it
with white-balance gains in linear light. When even the most neutral pixels are clearly colored, as in a scene full of
grass and sky, it corrects less.

**Smart Tone** moves the black and white points toward targets, with a smooth roll-off at both ends instead of
clipping. Hue and chroma are kept.

**Smart Saturation** moves the image's colorfulness toward a target, so vivid and dull photos end up alike. Like a
vibrance control, it cuts vivid colors hardest, lifts muted colors most and holds back skin. It can match a reference
image instead of the target.

**Smart Halation** adds the red-orange glow that film shows around bright highlights. Only glow past a highlight's
edge is added, so a large blown-out sky doesn't turn orange, and a photo with no bright highlights gets none.

**Smart Grain** adds film grain sized in millimeters on the film format you choose, so it looks the same at any
output resolution. It measures the texture already in the image's flattest areas and adds only the difference. Put it
last, after any resizing.

### Restoration

**Perspective Correct (Corner Pin)** straightens a photo of a print that was taken at an angle. You drag four handles
onto the print's corners in the editor, and it can recover the print's real proportions and snap to a standard print
size.

**Describe Scene Colors** asks a vision model for the natural colors of the photo's setting ("blue sky, green lawn,
clear water"). It never describes the people. A filter drops phrases about people, animals, clothing and vehicles, and
a yes/no check confirms sky, clouds, water and snow before they're kept.

**Fibo Edit Prompt** writes an edit prompt in the format that Fibo 2 was trained on, which is a structured caption
of the finished photo plus a short instruction. Close portraits get full detail, while groups and distant people are
only mentioned in general terms, because Fibo 2 tends to invent people when small figures are described in detail.

**Color Only (Keep Original Detail)** takes the color and broad light and shade from a colorized image, and the fine
detail from the original at full resolution. Faces keep their exact features, expressions and grain. It finds where
the colorized frame sits in the original by itself, even if the image was stretched or cropped for the colorizer.

**Face Identity Check** compares every face in the result with the same face in the original and flags faces that
drifted toward someone else. Both images are compared in grayscale, so colorizing doesn't count as a change.

### Pipeline

**Output Names (per photo)** gives every save node a filename prefix that keeps each photo's outputs together in one
folder, with intermediate passes and web files in their own subfolders.

**QA Gate** stops the run until you approve the image. It shows the image with a slider against the original, face
similarity scores and any text. Approving re-runs the workflow, and since everything before the gate is cached, only
what comes after it runs. Approval belongs to that exact image, so a new seed or prompt locks the gate again.

**QA Video Gate** does the same for a video, with its sound, for example before a paid upscale.

**Web Export** writes web-ready files with fixed names. They are the before and after images at the same size, the
video as an MP4 that starts playing while it downloads, a poster frame, and a JSON file that lists them.

**Run If** passes a value on only when a condition is on. When it's off, nothing upstream of the value runs, and every
node that uses it is skipped, so you can switch a whole branch on and off.

## Credentials

With Claude selected, the nodes look for a key in this order and use the first one they find.

1. The file `anthropic_api_key.txt` in the ComfyUI user folder (`ComfyUI/user/`). Only ComfyUI reads it, so it can
   hold a key that you keep for ComfyUI alone.
2. `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` in ComfyUI's environment.
3. `ANTHROPIC_API_KEY` in Windows' user or system environment variables.
4. An `ant auth login` profile.

No key is ever saved in a workflow.

## Face recognition weights

Face Identity Check uses FaceNet (InceptionResnetV1) from
[facenet-pytorch](https://github.com/timesler/facenet-pytorch), whose code is MIT licensed. The weights were trained on
the VGGFace2 dataset, which is licensed for non-commercial research only, so check whether that fits your use. They
are downloaded from facenet-pytorch's release the first time a face is compared, checked against a SHA-256 hash, and
kept in `models/facenet/` in your ComfyUI models folder.

## Photo credits

- The cabinet card is by J. E. Reeves of Canning Town, London, about 1915, from the
  [National Media Museum](https://commons.wikimedia.org/wiki/File:A_cabinet_card_of_three_children_(3588770927).jpg).
- The wedding party is from 1920 to 1930, from the
  [State Library of Queensland](https://www.flickr.com/photos/statelibraryqueensland/8471996650/).

Both are on Flickr Commons.

## License

GPL-3.0-or-later, the same license as ComfyUI. See [LICENSE](LICENSE).
