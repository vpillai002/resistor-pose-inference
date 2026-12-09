# Pose Model Inference Example

This repo contains helpers to work with YOLO, supervision KeyPoints, and Breadboard-Classifier types. It also contains a demo CLI that takes in paths to images or directories of images and writes debug images annotated with their detections, alongside a minimal vision model json from the Breadboard-Classifier repo.

It basically just snaps the detected keypoints to their nearest neighbor pinhole position


## Setup
clone the repo and move the checkpoints you want from https://drive.google.com/drive/folders/1q1aeZAD8EObkU-Xv94Z3PWu0Ct1-8Mno?usp=drive_link into `resistor-pose-inference/checkpoints`

Then:
```bash
cd resistor-pose-inference
uv sync
```
Will install the dependencies. This may take a while if you have slow internet and don't happen to already have the correct torch and cuda versions installed


## Usage

```
uv run inference.py examples --model=checkpoints/rf-detr-704-square-norm-synth10kv0-rp170.pth
```

will write annotated images and minimal vision model json files to subdirectories of `./results` by default. The output directory can be changed with `-o path/to/dir`

The json files can be loaded by `breadboard.netlist.Netlist.from_json`


## Options

```
usage: inference.py [-h] [-o OUTPUT] [--model MODEL] [--model-space {canonical,raw}] [--input-space {canonical,raw}] [--model-type {yolo,rf-detr}] [--conf CONF] [--component-type {led,resistor,wire}] [--device DEVICE] inputs [inputs ...]

Detect resistors, LEDs or jumper wires in an image using a pose model

positional arguments:
  inputs                image files or directories

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   path to the top level output directory (default: results)
  --model MODEL         path to the rf-detr or yolo model checkpoint to use. Defaults to checkpoints/rf-detr-704-square-norm-synth10kv0-rp170.pth for resistors, and is required for --component-type led and wire (default: None)
  --model-space {canonical,raw}
                        what space is assumed by the model (rectified or not) (default: canonical)
  --input-space {canonical,raw}
                        what space the input images are in (rectified or not) (default: raw)
  --model-type {yolo,rf-detr}
                        autodetected from file extension if left empty (default: None)
  --conf CONF           uses the default confidence from the checkpoint if left empty (default: None)
  --component-type {led,resistor,wire}
                        what component the model's class 0 detects (independent of --model-type) (default: resistor)
  --device DEVICE       device to run the model on, e.g. cpu, cuda, cuda:0 or mps. Leave empty to let the framework choose (RF-DETR LED models default to cpu) (default: None)
```

### Hole names

Hole names in the json, the debug images and `keypoints_to_components` are not Breadboard-Classifier's own template labels. They come from `physical_holes()` in `physical_holes.py`, which relabels the base grid of holes without moving any coordinates: the row letter is reversed (`a`<->`j`, `b`<->`i`, `c`<->`h`, `d`<->`g`, `e`<->`f`) and the column becomes `64 - column`. For example the hole that Breadboard-Classifier's template calls `e12` is called `f52`, and `a1` is called `j63`. Power rail holes (`p1+:9`, `p2-:21`, ...) keep their original names. `helpers.py` imports `physical_holes` under the name `template_holes`, so anything that wants these names should use `helpers.hole_at` or `physical_holes`, not `breadboard.rectify.template_holes`, which is the other convention.

- Strips map to strips under this relabelling, so which holes are electrically joined is the same in both conventions, and the checker's verdicts do not depend on the convention as long as one circuit uses only one of them. The tests check this.
- It is not the convention Breadboard-Classifier's own board model uses. Its geometry (`breadboard.board.hole_position`) agrees with its template labels and not with these ones. Anything that uses that geometry or the photo overlay helpers (`Rectification.to_photo`, `photo_holes`) will put these hole names in the wrong place. Which convention matches the labels printed on the board has not been checked against a real photo.
- Do not change the row, column or rail mapping without agreeing it first. `tests/test_component_conversion.py` pins the current mapping, so a change shows up as failing tests.

### LEDs

`--component-type led` treats class 0 of a standalone, LED-only model as an LED whose two keypoints are its legs. The model must predict class id 0 and exactly two keypoints. The json uses the Breadboard-Classifier `led` type with pins `anode` and `cathode`, and `"attrs": {"direction": "unknown"}`. The two endpoint keypoints do not establish polarity, so the first keypoint is only labelled `anode` as a placeholder and the checker matches the LED either way round. The netlist is named `<image> leds` instead of `<image> resistors`.

```
uv run inference.py examples --component-type led --model=path/to/led-model.pt
```

- **The checkpoint must be given explicitly.** The default checkpoint is a resistor model, so `--component-type led` without `--model` (or `run()` with `model_path=None`) exits with an error instead of reading resistor detections as LEDs. This only guarantees that a checkpoint was chosen on purpose: nothing checks that the file really is an LED model, and a resistor checkpoint passed explicitly will still be converted as LEDs.
- **Outputs are kept separate.** Resistor outputs are written to `<output>/<checkpoint name>/` as before; LED outputs are written to `<output>/led/<checkpoint name>/`, so a resistor and an LED checkpoint with the same file name no longer overwrite each other. Two checkpoints with the same file name of the same component type still share a directory.
- **Predictions are validated.** Conversion raises a `ValueError` for a missing, negative or out-of-range class id (for example from a model that also detects other classes), and for a detection whose keypoint count does not match the component (two for both resistors and LEDs).
- **Polarity.** An LED's `direction` is always `unknown` unless `keypoints_to_components` is called with `polarity_known=[True]` for its class, which means the model's keypoint order is established as anode then cathode. That is not used by `inference.py`, and it requires `dedup=False` because deduplication merges detections that share holes in either order.

The conversion can be exercised without a trained model using simulated predictions:
```bash
uv run python -m unittest discover -s tests -t .
```
The tests build synthetic keypoints from the real hole coordinates, and also run real `ultralytics` `Results` objects through `predict_yolo`. The YOLO and RF-DETR models themselves, image loading and board rectification are mocked, so the tests do not show how a real checkpoint behaves.

### Jumper wires

`--component-type wire` treats class 0 of a standalone, wire-only model as a jumper wire whose two keypoints are its two ends.

```
uv run inference.py examples --component-type wire --model=path/to/wire-model.pt
```

- **Schema.** The json uses the Breadboard-Classifier `wire` type: pins named `"1"` and `"2"`, no polarity, and no `attrs` (the dependency only allows a `direction` on an LED, and never uses a wire's colour). A wire's two ends are interchangeable, so the same wire detected in either order has the same id and the same holes, and only which end is called `"1"` differs. The netlist is named `<image> wires`.
- **Endpoints** are snapped to the nearest hole like the other components, and can be board holes or power rail holes, for example `i27` and `p2-:21`. Hole names follow the convention above.
- **The checkpoint must be given explicitly**, and outputs are written to `<output>/wire/<checkpoint name>/`, for the same reasons as for LEDs. Resistor, LED and wire outputs for the same checkpoint file name no longer overwrite each other.
- **Predictions are validated** in the same way: the model must predict class id 0 and exactly two keypoints.
- **Running the checker.** The json can be checked with Breadboard-Classifier, for example `python -m breadboard check <json>`; a wire with both ends in one strip or on one rail is reported as a shorted component. The checks that involve power (a wire joining power to ground, an LED without a resistor) and the comparison with a lab need the Metro Mini (`mcu`) in the circuit, because it supplies power and ground and anchors the match; without one they find nothing, and a circuit can wrongly match a lab. This tool does not detect the Metro Mini. The resistor, LED and wire models each write their own json when run separately; they are not combined into one circuit yet.

### Device

`--device cpu` (or `cuda`, `cuda:0`, `mps`, ...) runs the model on that device for any component type and either framework. The two frameworks take the device in different places: RF-DETR when the model is built (a model config field), and YOLO as an argument to each prediction. Without `--device`, nothing changes from before: RF-DETR LED models are built on the CPU (the Mac compatibility fix), and every other model is left to its framework's own choice of device.

## API Example

If you don't care about paving over the differences between checkpoints this is a smaller example than `inference.py` for running the model that shows the main steps.

```python
from breadboard.rectify import load_photo, rectify
from rfdetr import RFDETRKeypointPreview
from helpers import keypoints_to_components

model = RFDETRKeypointPreview(pretrain_weights="checkpoints/rf-detr-704-square-norm-synth10kv0-rp170.pth")

class_names = ["resistor"]

rect = rectify(load_photo("examples/_MG_8272.JPG"))
if rect is None or not rect.ok:
    raise SystemExit("Failed to rectify the image")

rectified_image = rect.canonical

keypoints = model.predict(rectified_image)

for c in keypoints_to_components(class_names, keypoints):
    print(c.type, [p.hole for p in c.pins.values()])

# resistor ['p1+:9', 'e3']
# resistor ['p1+:45', 'g42']
# resistor ['d28', 'c23']
# resistor ['h45', 'h34']
# resistor ['e16', 'i16']
```

Basically just rectify the image before running it through the model if that's what it was trained on. `keypoints_to_components` is a simple helper that converts `supervision` `KeyPoints` objects to lists of `Component`s from Breadboard-Classifier. In the process it also snaps the raw predicted keypoint positions to their closest breadboard pinhole, and merges detections that share identical pinholes.

## Datasets

`rp170` is the real image dataset used in these checkpoints: https://drive.google.com/file/d/1KQBOJMpaBLqgEBzrtLQNEKsB7ndpKuRj/view?usp=drive_link

This version was rectified to canonical space before training and the keypoints of each instance are ordered by x coordinate

Despite the file count there are only 170 breadboards represented. Each is duplicated 5 times, either by changing the lighting for tripod photos or by literally duplicating the same image 5 times to match the training weight of the tripod photos. Images were rectified after duplication, and many failed so were dropped from the dataset. Images were split into train/val sets in groups based on the background, so there shouldn't be any crossover.

The raw dataset can be found at https://drive.google.com/file/d/1xsoI4EqDbpgFsjT0hOp4PMmeqRH36CpI/view?usp=drive_link

`synth10kv0` is the synthetic blender image dataset: https://drive.google.com/file/d/1VhsgYxYJrp4O3tHwkYKaG6awif6WY5qO/view?usp=drive_link

This version was *not* rectified before training. The keypoints of each instance are also ordered by x coordinate.

## Checkpoints

| Checkpoint                                   | --model-space | training       | F1*     | res       | notes                                                               |
|----------------------------------------------|---------------|----------------|---------|-----------|---------------------------------------------------------------------|
| rf-detr-704-square-norm-rp170.pth            | canonical     | real only      | 0.784   | 704x704   |                                                                     |
| rf-detr-704-square-norm-synth10kv0-rp170.pth | canonical     | synthetic+real | 0.913   | 704x704   |                                                                     |
| rf-detr-704-square-norm-synth10kv0.pth       | raw***        | synthetic only | 0.760** | 704x704   |                                                                     |
| yolo26s_aug_closs_v1-3_rp170.pt              | canonical     | real only      | 0.665   | 1024x1024 | older checkpoint, not sure exactly how it was configured or trained |
| yolo26s_aug_photo_flip_synth10kv0-rp170-2.pt | canonical     | synthetic+real | 0.830   | 1024x1024 | retrained for more epochs with a lower learning rate                |
| yolo26s_aug_photo_flip_synth10kv0-rp170.pt   | canonical     | synthetic+real | 0.843   | 1024x1024 |                                                                     |
| yolo26s_aug_photo_flip_synth10kv0.pt         | raw***        | synthetic only | 0.833** | 1024x1024 |                                                                     |

\* Take the F1 scores with a massive grain of salt because of the tiny val set from the same cameras, components, and (mostly) environments as the training data. Detections were deduplicated by identical hole coverage and counted as correct if both holes of the detected resistor matched a label.

\*\* The synthetic models were trained on raw images but evaluated on rectified images like the rest of the models. This might deflate their scores somewhat because they had never seen images so zoomed in.

\*\*\* the raw synthetic images were all 2048x1024, and since RF-DETR stretches images to square it performs worse than usual on images with different aspect ratios

Other Notes for all checkpoints:
- I think the underlying ultralytics/roboflow inference code handles resizing and preprocessing automatically so you shouldn't need to care about the resolution of the images you feed it
- canonical is the default for --model-space if you don't pass anything
- "raw" images are more like a close crop since I tried to take well centered easy images where the breadboard was large in the frame
- synthetic+real checkpoints were trained in 2 stages, first on the pure synthetic dataset then on the pure real dataset

I don't really have much to say about the checkpoint training because it was so poorly planned and documented. Probably just that it's much better to spend time taking more pictures than tweaking augmentation configs aimlessly by hand. They used heavy photometric augmentation and only flip + the default geometric augmentations for YOLO.

Because resistors are symmetric the choice of which keypoint is kp0 is arbitrary. For all these checkpoints, the datasets were preprocessed to sort the keypoints by x position, so for each resistor kp0 is the keypoint with the smallest x coordinate and kp1 is the keypoint with the largest. Since resistors are most likely going to be axis-aligned with the board, I tried training models sorted by x+y but ran into problems with the built in augmentations not preserving that identity through nonuniform scale and flips. It might be a good idea to either stay simple or lean more on AI to do this kind of troubleshooting since it can take the time to read through the underlying training and augmentation code.

## Limitations

### Checkpoint Limitations:
1. The model struggles with vertical resistors. It can't predict which end is kp0 and which is kp1, they are sorted by x coordinate
2. Low accuracy in general
3. Poorly evaluated and undocumented training
4. Not trained on any real kit photos or components
            
    Performance is evaluated on the random collection of resistors and jumper wires I had lying around and not on the kit components

5. Only trained on resistors
6. Tiny dataset of 170 breadboards, with the validation set containing only ~35

### Code Limitations:
1. No per-keypoint confidence or fault detection of any kind

    It might be important to look into downweighting detections that overlap some of their keypoints with other, higher confidence detections

    It might be possible to extract a useful confidence signal from keypoint snapping distance and the covariance matrix. The latter is not reliable with these checkpoints, but that might change with a proper dataset

2. Very basic deduplication that removes detections that share all pinholes only

3. Largely assumes classes will be resistors or resistor-like


