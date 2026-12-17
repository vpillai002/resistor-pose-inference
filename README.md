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

The Drive folder holds the resistor checkpoints only. The LED and jumper wire checkpoints used by the combined circuit and the final evaluation (`led_round2.pth`, `wire_round2.pth`) are not in that folder or in this repository (`checkpoints/*` is ignored by Git): get them from Daniel through the team's channel. The files the final evaluation used had these SHA-256 hashes, so you can confirm you have the same ones:

```
9c6220f3cd78e34bfa2d62fce6c0051dc86e9b734d3cd9185c8ed9e67e241fc9  checkpoints/rf-detr-704-square-norm-synth10kv0-rp170.pth
9f6516c7a3b838987b146f84a4d40c96db3254b27d89a5848f6ef1acd2730af0  checkpoints/led_round2.pth
ef0ad4aece06ae2282ce792cbfabc9fbfa3444ffb1a11ab95063d0550a652383  checkpoints/wire_round2.pth
```


## Usage

```
uv run inference.py examples --model=checkpoints/rf-detr-704-square-norm-synth10kv0-rp170.pth
```

will write annotated images and minimal vision model json files to subdirectories of `./results` by default. The output directory can be changed with `-o path/to/dir`

The json files can be loaded by `breadboard.netlist.Netlist.from_json`


## Options

```
usage: inference.py [-h] [-o OUTPUT] [--model MODEL] [--model-space {canonical,raw}] [--input-space {canonical,raw}] [--model-type {yolo,rf-detr}] [--conf CONF] [--component-type {led,resistor,wire}] [--device DEVICE] [--circuit MANIFEST]
                    [--lab LAB]
                    inputs [inputs ...]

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
  --circuit MANIFEST    run every model in this circuit manifest (json) on the images and write one combined circuit per image. The per-model options above (--model, --model-type, --model-space, --conf, --component-type, --device) are set in the
                        manifest instead (default: None)
  --lab LAB             with --circuit, a lab json (the intended circuit) to check each circuit against. Exits with status 1 if any circuit does not pass (default: None)
```

### Hole names

Hole names in the json, the debug images and `keypoints_to_components` are not Breadboard-Classifier's own template labels. They come from `physical_holes()` in `physical_holes.py`, which relabels the base grid of holes without moving any coordinates: the row letter is reversed (`a`<->`j`, `b`<->`i`, `c`<->`h`, `d`<->`g`, `e`<->`f`) and the column becomes `64 - column`. For example the hole that Breadboard-Classifier's template calls `e12` is called `f52`, and `a1` is called `j63`. Power rail holes (`p1+:9`, `p2-:21`, ...) keep their original names. `helpers.py` imports `physical_holes` under the name `template_holes`, so anything that wants these names should use `helpers.hole_at` or `physical_holes`, not `breadboard.rectify.template_holes`, which is the other convention.

- Strips map to strips under this relabelling, so which holes are electrically joined is the same in both conventions, and the checker's verdicts do not depend on the convention as long as one circuit uses only one of them. The tests check this.
- It is not the convention Breadboard-Classifier's own board model uses. Its geometry (`breadboard.board.hole_position`) agrees with its template labels and not with these ones. Anything that uses that geometry or the photo overlay helpers (`Rectification.to_photo`, `photo_holes`) will put these hole names in the wrong place. The supplied mapper documentation reports that Breadboard-Classifier’s template labels matched the printed labels in the development photos. The team’s choice of user-facing labels remains open.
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
- **Running the checker.** The json can be checked with Breadboard-Classifier, for example `python -m breadboard check <json>`; a wire with both ends in one strip or on one rail is reported as a shorted component. The checks that involve power (a wire joining power to ground, an LED without a resistor) and the comparison with a lab need the Metro Mini (`mcu`) in the circuit, because it supplies power and ground and anchors the match; without one they find nothing, and a circuit can wrongly match a lab. A single model's json has no Metro Mini, so it is only useful for the shorted-component rule; see [Combined circuit](#combined-circuit) for a complete circuit. Run on its own, each of the resistor, LED and wire models writes its own json; `--circuit` combines them into one.

### Device

`--device cpu` (or `cuda`, `cuda:0`, `mps`, ...) runs the model on that device for any component type and either framework. The two frameworks take the device in different places: RF-DETR when the model is built (a model config field), and YOLO as an argument to each prediction. Without `--device`, nothing changes from before: RF-DETR LED models are built on the CPU (the Mac compatibility fix), and every other model is left to its framework's own choice of device.

### Combined circuit

`--circuit` runs several component models on the same breadboard images and writes **one netlist json per image** containing the resistors, LEDs, jumper wires and the Metro Mini (`mcu`), in the plain Breadboard-Classifier schema. It is configured by a json manifest, so each model keeps its own framework, coordinate space, confidence and device, and nothing about the single-model commands changes.

```bash
uv run inference.py examples/_MG_8272.JPG --circuit examples/circuit_manifest.json --lab examples/circuit_lab.json -o results
```

The per-model options (`--model`, `--model-type`, `--model-space`, `--conf`, `--component-type`, `--device`) cannot be combined with `--circuit`: they are set per model in the manifest. `-o` and `--input-space` still apply. `--lab` is optional.

#### Manifest

[`examples/circuit_manifest.json`](examples/circuit_manifest.json) is an example. **Its LED and wire checkpoint paths and its MCU holes are placeholders** to replace with your own.

```json
{
  "description": "optional free text",
  "models": [
    {"component_type": "resistor", "checkpoint": "checkpoints/rf-detr-704-square-norm-synth10kv0-rp170.pth",
     "framework": "rf-detr", "model_space": "canonical", "confidence": 0.5},
    {"component_type": "led", "checkpoint": "checkpoints/led-model.pth",
     "framework": "rf-detr", "model_space": "canonical", "device": "cpu"}
  ],
  "mcu": {"hole_labels": "physical", "pins": {"D2": "f10", "GND": "f30"}}
}
```

| key (in each entry of `models`) | required | meaning |
|---|---|---|
| `component_type` | yes | `resistor`, `led` or `wire`: what that model's class 0 detects. One model per component type |
| `checkpoint` | yes | path to the checkpoint, relative to where you run the command. It is not checked until the run starts, and must exist then |
| `framework` | yes | `rf-detr` or `yolo` (not guessed from the file name, unlike `--model-type`) |
| `model_space` | yes | `canonical` if the model was trained on rectified images, `raw` if on photos as taken (the same as `--model-space`) |
| `confidence` | no | 0 to 1; `threshold` for RF-DETR and `conf` for YOLO. Without it the checkpoint's own default is used |
| `device` | no | for example `cpu`; applied as described under [Device](#device). Without it an RF-DETR LED model is still built on the CPU |

Every standalone model emits class id 0, and each model's output is converted with its own component type, so models do not clash over class ids. The manifest is validated before anything is loaded: a mistake in any field (unknown keys such as a misspelt `confidance`, a wrong value, a missing key, a duplicate component type, a bad MCU pin or hole) is reported with its location, and all the problems found are listed together.

#### Manual MCU configuration

The Metro Mini is the circuit's power supply and the anchor that Breadboard-Classifier matches a circuit to a lab with, so a complete circuit needs it. In manual mode, specify the occupied holes in the `mcu` section, using the pin names of the Breadboard-Classifier `mcu` schema (`D0`..`D13`, `A0`..`A5`, `5V`, `3V`, `GND`, `VIN`, `RST`, `RAW`). Give only the pins the circuit uses, and normally `GND` (the report notes it if there is none). The pin names and the holes are validated with the installed Breadboard-Classifier, and two pins cannot share a hole. The MCU is added to the netlist as the `MCU` component with `"origin": "factory"`, and is the same for every image in the run.

`hole_labels` is required, so you always say which naming the holes are written in: `physical` (the labels this tool produces, see [Hole names](#hole-names)) or `breadboard-classifier` (that package's template labels, such as the holes in its `examples/`). The second is converted to the first by position before use. Both name the same holes, so a label that is valid in one is valid in the other, but means a different hole (`e12` in `breadboard-classifier` labels is `f52` in `physical` ones). Declaring the wrong one puts the MCU in the wrong place and nothing can detect it, so check it against a photo.

#### Automatic Metro Mini V2 localization

Use [`examples/circuit_manifest_auto.json`](examples/circuit_manifest_auto.json) with your component checkpoints. The manifest selects a calibrated camera and the physical contact to represent as `GND`. Use `GND1` for the contact nearer the USB end or `GND2` for the other contact, according to the lab wiring.

```json
"mcu": {
  "mode": "automatic",
  "calibration_profile": "metro-mini-v2-development-phone",
  "ground_contact": "GND1"
}
```

The automatic and manual forms are mutually exclusive. The manual example uses `"mcu": {"hole_labels": "physical", "pins": {"D2": "f10", "GND": "f30"}}`.

**Install and set up the assets.** Run `uv sync --locked` from the checkout. The existing lock supplies the mapper’s dependencies. Ask the capstone team for authorized access to `metro_mini_hole_mapper.zip` and place it at `../integration-inputs/metro_mini_hole_mapper.zip`. From the repository root:

```bash
metro_zip=../integration-inputs/metro_mini_hole_mapper.zip
metro_assets=$(mktemp -d)
printf '%s  %s\n' 9ca50eacd1a5b829fd5e1fe167e384c340cfa95a4eeb7d9752e1f4dd16dabece "$metro_zip" |
  sha256sum -c - &&
unzip -q "$metro_zip" -d "$metro_assets" &&
(cd "$metro_assets/metro_mini_hole_mapper" && sha256sum -c SHA256SUMS) &&
  cp "$metro_assets/metro_mini_hole_mapper/phase4/reference/metro_mini_front.png" metro_mini/phase4/reference/ &&
  cp "$metro_assets/metro_mini_hole_mapper/tests/sample.jpg" metro_mini/tests/
```

`metro_mini/phase4/reference/metro_mini_front.png` is required at runtime. The runtime also uses the checked-in reference JSON, camera calibration and CAD pin coordinates. `metro_mini/tests/sample.jpg` is only needed for the photographic test and demonstration. Both photographs are currently **checked in** (commit `28e28d8`, so a fresh clone already has them and the copy step above is only needed if they are missing or fail the checksum), although `.gitignore` still lists them as "redistribution permission pending". Levi is resolving that permission question; until then, treat them as not cleared for redistribution outside the team. The authorized source is the archive above.

Breadboard-Classifier downloads and verifies its corner model, `fastvit_sa24_h_e_bifpn_256_fp32.onnx`, on first use. By default it is stored inside the installed package's environment (`data/models` next to `site-packages`), so a recreated `.venv` downloads it again. For offline use, set `BREADBOARD_MODEL_DIR` to the directory containing an authorized copy. This example uses a `breadboard-models` directory next to the checkout. Verify the file before use:

```bash
export BREADBOARD_MODEL_DIR="$PWD/../breadboard-models"
printf '%s  %s\n' 7f9f5a8935b2eb22b3ee0245d34996063f54562df390d34714af2d76928695bc \
  "$BREADBOARD_MODEL_DIR/fastvit_sa24_h_e_bifpn_256_fp32.onnx" | sha256sum -c -
```

The combined manifest also requires the component checkpoints at the paths you configure. Obtain those from their maintainers through the team’s approved channel. The two standalone commands below require no component checkpoints.

```bash
uv run --locked python -m metro_mini.tests.test_mapper
uv run --locked python -m metro_mini.map_holes metro_mini/tests/sample.jpg
uv run --locked inference.py --input-space raw --circuit examples/circuit_manifest_auto.json \
  --lab examples/circuit_lab.json -o results metro_mini/tests/sample.jpg
```

The standalone commands exercise the supplied mapper. The combined command also applies the capture profile, pin adapter and circuit checker. Use a correctly wired blink build and suitable checkpoints to test against the example lab.

**Capture limits.** Use the original 3072 × 4080 EXIF-upright portrait photo from the calibrated development phone’s main camera. Avoid zoom, resizing, cropping and lens changes. Frame the entire 63-column breadboard from about 15–20 cm, with the Metro Mini V2 spanning the centre channel at a 5.4 mm effective board height. Automatic mode requires the original camera image. The capture profile checks dimensions and available zoom metadata. Camera identity and seating height require operator confirmation. A whole-hole shift can evade the geometry checks.

**Electrical limits.** Reports record all 28 physical contacts and both hole-label conventions. The Netlist uses repository labels from Daniel’s `physical_holes.py` and maps the selected ground to `GND`, giving 25 compatible pins; USB, AREF and the other ground are omitted. A connection or plausible endpoint on an omitted contact’s strip blocks validation. The saved netlist keeps only some of those 25 pins: see [Which MCU pins are saved](#which-mcu-pins-are-saved). Use the combined report for the circuit verdict.

**Licensing.** The CAD-derived pin data carries Adafruit’s CC BY-SA 3.0 notice. [Third-party attribution](metro_mini/ATTRIBUTION.md)

**Checksums.** Verify `metro_mini/SHA256SUMS` against the extracted original archive. Use `(cd metro_mini && sha256sum -c SHA256SUMS.local)` for the packaged Python files. The original calibration, reference metadata and pin coordinates retain their archive checksums. Packaging changed imports and entry points while preserving the mapper algorithms and thresholds.

#### What is written

Outputs appear in `<output>/circuit/<manifest file name>/`, which is separate from the single-model outputs:

| file | content |
|---|---|
| `vision-json/<image>.json` | the combined netlist, named `<image> circuit`. Only the Breadboard-Classifier schema: it loads with `Netlist.from_json` and can be given to `python -m breadboard check`. With automatic MCU localization its `mcu` carries only some of the detected pins, and it is the same netlist the report validates (see below) |
| `report/<image>.json` | what checking found, kept out of the netlist: `ok`, `validated`, `problems`, `notes`, checker `findings`, `conflicts`, and `mcu` evidence with provenance, capture metadata, geometry, physical contacts, all 25 electrical pins, the pins that were saved (`exported_pins`, `export_basis`) and the lab anchors (`lab_anchor_pins`) |
| `annotated/<image>.png` | the rectified board with every model's detections, above a drawing of the snapped components. The top view labels MCU contacts with pin names and pipeline hole labels. Automatic insertion positions are projected into that view using the rectification homography |

A raw image is rectified once however many models use it. Models that expect `raw` images get the photo and have their keypoints mapped to canonical space; `canonical` models get the rectified image. Each model is loaded once for the whole run. Automatic localization reuses this rectification and the original RGB photo. Each attempt gets a report. Unreadable files, unsupported capture inputs and failed rectifications produce skip reports without current Netlists or annotated images. A mapper rejection after rectification can still produce a Netlist of detected components without the MCU. Automatic runs and runs with skipped inputs write a `batch.json` index. Use that index to identify current outputs when reusing an output directory. Duplicate input stems within a run get unique filenames. Manual mode continues to support `--input-space canonical` with canonical-space models.

#### Which MCU pins are saved

Breadboard-Classifier compares a circuit with a lab by matching the labelled MCU pins exactly, as in its hand-written `examples/basicboard_as_seen.json`, which lists only `D3`–`D6` and `GND`. A detected MCU has 25 pins, and the ones on unused strips make a correct circuit differ from a lab that names fewer. So the saved `vision-json` netlist keeps these pins and no others:

- **every pin the lab's `mcu` names** (with `--lab`), or the selected ground as `GND` (without one). A required pin is never dropped because nothing is connected to it: the checker then reports the missing connection.
- **every pin whose strip a detected part reaches**, whether or not the lab uses it. This is what keeps mistakes visible: a wire in the wrong pin's column makes that pin appear in the netlist, and the checker reports the extra connection.

Nothing is removed to make a circuit match. The same netlist is saved and validated (`report.findings` is the checker run on the saved file), so `python -m breadboard check` on the file gives the same findings as the report.

Two cases save all 25 pins instead, and the report says `export_basis: "unfiltered"` and `validated: false`: the lab names a pin this MCU representation does not have (for example `RAW`), or a detected part reaches an omitted contact (USB, AREF, the other ground). Nothing is compared with the lab then, and the saved file can only fail Breadboard-Classifier's check, never pass it.

The full localization stays in `report/<image>.json` under `mcu`: all 28 physical contacts with both hole-label conventions and their offsets, the 25 electrical pins, the omitted contacts, the geometry checks, the candidate assignment and the projected insertion points.

**Checking the saved file with Stone's own CLI**

```bash
uv run python -m breadboard check results/circuit/<manifest>/vision-json/<image>.json --lab examples/circuit_lab.json
```

Use the same lab you gave `--lab` when you ran the pipeline. The saved pins depend on that lab, so a file saved against one lab can fail against another; rerun with the lab you want to check. Exit status 0 and "matches" means the same as `ok` in the report, and `report.findings` is the same list, so the file can be used in place of `basicboard_as_seen.json`.

**Without a lab** there is nothing to name the pins, so the saved MCU is `GND` plus the pins that detected parts reach. Only the general rules run (shorts, an LED with no resistor, and so on), the circuit is `validated` but `lab_compared` is false, and `python -m breadboard check <json>` without `--lab` gives the same result. A circuit saved without a lab should be rerun with `--lab` before comparing it with one. The same applies when the lab has no `mcu`.

Manual MCU configuration is unchanged: the saved MCU is exactly the pins you configured.

#### Checking the circuit

Every circuit is checked with the real Breadboard-Classifier checker and the result is printed and written to the report. In automatic mode or with `--lab`, the command **exits with status 1 if any photograph is skipped or any report is not `ok`**. A circuit is `ok` only if it was validated, has no findings and has no conflicts. A pass without a lab means the general rules passed.

- **A missing MCU is never a pass.** Without an `mcu` section the circuit is reported `NOT VALIDATED` and is never compared with the lab, because the checker would otherwise accept it: a circuit with no MCU can match a lab of the same shape, because nothing anchors the comparison (a test checks this against the installed Breadboard-Classifier). The general rules still run, since what they find is real. A lab with no MCU is refused the same way.
- **Conflicts are reported, not resolved.** A hole holds one lead, so two components using one hole cannot both be right, for example a resistor and a wire between the same two holes, or a wire in a hole an MCU pin uses. These are listed under `conflicts` as `identical_endpoints` or `shared_hole`, noting whether they come from different models. Nothing is removed or changed: every detection stays in the netlist, and it is left to a person (or later work) to decide which is right. A circuit with conflicts is not `ok`.
- A lab is a netlist written with no places, as in [`examples/circuit_lab.json`](examples/circuit_lab.json) (legs on named nets such as `{"net": "D2"}`).

Example console output for the example above (simulated predictions, see below):

```
OK: 1 led, 1 mcu, 1 resistor, 2 wire
  matches the lab
```
and with a wire detected on the resistor's holes:
```
PROBLEMS FOUND: 1 led, 1 mcu, 1 resistor, 3 wire
  conflict: resistor-a18-b12 (resistor) and wire-a18-b12 (wire) occupy identical endpoints (a18, b12); detections from different models
  finding (extra_component): There is an extra wire on the board that the lab does not use. Take it off the board.
```

#### Verification without checkpoints

```bash
uv run --locked python -m unittest discover -s tests -t .
```

The repository tests use simulated predictions for combined inference. The standalone mapper tests above exercise the supplied development photo and require the documented image assets and corner model. Independent labeled photos and real LED and wire checkpoint validation remain open.

#### Adding Daniel's wire checkpoint

A manifest does not need every model: with only the resistor and LED models the circuit simply has no wires, and will not match a lab that needs them. When the wire checkpoint is ready:

1. Put it in `checkpoints/`.
2. Add an entry to `models` with `"component_type": "wire"`, its `checkpoint`, `framework` (`rf-detr` for `.pth`, `yolo` for `.pt`) and `model_space`, and `device` if it needs one. Confirm with Daniel that it predicts class id 0 and exactly two keypoints, and which space it was trained in.
3. Run the command above on a photo whose circuit you know, and compare the `report` and the annotated image with the board.

No code changes are needed for it. The same applies to a retrained resistor or LED model: edit its entry.

## Final evaluation (CS 470)

`scripts/evaluate_circuits.py` scores saved combined-circuit results against a hand-confirmed ground truth. It is separate from inference: it never runs a model, never rectifies a photograph, and never writes into an experiment directory. Everything below is from [`evaluation/final_metrics_corrected/`](evaluation/final_metrics_corrected/). `evaluation_report.md` there has every table with its denominators; `summary.json`, `summary.csv`, `per_image.csv`, `per_component.csv`, `mcu_evaluation.csv` and `stone_cli_check.csv` hold the numbers.

### Ground truth

[`evaluation/levi/three_circuit_configurations.json`](evaluation/levi/three_circuit_configurations.json) describes three physical circuits, each with 2 resistors, 2 LEDs and 4 jumper wires, photographed 13 times in total. Coordinates are the breadboard's printed labels. The filename associations used are:

| configuration | placement | MCU D0 / A5 | photographs |
|---|---|---|---|
| `config_01` | top | `d4` / `h4` | the four `IMG_20261215_*` photographs |
| `config_02` | middle | `d23` / `h23` | the four `IMG_20261216_0927*` / `0928*` photographs |
| `config_03` | bottom | `d42` / `h42` | the five `IMG_20261216_0940*` / `0941*` photographs |

Levi told us that an earlier version of this file had wrongly associated two of the configurations with their photographs, and that the ground contact actually used in the circuits was `GND2`. He corrected the associations in the file, and the evaluator uses them exactly as written. As a consistency check only (nothing is changed by it), the evaluator compares them with the automatically detected MCU anchors: for all 11 photographs where an MCU was assigned, the detected D0 and A5 equal the anchors of the configuration the file gives, so no photograph would be regrouped. The file itself still says `status: photo_filenames_assigned_coordinates_not_verified` and `verified: false` for every configuration, and has no resistor values or ground-contact field. **Levi's confirmation of `GND2` is recorded here, not in the file, and no independent verification of the hole coordinates exists.** An earlier evaluation made with the previous associations (a local `evaluation/final_metrics/` directory, not committed) is superseded and should not be quoted.

### Experiments

Per their manifests, all four run the same three RF-DETR checkpoints on CPU, with `canonical` model space and automatic Metro Mini localization (`metro-mini-v2-development-phone`), and they differ only in confidence thresholds and ground contact. They were run on the same 13 photographs.

| experiment | manifest | resistor / LED / wire confidence | `ground_contact` | results directory |
|---|---|---|---|---|
| `baseline` | `examples/final_circuit_manifest.json` | 0.50 / 0.10 / 0.60 | `GND1` | `results_final_batch/circuit/final_circuit_manifest` |
| `low_confidence` | `examples/final_circuit_low_conf.json` | 0.25 / 0.10 / 0.40 | `GND1` | `results_final_low_conf/circuit/final_circuit_low_conf` |
| `balanced` | `examples/final_circuit_balanced.json` | 0.35 / 0.10 / 0.60 | `GND1` | `results_final_balanced/circuit/final_circuit_balanced` |
| `gnd2` | `examples/final_circuit_gnd2.json` | 0.35 / 0.10 / 0.60 | `GND2` | `results_final_gnd2/circuit/final_circuit_gnd2` |

**Why `gnd2`.** The ground truth's wires reach the `GND2` strip in every configuration (derived from the anchors and the CAD pin order), and Levi confirmed `GND2` was the contact used. With `GND1` selected, a part reaching the `GND2` strip counts as reaching an omitted contact and blocks validation. `final_circuit_gnd2.json` is the balanced manifest with only `ground_contact` changed, so `balanced` and `gnd2` have identical detections (components identical in 13/13 photographs, same MCU pins) and differ only in validation. The `gnd2` run was made after the other three, with `--input-space raw`; the exact commands of the first three runs were not recorded, and the thresholds are not stored in their results, so they are taken from the manifests. The `GND1` runs are kept as historical results.

### Method

- **Coordinates.** Exported netlists use `physical_holes.py` (row letter reversed, column `n` becomes `64 - n`, rails unchanged); the ground truth uses printed labels. The evaluator converts every exported hole to a printed label **by hole position** with Breadboard-Classifier's template, never by comparing strings (`d4` in one convention is not `d4` in the other). The conversion was checked against every contact in the MCU reports, which carry both names: 1232 contacts, 0 disagreements. Electrical strips come from `breadboard.board.node_of`.
- **Matching.** Per photograph and component type, predictions and ground-truth components are paired one-to-one (Hungarian assignment). Endpoints are unordered, so a resistor, a wire or an unknown-polarity LED may be matched in either orientation. A pair needs at least one agreeing endpoint under the criterion being scored: `exact` (same hole) or `strip` (same electrical strip).
- **Metrics.** *Endpoint accuracy over all expected* is endpoints correct / (2 x expected components); it counts missed components as wrong, unlike *given matched*, which overstates. Precision, recall and F1 are on endpoints. This measures where the legs were placed, **not** whether a component's body was found: body detection is not evaluated and needs manual review of the annotated images.
- **MCU.** Only D0 and A5 are checked against the ground truth. The other 26 contacts are derived from the same CAD file the detector uses, so they test placement and orientation, not the pinout.
- **Validation.** A general-rule pass means Breadboard-Classifier found nothing wrong with what was detected; it is **not** a correct reconstruction. A circuit counts as reconstructed only if every expected component was matched with both endpoints correct and there are no extra predictions. The CLI check is `python -m breadboard check <vision-json> --json` with no lab, so it too is the general-rule check only.

### Results (13 photographs; 104 expected components, 208 expected endpoints)

Electrical-strip criterion, all component types (expected: 26 resistors, 26 LEDs, 52 wires):

| experiment | predicted components (R/L/W) | matched components | endpoint accuracy over all expected | endpoint precision | endpoint recall | endpoint F1 | components with both endpoints correct |
|---|---|---|---|---|---|---|---|
| `baseline` | 74 (8/25/41) | 41 | 23.6% (49/208) | 0.331 (49/148) | 0.236 (49/208) | 0.275 | 8/104 (7.7%) |
| `low_confidence` | 140 (25/25/90) | 62 | 38.5% (80/208) | 0.286 (80/280) | 0.385 (80/208) | 0.328 | 18/104 (17.3%) |
| `balanced` | 83 (17/25/41) | 49 | 29.3% (61/208) | 0.367 (61/166) | 0.293 (61/208) | 0.326 | 12/104 (11.5%) |
| `gnd2` | 83 (17/25/41) | 49 | 29.3% (61/208) | 0.367 (61/166) | 0.293 (61/208) | 0.326 | 12/104 (11.5%) |

Exact-hole endpoint F1 is 0.185, 0.250, 0.241 and 0.241 in the same order. The per-type tables, including exact-hole results, are in the report.

Complete circuits and MCU (counts out of 13 photographs unless stated):

| experiment | JSON exported | general rules pass / problems found / not validated | conflicts (shared-hole; of those cross-model) | Stone CLI exit 0 / exit 1 | MCU assigned / unconfirmed / rejected | D0+A5 correct at strip level, assigned photographs | fully reconstructed circuits |
|---|---|---|---|---|---|---|---|
| `baseline` | 13 | 1 / 3 / 9 | 18; 9 | 9 / 4 | 11 / 1 / 1 | 22/22 | 0 |
| `low_confidence` | 13 | 0 / 2 / 11 | 56; 16 | 9 / 4 | 11 / 1 / 1 | 22/22 | 0 |
| `balanced` | 13 | 1 / 3 / 9 | 20; 10 | 9 / 4 | 11 / 1 / 1 | 22/22 | 0 |
| `gnd2` | 13 | 2 / 5 / 6 | 20; 10 | 8 / 5 | 11 / 1 / 1 | 22/22 | 0 |

Conflict counts are totals over photographs, not numbers of photographs. If photographs without an assigned MCU are counted as wrong, D0+A5 are correct for 22/26 anchors (84.6%).

**No photograph was fully reconstructed in any experiment**, at either the exact-hole or the electrical-strip level, and none was graph-equivalent to the ground truth. A general-rule pass is not evidence of a correct circuit: the one `balanced` pass and the two `gnd2` passes are circuits that are missing components.

**`balanced` versus `gnd2`.** Selecting `GND2` reduces "not validated" from 9 to 6; general-rule passes rise from 1 to 2 and problems found from 3 to 5. It is not a uniform improvement: validation status changed in 7 of 13 photographs, and two photographs that had been `problems_found` became `not_validated`. Three photographs remain blocked because a detected part sits on the `GND1` strip, where the ground truth has no part (7 predicted endpoints there against 0 expected; 8 predicted endpoints on the `GND2` strip against 26 expected). The wire rows of `per_component.csv` show that at least some of these are wires one column away from the true ground wire. The CLI exits 0 on 4 of the 6 `gnd2` photographs the pipeline did not validate, because the CLI does not see the blocking problem or the hole conflicts, so passing the CLI says little here.

**Reconciliation.** Netlists, reports and annotated images agree for all four experiments (13 netlists and 13 images each; an MCU in 11 netlists each). The `gnd2` terminal log (`results_final_gnd2/terminal_output.log`) matches the reports: 94 components printed and 94 in the reports, over 13 lines. No terminal logs were saved for the first three experiments; the per-photograph sums reconstructed from their reports are 85, 151 and 94.

### Limitations

- **Zero fully reconstructed circuits.** At best 17.3% of components (`low_confidence`, 18/104) have both endpoints correct at strip level, and endpoint recall is below 0.4 in every run. Missed components and extra predictions dominate (unmatched wire predictions: 19, 57, 19 and 19 for the four runs), and wire endpoints are often one column off.
- 13 photographs of 3 circuits from one session and one camera. The experiments reuse the same models and photographs, so they are not independent samples, the thresholds were compared on the data they are reported on, and nothing here is a general accuracy estimate.
- The ground truth records no resistor values and is still marked unverified (see above). Resistor values and LED polarity (unknown by design) are not evaluated.
- Endpoint matching is not component-body detection; judging bodies needs manual inspection of the annotated images. Hole-level scores are sensitive to one-column errors, so the strip criterion is the electrically meaningful one.
- The derived MCU pins use the same CAD file as the detector, so they cannot catch an error in it. Photographs with a rejected or unconfirmed MCU score nothing for it (2 of 13).
- No independently verified reference lab exists, so **no lab equivalence is claimed**. `examples/circuit_lab.json` is a different blink circuit.
- Conflicting detections are reported, never resolved (see [Checking the circuit](#checking-the-circuit)).

### Reproduce

These are **not** in the repository and must be supplied: the three checkpoints (see [Setup](#setup)), the 13 photographs in `evaluation/levi/Arduino pics/` (ask Levi; they are not committed), the Breadboard-Classifier corner model, and the `results_*` inference outputs (unless you rerun inference). The Metro Mini reference image is checked in (see [Automatic Metro Mini V2 localization](#automatic-metro-mini-v2-localization)). The evaluator itself needs only the committed ground truth and the results directories. Missing photographs are listed as a consistency issue, and missing results directories stop it with a message naming them.

```bash
uv sync --locked

# 1. Inference (needs the checkpoints, photographs and corner model). It exits with status 1 when any circuit has
#    problems or is not validated, which is expected for these photographs.
uv run --offline python inference.py --circuit examples/final_circuit_gnd2.json --input-space raw \
  -o results_final_gnd2 "evaluation/levi/Arduino pics" 2>&1 | tee results_final_gnd2/terminal_output.log

# 2. Evaluate all four result directories (needs only the results directories)
uv run --offline python scripts/evaluate_circuits.py --run-stone-cli \
  --terminal-log gnd2=results_final_gnd2/terminal_output.log --output evaluation/final_metrics_rerun

# 3. Stone's own CLI on one saved netlist (general rules, no lab)
uv run --offline python -m breadboard check results_final_gnd2/circuit/final_circuit_gnd2/vision-json/<image>.json --json

# 4. Tests
uv run --locked --offline python -m unittest discover -s tests -t .
uv run --offline python -m metro_mini.tests.test_mapper
```

Use a new `--output` directory: the evaluator refuses to overwrite an existing evaluation unless `--overwrite` is given, and refuses to write inside a results directory. Run on the committed results, it reproduces the files in `evaluation/final_metrics_corrected/`. Without the `results_*` directories, two tests that read the real results are skipped and the rest of the suite does not need them.

To evaluate a subset, pass `--experiment NAME=DIR` (the directory containing `batch.json`) once per run. Other options are `--ground-truth`, `--photos`, `--compare A=B` (default `balanced=gnd2`) and `--sensitivity-regrouping` (also evaluate a grouping inferred from the MCU anchors, useful only if a ground truth's grouping is in doubt).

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

4. Combined circuits (`--circuit`) have limits beyond the single-model ones:

    - Manual MCU holes are fixed for a batch. Automatic MCU localization requires the calibrated capture setup and abstains when its checks fail
    - Each component type has one model, and conflicting detections (two components in one hole) are only reported, never resolved, so a noisy model makes a circuit that is never `ok`
    - Only resistors, LEDs and jumper wires. Sensors, buttons and a coin cell are not supported
    - The final evaluation found no fully reconstructed circuit; see [Final evaluation](#final-evaluation-cs-470)
    - LED polarity stays unknown, so the checker matches an LED either way round
    - An automatically saved netlist is tied to the lab it was run with: the pins it keeps depend on that lab, so check it against the same lab (or rerun). Without a lab only the general rules run
    - Only the pins a detected part reaches are saved besides the lab's and the ground. A part that reaches USB, AREF or the second ground blocks validation instead of being checked
    - Exporting and validating one reduced MCU fixes the JSON mismatch only. It does not change the localization, its thresholds or the hole-label convention, and the exported pin holes still use the `physical_holes.py` labels
    - The combined photographic smoke test used the resistor checkpoint and the supplied development photo. Real LED and wire checkpoint validation and the user-facing hole-label convention remain open


