# Jumper Wire Detection - Round 2

Developed by Daniel M. Padilla.

## Model Configuration
- Architecture: RF-DETR Keypoint Preview
- Checkpoint: checkpoints/wire_round2.pth
- Confidence threshold: 0.60
- Model space: canonical
- Device: CPU
- Classes: 1
- Keypoints per wire: 2

## Dataset
- Original training images: 115
- Augmented training images: 460
- Validation images: 22
- Test images: 26

## Combined Test Results
- Wire count accuracy: 96.15%
- Matched wire detection: 89.19%
- Exact-hole accuracy: 44.59%
- Electrical-strip accuracy: 45.95%
- Complete electrical connection: 27.03%
- Mean raw endpoint error: 11.56 px

## Integration
Verified compatibility with the existing inference
pipeline on macOS CPU using single-wire, multiple-wire,
and raw photograph inputs.

## Limitations
Endpoint localization remains less reliable on
unfamiliar multi-wire configurations.
Test images were examined during development.

## Checkpoint Distribution
The 156 MB checkpoint is distributed separately
through Google Drive.

## Usage
python inference.py \
  --model checkpoints/wire_round2.pth \
  --component-type wire \
  --model-type rf-detr \
  --device cpu \
  --conf 0.60 \
  --model-space canonical \
  --input-space raw \
  image.jpg
