# Attribution and licences

CS470 Breadboard Classifier capstone project, Arduino detection component.

## Third-party work
- **Adafruit Metro Mini 328 V2 board files.** Pin names, pin coordinates and mounting-hole positions in `phase5/metro_mini_v2_pins.json` are taken from [Adafruit-METRO-328-PCB](https://github.com/adafruit/Adafruit-METRO-328-PCB), commit `1d635d7`. Designed by Limor Fried/Ladyada for Adafruit Industries. Licensed [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Changes: the pin positions were extracted, given short names and aligned to our reference image. `metro_mini_v2_pins.json` is shared under the same licence. Adafruit asks that its full notice be kept:
  > Adafruit invests time and resources providing this open source design, please support Adafruit and open-source hardware by purchasing products from Adafruit! Designed by Limor Fried/Ladyada for Adafruit Industries. Creative Commons Attribution/Share-Alike. See license.txt for additional details. Derivative of "Arduino UNO R3 Reference design" (http://www.arduino.cc/en/Main/ArduinoBoardUno). All text above must be included in any redistribution.
- **[Breadboard-Classifier](https://github.com/stonestephenson/Breadboard-Classifier)** (commit `758d5a3`) finds and flattens the breadboard. It includes [breadboard-normalizer](https://github.com/hartleyblakey/breadboard-normalizer) (MIT) and ClayFlannigan/icp (Apache 2.0), and uses the [DocAligner](https://github.com/DocsaidLab/DocAligner) corner model (Apache 2.0). It is a dependency and is not included here.
- **OpenCV, NumPy, SciPy and Pillow** are dependencies and are not included here.

## Photos
The reference image and `tests/sample.jpg` were taken by the project team.
