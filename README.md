## Satellite streak analysis on a photo

A tool to detect a moving satellite streak in a single image and compute:

- **Range (with TLE + observer coordinates/time)**
- **Glow magnitude** (area and integrated brightness)
- **Apparent speed** (angular, from streak length and exposure)
- **Light spectrum (approx.)**: mean RGB, CCT (correlated color temperature), a simple LED-likeness heuristic

### Installation

1) Install Python 3.10+
2) Install dependencies:

```bash
pip install -r requirements.txt
```

### Quick start

```bash
python main.py --image path/to/photo.jpg --sensor-width-mm 6.4
```

`--sensor-width-mm` is the sensor width in millimeters (used if EXIF lacks sensor data). Common smartphone sensors: 1/2.3" ≈ 6.3 mm, 1/1.7" ≈ 7.6 mm.

Example with TLE (to derive range and true speed):

```bash
python main.py --image photo.jpg --sensor-width-mm 6.4 \
  --tle-file tle.txt --lat 55.75 --lon 37.62 --elev-m 200 \
  --timestamp "2025-10-08T21:00:05"
```

If `--timestamp` is not provided, EXIF `DateTimeOriginal` is used when available.

### CLI options (partial)

- `--image PATH` (required): input image
- `--sensor-width-mm FLOAT` (optional): sensor width in mm, for pixel scale
- `--tle-file PATH`, `--lat FLOAT`, `--lon FLOAT`, `--elev-m FLOAT`, `--timestamp ISO8601` (optional): for range/speed
- `--output-json PATH` (optional): JSON output path (default: alongside image)
- `--output-overlay PATH` (optional): overlay image path (default: `*_overlay.jpg`)

### Outputs

- JSON with metrics (by default next to the photo, same basename with `.json`)
- Annotated overlay image showing the detected streak (`*_overlay.jpg`)

### Limitations and notes

- Range and true speed cannot be derived from a single frame without TLE and observer coordinates.
- Spectrum estimation from RGB is approximate; a spectrometer is required for precise spectral analysis.
- Angular speed is computed as streak length / exposure, assuming the streak comes from a single moving object.


