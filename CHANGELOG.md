# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[PEP 440](https://peps.python.org/pep-0440/).

## [Unreleased]

## [1.16.0] - 2026-12-13

### Added

- `close_sdk(folder)`: ends the process DJI's own SDK runs in, so that on Windows its folder can
  be replaced or removed (Windows refuses while a program runs from it). The next use starts
  another.

### Fixed

- With DJI's own SDK (`Settings(sdk=...)`), a program whose threads eventlet has made green, as
  WebODM's worker on native Windows, stopped for good at the first file measured.
- With DJI's own SDK in a program of several threads, a call waiting its turn while the SDK's
  process crashed, or was replaced, could be answered with another file's temperatures, when that
  file was opened first in the next process. It now raises `NativeCrash` ("open the file again").

## [1.15.0] - 2026-11-26

### Changed

- The object distance defaults to each file's embedded distance (`--distance embedded`,
  `Settings(distance="embedded")`, `MeasurementOverrides(use_rangefinder=False)`): the
  distance the drone's thermal camera was set to for the flight, as DJI intends and as DJI's
  own tools measure. It was the laser rangefinder's (`lrf`), which is now experimental: DJI's
  correction for the air grows with distance, and at flight heights can take temperatures far
  from the file's own (on an M4T flight, 5 m against the rangefinder's 21 m moved a frame's
  coldest pixel 3.2 C). Pass `--distance lrf` for the previous behaviour.

## [1.14.0] - 2026-11-14

### Changed

- `check --webodm` recommends ODM's `texturing-skip-global-seam-leveling`. ODM's global seam
  leveling adjusts the frames' values to even them out. Measured on a normalized flight of 151
  frames, textured both ways from one reconstruction: the orthophoto was as close to the frames
  either way (a median 0.15 C from the frame closest to straight down) and its seams no more
  visible, but with the leveling a few pixels read about -390 C, twice out of two runs, where
  the frames' coldest was -45 C.

## [1.13.1] - 2026-11-04

### Fixed

- `check --webodm` (`check(..., webodm=True)`) makes no WebODM plan for a flight of visual
  frames only: it gave the error "only 0 nadir frame(s) with a position" and a plan for
  thermal frames it doesn't have. `CheckResult.webodm` is then None.

## [1.13.0] - 2026-11-03

### Added

- Mosaics of RGB-only flights: the visual frames laid out by their own overlaps, as a
  thermal mosaic's are (the boresight, each frame's shift and rotation, the surface's
  heights), with the wide camera's lens distortion estimated, and composited at their full
  detail. `process --mosaic` makes it for a flight without thermal frames, and
  `--mosaic-visual-only` on a flight with them, in place of the thermal mosaic. In the API,
  `MosaicOptions(visual_only=True)`, or `make_mosaic` on a dataset with visual frames and no
  thermal ones; `MosaicReport.visual_only` is then True, and `mosaic` and `preview` None.
  Its height cells are 32 of the alignment's pixels by default (a thermal mosaic's: 64).
- Frame models (`frame_models` in a mosaic's sidecar) give a frame's lens distortion as
  `lens_k1` when it was estimated, and `read_frame_models` uses it.

### Changed

- Mosaics are faster: the frames' overlaps are matched in worker processes rather than threads
  (`jobs`), with the frames in shared memory; the thermal test flight's mosaic
  took 35 s instead of 96 s on 8 workers. The mosaics are unchanged, to the pixel.
- A script calling the API outside `if __name__ == "__main__":` works in its own process,
  with a `RuntimeWarning`, where worker processes would import it and run it again (on
  Windows and macOS, and on Linux since Python 3.14); before, such a script failed there.
- `MosaicOptions.height_cell` defaults to None: 64 for a thermal mosaic, 32 for a visual
  mosaic on its own. `--mosaic-height-cell` likewise.

## [1.12.0] - 2026-11-02

### Added

- A saved alignment, so that a flight's frames are aligned once: `MosaicReport.alignment` and
  `Normalization.alignment` are the frames' `Alignment` (the boresight, each frame's shift and
  rotation, the surface's heights, and what they were found from), saved and read as JSON
  (`save`, `Alignment.load`). `MosaicOptions(alignment=...)` places the frames with it in
  `make_mosaic` and `normalization`, skipping the align stage, when it was made for the same
  frames, poses, gsd, heights and height cell (not with a DSM); otherwise they are aligned
  afresh, and the report's alignment says why (`saved_alignment_used`,
  `saved_alignment_not_used`). On the command line, `process --save-alignment PATH` and
  `--alignment PATH`.

### Changed

- `process --normalize --mosaic` aligns the frames once: the mosaic uses normalizing's
  alignment. On a 42-frame M4T flight the mosaics took 10 s instead of 28 s.

## [1.11.0] - 2026-10-31

### Added

- `check()`: a drone's visual photos (not R-JPEGs, with DJI XMP) are described too, in the
  report's new `FileReport.visual`: the camera (model, serials, size, capture time), position,
  altitudes, GPS status, rangefinder and attitude, from the EXIF and DJI XMP. `info` stays a
  thermal frame's only, so the findings and the WebODM plan are unchanged.

## [1.10.0] - 2026-10-31

### Added

- `palette_luts()`: DJI's palettes by name, each a 256-colour RGB table, from the built-in
  tables, without a frame (what the iirp and hirp cameras' frames give).

### Fixed

- On Windows, a crash in DJI's library (`process --sdk`) now ends its child process as it does on
  Linux: the file is skipped with `NativeCrash` ("ended by exception 0xC0000005 (access
  violation)") and the next file starts a new child. ctypes turned the crash into an ordinary
  error there, so the call failed with `NativeError` and the same child, its library's state
  untrusted, went on serving.

## [1.9.1] - 2026-10-30

### Fixed

- `--mosaic-dsm` (`MosaicOptions(dsm=...)`) works when installed from PyPI: the DSM was read with
  tifffile, which is not a dependency, so it failed with `No module named 'tifffile'`. It is now
  read by the package itself (`tiffin.py`), with no new dependency.
- ODM's own `dsm.tif` can be used: it is compressed with Deflate and the floating-point
  predictor, which tifffile reads only with imagecodecs. Strips or tiles, classic TIFF or
  BigTIFF, uncompressed, Deflate or LZW, with any predictor, are read; other compressions are
  refused with how to rewrite the file.
- A DSM that can't be used stops the run before any frame is converted, as a settings error
  (`--mosaic-dsm: PATH: ...`), rather than as "Normalization failed" or "Mosaic failed" after
  converting the frames; and option names in error messages no longer replace parts of paths
  (a folder named `dsm` showed as `--mosaic-dsm`).

## [1.9.0] - 2026-10-29

- DJI's own Thermal SDK in place of the built-in port, for those who have it: `process --sdk
  DIR` and `list --sdk DIR`, and in Python `Settings(sdk=DIR)`, `describe(..., sdk=DIR)`,
  `list_dataset(..., sdk=DIR)`, with DIR an unpacked DJI Thermal SDK v1.8. DJI's library
  runs only in a child process: a crash or a hang there skips the file it was working on with
  the reason, and the tool goes on (`NativeCrash`). Another SDK version is refused
  (`NativeSdkError`); `check_sdk()` says whether one can be used. The results are those of the
  port, bit for bit, on all of DJI's sample images.

## [1.8.0] - 2026-10-29

- R-JPEG copies: the `rjpeg` output of `process` (`<stem>_rjpeg.jpg`) and
  `rjpeg_copy()` write the source R-JPEG again so that DJI's own tools measure it as this tool
  does. The measurement parameters used are written where DJI's SDK reads them (the iirp,
  girp and hirp cameras; the H20T and XT S store none, so other parameters are refused with
  the reason). The visible picture and its preview are the `pseudo` output, or DJI's with
  `--rjpeg-picture original`. With `--strip-location` the copy is private and still
  radiometric. Normalized or replaced temperatures can't be carried: the output is then
  skipped with the reason. Every copy of DJI's samples measures in the native SDK exactly as
  its source with the same parameters set.
- `--strip-location` also removes the free-text fields where a name or an address could be
  (EXIF ImageDescription, Artist, Copyright, UserComment and the XP fields; XMP dc:creator,
  dc:rights, dc:description, dc:title and dc:subject), and the sensor's serial number in the
  debug records DJI writes inside the EXIF block (Zenmuse H20N, H20T, Mavic 2 Enterprise
  Advanced), which TIFF and PNG outputs carried.

## [1.7.0] - 2026-10-29

- Python 3.9 or newer (was 3.12), so that it installs where WebODM runs it: WebODM's plugins
  share its Python 3.9, with numpy 1.26.2 and Pillow 11.3.0. Nothing else changes: the same
  code gives the same temperatures (the whole test suite, the native SDK comparisons included,
  passes on 3.9). CI tests the oldest supported Python, now 3.9, with the lowest dependency
  versions.

## [1.6.1] - 2026-10-28

- A FLIR radiometric JPEG (the kind DJI's Zenmuse XT2 writes, with its data in APP1 "FLIR"
  segments) is reported as unsupported, saying what it is ("a FLIR radiometric JPEG (XT2), not
  a DJI R-JPEG format"), instead of as an ordinary JPEG without thermal data: `classify` gives
  `unsupported`, `list` counts it among the problems, and a conversion or mosaic
  skips it as an unsupported R-JPEG. `tsdk.open` raises `UnsupportedRJpeg` for it.

## [1.6.0] - 2026-10-27

- A mosaic of the visual (RGB) frames DJI's thermal drones take with the thermal ones
  (`--mosaic-visual`, `MosaicOptions(visual=True)`): `mosaic_visual.tif` (red, green, blue
  and alpha, 8-bit, on the thermal mosaic's UTM zone) with its JSON sidecar (the visual
  frames, each with its thermal frame, and their frame models) and
  `mosaic_visual_preview.png`. Each visual frame is paired with the thermal frame exposed
  with it and placed as that frame is in the thermal mosaic; the small rotation between the
  two cameras is measured from the pairs and corrected, so the two mosaics line up (on a
  327-frame M4T flight: 10 cm apart before, 2.6 cm after). Zoom frames are left out. Its
  pixel size is the visual frames' own, or `--mosaic-visual-gsd`. `read_pose(visual=True)`
  poses a visual frame with its 35 mm-equivalent focal length, and the TIFF writer takes
  RGB with alpha.

## [1.5.0] - 2026-10-27

- The mosaic's JSON sidecar holds each frame's model (`frame_models`): its camera, lens and
  rotation, the alignment's correction, the surface it was projected onto, and its
  footprint's corners in lon/lat. `read_frame_models` reads them back, and the `FrameModels`
  it returns finds a ground point (lon/lat) in every frame that saw it, not only the one the
  mosaic took it from (`pixels`, `view_angles`, `covering`), and lists the frames whose
  footprint meets an area (`meeting`). On a 220-frame M4T flight a point was seen by 15
  frames (median). Sidecars written with `--strip-location` have no frame models, and older
  sidecars read as None.

## [1.4.0] - 2026-10-25

- The mosaic GeoTIFF has two more bands, `source_u` and `source_v`: the column and row of
  the source frame's pixel each mosaic pixel was read from, so a point of the mosaic can be
  shown in its source image (`Mosaic.source_px` in the API). Readers of the first three
  bands are unaffected.

## [1.3.0] - 2026-10-23

- The mosaic projects its frames onto the heights it estimates from the parallax between
  overlapping frames, anchored to the rangefinder, instead of a flat ground plane
  (`--mosaic-heights auto`, the default; `plane` keeps the old projection). Roofs and trees
  no longer bend or step at the seams: on a 327-frame M4T flight with oblique frames the
  house's straight roof is straight again. The surface is written to `mosaic_heights.tif`,
  and the report's `heights` entry says which surface was used and how well it fits. With
  too few observed cells, or a surface too near a camera, the mosaic falls back to the plane
  and says why.
- A DSM can replace the estimated heights (`--mosaic-dsm PATH`, `--mosaic-dsm-offset METRES`;
  `MosaicOptions(dsm=..., dsm_offset=...)`). It is optional: the mosaic never needs one.
- Per-file jobs run in the calling process when it is daemonic, such as a Celery worker's
  (which cannot start processes), so callers there no longer need `jobs=1`; the mosaic's
  alignment still uses its threads.
- The mosaic builds faster: each frame is rendered once per matching pass instead of once per
  overlapping pair, blocks are matched on a gradient computed once per rendering instead of
  once per block, a pair's blocks are matched in one batch of real FFTs, the overlaps are
  matched in `--jobs` threads, and the frame placements are solved as a sparse system. On
  327 M4T frames the build takes 137 s instead of 752 s (8 threads), with the same
  alignment quality (median misalignment 0.087 m instead of 0.086 m).
- `make_mosaic(..., as_converted_dir=...)` (with `MosaicOptions(normalize=True)`) also writes
  the mosaic without the normalization, from the same alignment and misalignment check, in
  about the time of one mosaic instead of two. Its report is `MosaicReport.as_converted`.

## [1.2.0] - 2026-10-19

dji-thermal-cli is now in maintenance. Releases from here on bring bug fixes and quality-of-life
improvements to the command line and the Python SDK, kept in step with each other, as they are
needed. No support for newer camera models or newer DJI Thermal SDK versions is planned: the
cameras and the SDK v1.8 behaviour supported in 1.1.0 are what the package covers.

- The mosaic no longer fails on super-resolution frames (M4T: a 1280x1024 JPEG over 640x512
  measurements). Frames are placed at the size they measure, and `check --webodm` gives
  their ground sample distance at that size.
- A mosaic reports its progress. The Python API sends `"mosaic"` events, one per stage
  (reading frames, aligning, compositing, checking, writing) with a count in the stage's own
  unit and its place among the stages; the command line shows them on stderr
  (`Mosaic step 2 of 5: aligning (round 2/3), 812/1840 pairs`), updated in place on a terminal.
- `process --quiet` (`-q`) hides the progress display; results, skips and errors still print.

## [1.1.0] - 2026-10-18

- Python 3.12 and 3.13 are supported, with numpy 1.26 or newer, so the package installs into
  existing environments such as WebODM's. Results are bit-for-bit the same on every supported
  version.
- `list` and the mosaic no longer fail on an EXIF rational with a zero denominator before
  Python 3.14; such a value is reported as missing, as on 3.14.

## [1.0.0] - 2026-10-18

First release.

- Pure-Python SDK tested against DJI's Thermal SDK v1.8 measurement and image processing,
  bit-for-bit identical to the SDK's `dirp_measure_ex` and `dirp_process`, with no native
  library.
- `process`: temperature images in Celsius, Fahrenheit or Kelvin (float32 TIFF or OpenEXR,
  16-bit TIFF or PNG), raw sensor frames, 16-bit grayscale and the SDK's pseudo-colour
  palettes; EXIF, GPS and DJI XMP carried over.
- `process --strip-location` (API: `Settings(strip_location=True)`): outputs and mosaic
  without location or identifiers, for sharing.
- Dataset-wide adjustments: gimbal override, per-pixel out-of-range replacement and
  per-frame normalization, each recorded in the output's XMP.
- Mosaic: a georeferenced float32 GeoTIFF and previews from a flight's nadir frames, with
  optional alignment and normalization.
- `list`: camera, measurement, temperature, position and attitude for every thermal image,
  as a table, JSON or CSV.
- `check`: content-based validation of a dataset, with `--webodm` to plan a WebODM / ODM
  task; it warns about inputs whose outputs would share a name.
- Safe outputs: inputs whose outputs would share a name (`a.jpg` and `a.jpeg`, or `A.jpg`
  and `a.jpg` on Windows and macOS) never overwrite each other; every file is written
  all-or-nothing; Ctrl+C stops a run with "Interrupted." (exit code 130).
- Python API (`import dji_thermal_cli as dtc`) with everything the command line does.
- Linux, Windows and macOS.

## [0.1.0rc1] - 2026-10-18

Release candidate of 1.0.0, with the same contents.

[Unreleased]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.16.0...HEAD
[1.16.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.15.0...v1.16.0
[1.15.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.14.0...v1.15.0
[1.14.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.13.1...v1.14.0
[1.13.1]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.13.0...v1.13.1
[1.13.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.12.0...v1.13.0
[1.12.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.11.0...v1.12.0
[1.11.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.10.0...v1.11.0
[1.10.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.9.1...v1.10.0
[1.9.1]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.9.0...v1.9.1
[1.9.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.8.0...v1.9.0
[1.8.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.6.1...v1.7.0
[1.6.1]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.6.0...v1.6.1
[1.6.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/WinuxNomacs/dji-thermal-cli/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/WinuxNomacs/dji-thermal-cli/releases/tag/v1.0.0
[0.1.0rc1]: https://github.com/WinuxNomacs/dji-thermal-cli/releases/tag/v0.1.0rc1
