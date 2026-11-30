Neurite Outgrowth Analysis v6.8
===============================

New in v6.8 (web and desktop editions)
--------------------------------------
1. Multi-pin ROI polygons. An ROI is no longer limited to four corners: add
   pins with "+ Pin" (or by clicking the small dot in the middle of an edge)
   and remove them with "− Pin" (or by right-clicking a pin). A polygon has
   3 to 20 pins and may not cross itself.
2. Several polygons per image, each either an included ROI or an exclusion.
   "+ ROI" adds an included polygon and "+ Exclusion" adds one that is cut out
   of the analysis. The analysed region is the union of the included polygons
   minus the union of the exclusions. An image can hold up to 20 polygons and
   must keep at least one included ROI.
3. ROI list panel on the right. It lists every polygon of the displayed image
   with its type, name, pin count and area. From there a polygon can be
   selected, switched between include and exclude, renamed, hidden or shown
   (display only; hidden polygons are still analysed) and deleted.
4. ROI files (.pnoa). "Save ROI" writes all polygons of the displayed image to
   a .pnoa file and "Load ROI" replaces them with the polygons from a file.
   Files written by one edition can be read by the other. A .pnoa file is only
   accepted for an image with exactly the same pixel dimensions; otherwise it
   is refused with a warning and nothing changes. The export also contains one
   roi_<image name>.pnoa per analysed image, holding the polygons as analysed.
5. Undo and redo for ROI edits (buttons, Ctrl+Z, Ctrl+Y), kept per image.
6. Resizable panels. The borders between the settings panel, the image, the
   ROI list and the results table can be dragged.
7. Results gain two columns, excluded_area_px2 and excluded_area_um2. The ROI
   area columns now report the net analysed area (see "ROI area calculation").

Results differ slightly from v6.7.x. Because an ROI can now have inner borders
and concave corners, the ROI mask is applied a second time after thresholding
(step 10 of the pipeline). In v6.7.x the blur could let detections spill a
couple of pixels across the ROI border; that no longer happens. In addition,
the ROI area is now the number of pixels in the mask instead of the geometric
polygon area. Do not mix v6.7.x and v6.8 numbers within one comparison;
re-analyse the image set with one version.

The .pnoa format is plain JSON:

    {
      "format": "pnoa",
      "version": 1,
      "app": "Neurite Outgrowth Analyser v6.8 (desktop)",
      "image": { "name": "image.tif", "width": 2048, "height": 1536 },
      "polygons": [
        { "name": "ROI 1", "type": "include",
          "points": [[0, 744], [2048, 744], [2048, 994], [0, 994]] }
      ]
    }

Points are image pixel coordinates. A file is rejected if it is not valid
JSON, has another format version, was saved for a different image size, holds
no included polygon, more than 20 polygons, or a polygon with fewer than 3 or
more than 20 pins, a pin outside the image, or edges that cross.

Web edition (v6.8)
------------------
Live: https://e-yut.github.io/neurite_outgrowth_analyser/v6.8/
(v6.7.2 stays available at https://e-yut.github.io/neurite_outgrowth_analyser/v6.7.2/
so that earlier analyses can be reproduced; the address without a version
shows a page with both.)

The browser-only edition of the analyser is index.html plus the static/
folder. It needs no Python, no installation and no server: images are decoded
and analysed inside the browser and never leave your machine. It runs the same
pipeline as the desktop script with OpenCV.js (WebAssembly) in a Web Worker.

How to use it: load the 0 h reference image (the scratch gap is detected
automatically and becomes the ROI), load the images to analyse, adjust the ROI
polygons (drag pins or whole shapes, add pins, add exclusions; mouse wheel
zooms), set the parameters, press "Run analysis", then "Export results (ZIP)"
to download the CSV, XLSX, overlay PNGs and .pnoa ROI files. "Load demo
images" loads the two demo TIFFs from this repository.

The reference image's polygons are copied to every image that has no ROI of
its own. Editing the ROI of an analysis image gives it its own ROI; "Use
reference ROI" returns it to the reference, and "Apply reference ROI to all"
does that for every image. "Auto-detect gap" replaces the selected included
polygon of the reference and keeps its exclusions. Panel sizes are remembered
in the browser; double-click a border to reset it. In windows narrower than
900 px the panels stack and the borders are not draggable.

Additions over the desktop app: a live threshold preview that uses the real
analysis pipeline, a per-image ROI with side-length and area readout,
parameters remembered in the browser, and a single ZIP download in place of
the output-folder picker.

New in web edition v6.7.2: a Help page with a step-by-step guide, a Tutorial
button that walks through and highlights every part of the page, hover
tooltips on every control, a light/dark mode toggle (sun/moon button, top
right), and a footer with credits (created by Eylan Yutuc) and the link to
this repository.

Parity: with the same ROI and parameters the web edition v6.7.2 gave the same
numbers as the v6.7.1 pipeline (checked on both demo images against OpenCV
5.0.0 in Python 3.13 for four parameter/ROI combinations). For v6.8 the two
editions were compared on the 120 h demo image with default parameters and an
ROI with one exclusion: neurite count, total length and both area columns
were identical. The known quirks of v6.7.1 are kept on purpose (for example,
neurite length is the contour point count of the skeleton, which roughly
doubles the length of a one-pixel-wide line).

Differences from the desktop app: overlays are always saved as PNG; the
scale-bar label uses a browser font; JPEG and 16-bit images may decode
slightly differently in a browser than in OpenCV; for multi-page TIFFs the
largest page is used.

Third-party libraries (vendored in static/vendor, each with its licence):
OpenCV.js 4.9.0 (Apache-2.0), UTIF.js 3.1.0 (MIT), pako 1.0.11 (MIT),
SheetJS CE 0.20.3 (Apache-2.0), fflate 0.8.2 (MIT).

Creator
-------
Eylan Yutuc

Purpose
-------
The rest of this document describes the desktop edition.

Neurite Outgrowth Analysis v6.8 is a desktop graphical user interface (GUI)
application for analysing neurite-like structures in microscopy images. It is
designed to support semi-automated image processing, region-of-interest (ROI)
selection, neurite-length quantification, visual overlay generation, and export
of tabular results.

The application is implemented in Python and uses Tkinter for the GUI, OpenCV
for image processing, Pillow for image display, NumPy for numerical operations,
and pandas for Excel export.

This script is intended as a practical research-analysis tool. Results should
be inspected visually and validated against representative images before being
used for formal reporting, publication, or statistical analysis.

Version
-------
Version: 6.8
Application title: Neurite Outgrowth Analysis v6.8 (by Eylan Yutuc)
Script filename: NeuriteAnalysis_v.6.8.py

The previous script, NeuriteAnalysis_v.6.7.1.py, is kept in the repository so
that earlier analyses can be reproduced.

Standalone apps (no Python needed)
----------------------------------
The desktop edition is also available as a ready-to-run app for Windows (.exe)
and macOS (.app, Apple Silicon and Intel), from
https://github.com/e-yut/neurite_outgrowth_analyser/releases and
https://e-yut.github.io/

- Windows: download the .exe and double-click it. The first start takes a few
  seconds. If SmartScreen appears, choose "More info", then "Run anyway".
- macOS: unzip, then right-click NeuriteOutgrowthAnalyser.app and choose
  "Open" the first time.

The apps are not code-signed with a paid developer certificate, which is why
the operating system asks for confirmation. They are built from
NeuriteAnalysis_v.6.8.py with PyInstaller by the GitHub Actions workflow in
.github/workflows/standalone.yml, which also starts each app with --selftest
before it is packaged.

Main features
-------------
1. Load one reference image, typically a 0-hour or baseline image.
2. Load one or more images for analysis.
3. Select an output folder for exported files.
4. Define the reference ROI with multi-pin polygons (3 to 20 pins each),
   including exclusion polygons, in an editor embedded in the main window.
5. Adjust ROIs independently for each analysis image.
6. Manage the polygons in the ROI list panel; undo and redo ROI edits.
7. Save and load ROI polygons as .pnoa files.
8. View the perimeter, longest side and area of the selected polygon.
9. Select the overlay display mode:
   - Color
   - Grayscale
   - B/W
10. Set the image calibration as pixels per micrometre.
11. Configure overlay colour and line thickness.
12. Configure image-processing and detection parameters.
13. Detect neurite-like structures using enhancement, thresholding,
    connected-component filtering, and skeletonisation-like processing.
14. Calculate neurite counts and length statistics in pixels and micrometres.
15. Calculate the net ROI area and the excluded area in square pixels and
    square micrometres.
16. Export results as CSV and Excel files.
17. Export processed overlay images and one .pnoa ROI file per image.
18. Optionally add a calibrated scale bar to exported overlays.
19. Optionally load a config.json file at startup to enable dark mode.
20. Resize the settings panel, ROI list and results table by dragging the
    borders between them.

Important interpretation
------------------------
The script detects image structures according to intensity, morphology, size,
and skeletonisation settings. It does not identify neurites biologically; it
identifies image objects that satisfy the configured computational criteria.
Therefore, the quality of the output depends on image quality, staining,
background, magnification, calibration, ROI placement, and parameter selection.

Always review the exported overlays alongside the numerical results.

Requirements
------------
The following software is required:

- Python 3.8 or later is recommended.
- Tkinter, normally included with standard Python installations.
- Pillow.
- OpenCV with Python bindings.
- NumPy.
- pandas.
- An Excel writer engine supported by pandas, usually openpyxl, for .xlsx export.

Python packages
---------------
Install the required Python packages with:

    python -m pip install pillow opencv-python numpy pandas openpyxl

On some Linux distributions, Tkinter must be installed separately. For Debian,
Ubuntu, or WSL-based environments, the package is commonly named:

    sudo apt install python3-tk

The exact package name may differ between operating systems.

Input image formats
-------------------
The file-selection dialogs are configured for the following image extensions:

- PNG: .png
- JPEG: .jpg
- TIFF: .tif
- TIFF: .tiff

Images are read by OpenCV. Images should be readable by OpenCV and should have
sufficient contrast between neurite-like structures and the background.

Supported channels and display behaviour
----------------------------------------
The analysis converts each loaded image to grayscale before processing. The
original colour image is retained for colour-mode overlays. Grayscale and B/W
modes create alternate bases for the exported overlay image.

The script is not designed to preserve quantitative information from arbitrary
multichannel microscopy files. If a file contains multiple channels, confirm
which channel OpenCV reads and whether that channel is appropriate for analysis.

Starting the application
------------------------
Open a terminal in the directory containing the script and run:

    python NeuriteAnalysis_v.6.8.py

On systems where Python 3 is invoked as python3, use:

    python3 NeuriteAnalysis_v.6.8.py

A Tkinter window should open. If the GUI does not start, check that Python,
Tkinter, and the required packages are installed correctly.

Basic workflow
--------------
1. Start the script.
2. Load a reference image using the "Browse" button beside "Reference (0 h
   image)". The reference image is optional for running the analysis, but it
   can be useful for establishing a consistent ROI.
3. Load the images to analyse using the "Browse" button beside "Images to
   analyse". Multiple files can be selected. Loading replaces the previous
   image list.
4. Choose an output folder.
5. Enter the image calibration in the "Pixels per µm" field.
6. Configure the overlay and detection settings.
7. Pick the reference in the "Image" list above the editor and adjust its ROI
   polygons if a common ROI should be defined.
8. Pick each analysis image in the same list to inspect or modify its ROI.
9. Click "Run Analysis".
10. Inspect the results table. Rows turn grey when the ROI of that image has
    changed since the analysis.
11. Click "Export CSV & Overlays" to save the numerical results, overlay
    images and ROI files.

The separate "Adjust Reference ROI" and "Preview/Adjust ROI" windows of
v6.7.1 are replaced by the editor in the main window.

Reference image and ROI behaviour
---------------------------------
The reference image is labelled as a "0 h image" in the interface, but the
script does not require that the image actually represents zero hours. It is a
user-defined reference image.

When the reference image is loaded, the script attempts to derive a default
rectangular ROI from horizontal image-edge information. If that process is
unsuccessful, it falls back to the full image. "Auto-detect gap" repeats the
detection; it replaces the selected included polygon of the reference and
keeps its exclusions.

The polygons of the reference are copied to every analysis image that has no
ROI of its own, and follow later changes to the reference. Editing the ROI of
an analysis image gives that image its own ROI. "Use reference ROI" returns
the displayed image to the reference ROI and "Apply reference ROI to all" does
so for every image. When image sizes differ, copied pins are clamped to the
image bounds, so check the result.

Editing in the image:

- Drag a pin to move it.
- Click the small dot in the middle of an edge, or press "+ Pin", to add a
  pin ("+ Pin" splits the longest edge of the selected polygon).
- Right-click a pin, or select it and press "− Pin" or the Delete key, to
  remove it.
- Drag inside a polygon to move the whole polygon.
- Drag elsewhere to pan, use the mouse wheel to zoom, double-click to fit.
- Ctrl+Z undoes and Ctrl+Y (or Ctrl+Shift+Z) redoes ROI edits.

A polygon cannot be made to cross itself, and pins stay inside the image.

The ROI list on the right shows the polygons of the displayed image. Its
buttons switch the selected polygon between include and exclude, rename it,
hide or show it (display only) and delete it. The last included ROI cannot be
deleted or turned into an exclusion.

"Save ROI" and "Load ROI" write and read .pnoa files (see "New in v6.8").

Panel sizes are changed by dragging the borders between the panels. They are
not remembered between runs.

ROI area calculation
--------------------
The ROI mask is built by filling every included polygon and then clearing
every exclusion polygon. The stored values are counted from that mask:

- roi_area_px2: net analysed area, the number of mask pixels.
- roi_area_um2: the same in square micrometres.
- excluded_area_px2: area removed by the exclusions, counting only the parts
  that overlap an included ROI.
- excluded_area_um2: the same in square micrometres.

roi_area_px2 plus excluded_area_px2 equals the area of the included polygons
alone. The areas shown in the ROI list are the geometric (shoelace) areas of
the individual polygons and can differ slightly from the pixel counts.

The conversion uses the configured calibration:

    area_um2 = area_px2 / (pixels_per_um ** 2)

Pixels-per-micrometre calibration
----------------------------------
The "Pixels per µm" value is used to convert lengths and areas. The script uses:

    length_um = length_px / pixels_per_um

and:

    area_um2 = area_px2 / (pixels_per_um ** 2)

The default value is 0.287 pixels per micrometre. This is only a default and
must be replaced with the correct calibration for the imaging system and image
set. Entering the inverse quantity, micrometres per pixel, will produce
incorrect results.

Use a calibration determined from the relevant microscope acquisition settings,
scale bar, objective, camera configuration, or image metadata. Use one
consistent calibration for all images in a comparison unless images were
acquired at different scales.

Overlay settings
----------------
Overlay mode controls the base image used for exported overlays:

Color
  Uses the original colour image as the base.

Grayscale
  Converts the image to grayscale and then creates a three-channel image for
  coloured overlay drawing.

B/W
  Applies Otsu thresholding to the grayscale image and uses the resulting
  binary image as the base.

The overlay colour is selected with the "Overlay Colour" button. The overlay
thickness controls the dilation applied to the detected skeleton before it is
drawn. A thicker value produces a more visible overlay but may obscure nearby
structures.

Detection parameters
--------------------
Top-hat size (px)
  Controls the rectangular structuring element used for morphological top-hat
  enhancement. The GUI permits odd values from 3 to 51, with a default of 15.
  Larger values can enhance structures at different spatial scales but may
  alter background and object separation.

Otsu offset
  Adjusts the automatically determined Otsu threshold. The value is added to
  the Otsu threshold and constrained to the valid 0-255 range. Positive values
  generally make detection more selective; negative values generally make it
  more permissive, although the effect depends on the image.

Manual thresh (0=auto)
  The displayed label indicates that 0 uses automatic thresholding. In the
  current GUI, the default is 100 and values above zero are used directly as a
  manual binary threshold. Set this value to 0 to use Otsu thresholding plus
  the Otsu offset.

Min area (px)
  Removes connected components smaller than the specified pixel area. The
  default is 150 pixels.

Min length (px)
  Removes detected contour objects whose contour length is shorter than the
  specified threshold. The default is 50 pixels.

Threshold preview
-----------------
The desktop edition has no threshold preview (the preview_threshold method of
v6.7.1, which had no button, was removed). The web edition offers a live
threshold preview that uses the analysis pipeline.

Image-processing pipeline
--------------------------
For each image, the analysis follows these main stages:

1. Read the image using OpenCV (once, when the image is loaded).
2. Convert the image to grayscale.
3. Create a binary mask from the ROI polygons: included polygons filled,
   exclusion polygons cleared.
4. Restrict the grayscale image to the mask.
5. Apply histogram equalisation.
6. Invert the equalised image.
7. Apply morphological top-hat enhancement using a rectangular kernel.
8. Apply Gaussian blur with a 5 x 5 kernel.
9. Apply either the manual threshold or Otsu threshold plus offset.
10. Apply the ROI mask again, so that nothing outside the ROI or inside an
    exclusion is detected (new in v6.8).
11. Label connected components.
12. Remove components below the minimum-area threshold.
13. Generate a skeletonisation-like representation using repeated erosion,
    dilation, subtraction, and accumulation.
14. Find external contours in the resulting skeleton image.
15. Exclude contour objects shorter than the minimum-length threshold.
16. Calculate summary statistics from the remaining contour lengths.
17. Draw the resulting detection mask on the selected overlay base.

The skeletonisation stage is described in the source code as a
"skeletonise-like thinning via morphological approach". It is not the same as
all specialised one-pixel skeletonisation algorithms. The resulting contour
lengths should therefore be interpreted as image-analysis measurements defined
by this implementation.

Measurements generated
----------------------
For every analysed image, the script calculates:

- Neurite count: number of detected contour objects meeting the minimum-length
  criterion.
- Total neurite length in pixels.
- Total neurite length in micrometres.
- Maximum neurite length in pixels.
- Maximum neurite length in micrometres.
- Average neurite length in pixels.
- Average neurite length in micrometres.
- Median neurite length in pixels.
- Median neurite length in micrometres.
- Net ROI area in square pixels.
- Net ROI area in square micrometres.
- Excluded area in square pixels.
- Excluded area in square micrometres.

If no objects pass the filtering criteria, the numerical summary values are set
to zero rather than causing an error.

Results table
-------------
The GUI displays the following columns:

- File
- Neurite Count
- Total Neurite Length (px)
- Total Neurite Length (µm)
- Max Neurite Length (px)
- Max Neurite Length (µm)
- Average Neurite Length (px)
- Average Neurite Length (µm)
- Median Neurite Length (px)
- Median Neurite Length (µm)
- ROI area and excluded area, each in px² and µm²

Rows shown in grey belong to images whose ROI changed after the analysis.

Hovering over a table heading displays a tooltip describing the corresponding
measurement.

Exported files
--------------
When export is successful, the selected output folder receives the following
file types.

neurite_results.csv
  A comma-separated file containing one row per analysed image. The exported
  fields are:

  - file
  - num
  - tot_px
  - tot_um
  - max_px
  - max_um
  - avg_px
  - avg_um
  - med_px
  - med_um
  - roi_area_px2
  - roi_area_um2
  - excluded_area_px2
  - excluded_area_um2

  The file is written as UTF-8 with a byte-order mark so that Excel opens it
  correctly.

roi_<original_filename_without_extension>.pnoa
  The ROI polygons used for the analysis of each image. The file can be
  loaded again with "Load ROI" in either edition.

neurite_results.xlsx
  An Excel workbook containing the result records, excluding the in-memory
  overlay image arrays. Excel export depends on a working pandas Excel writer
  engine such as openpyxl. If Excel export fails, the script displays a warning
  but continues with CSV and overlay export.

overlay_<original_filename>
  An overlay image for each analysed file, written in the format of the
  original file's extension; if no extension is present, .png is appended.
  The web edition always writes PNG.

If the ROI of an image was changed after the analysis, the export asks for
confirmation: it contains the results and ROI files of the last analysis.

Scale bars
----------
Scale bars are added only during overlay export and only when "Add scale bar"
is enabled.

Available positions are:

- Bottom Right
- Bottom Left
- Top Right
- Top Left

The scale-bar pixel length is calculated as:

    scale_bar_length_px = scale_bar_length_um * pixels_per_um

The displayed label is user-defined and defaults to "1000 µm". The label is not
automatically recalculated if the length is changed, so update the label to
match the selected length.

The scale-bar colour is selected independently from the neurite overlay colour.

Configuration file
------------------
At startup, the script checks for a file named config.json in the current
working directory. If the file exists and contains:

    {
        "dark_mode": true
    }

the script attempts to apply a dark Tkinter palette. Invalid or unreadable
configuration files do not prevent the application from starting.

A minimal example config.json is:

    {
        "dark_mode": false
    }

The configuration file is optional. The script does not require it for normal
operation.

Recommended analysis practice
-----------------------------
1. Analyse a representative pilot image set before processing a full experiment.
2. Confirm that the pixels-per-micrometre value is correct.
3. Inspect the reference ROI and all per-image ROIs.
4. Run a pilot analysis (or use the web edition's threshold preview) to
   evaluate segmentation.
5. Compare detected structures against the original images.
6. Inspect exported overlays for false positives and missed neurites.
7. Keep processing parameters constant across images in a planned comparison,
   unless there is a documented reason to change them.
8. Record the script version, image set, calibration, ROI settings, and all
   detection parameters.
9. Retain the raw images and exported overlays together with the CSV/XLSX files.
10. Apply the same biological inclusion and exclusion rules independently of
    the software output.

Reproducibility checklist
-------------------------
For each analysis, record:

- Script version.
- Python version.
- Operating system.
- Package versions.
- Microscope and objective.
- Image acquisition settings.
- Image file format and bit depth.
- Pixels-per-micrometre calibration.
- Reference image identity.
- ROI coordinates or ROI-selection procedure.
- Overlay mode and colour.
- Overlay thickness.
- Top-hat size.
- Otsu offset.
- Manual threshold.
- Minimum connected-component area.
- Minimum contour length.
- Whether scale bars were included.
- Output filenames and analysis date.

Potential limitations
---------------------
- The application assumes that the selected image-processing settings are
  suitable for the image set.
- Thresholding may be sensitive to uneven illumination, background variation,
  saturation, noise, staining intensity, and image compression.
- Connected-component filtering can remove genuine short or faint structures.
- Large artefacts may be retained if they satisfy the area criterion.
- The computed contour length is an image-derived measurement and may not equal
  the true biological neurite length.
- Branches, crossings, merged structures, and fragmented neurites may affect
  the number and length measurements.
- The scale bar is a visual annotation and does not independently verify image
  calibration.
- Different image dimensions or acquisition scales require careful ROI and
  calibration review.
- Excel export requires an appropriate writer engine.
- Tkinter and OpenCV GUI behaviour can vary between operating systems and
  headless environments.
- The code should be tested on the target system before deployment to a wider
  research group.

Troubleshooting
---------------
The GUI does not start
  Confirm that Python and Tkinter are installed. Then test the dependencies:

      python -c "import tkinter, cv2, numpy, pandas; from PIL import Image"

A package import fails
  Install or update the missing package with pip. For example:

      python -m pip install --upgrade pillow opencv-python numpy pandas openpyxl

No images are available in the dialog
  Confirm that the files use one of the supported extensions and that the files
  are readable. Copying the files to a local working directory can help rule
  out network or permission problems.

The analysis reports no neurites
  Inspect the ROI, lower the manual threshold or set it to 0 for automatic
  thresholding, reduce the minimum area or minimum length, and review the
  top-hat size. Confirm that the image contains sufficient contrast.

Too many false positives are detected
  Increase the manual threshold, adjust the Otsu offset, increase the minimum
  area or minimum length, revise the ROI, and inspect the source image for
  background artefacts.

Measurements are in the wrong physical units
  Verify that the entered value is pixels per micrometre, not micrometres per
  pixel. Confirm that the calibration applies to every image.

The overlay is difficult to see
  Change the overlay mode or colour and increase the overlay thickness. Avoid
  using a colour that is similar to the underlying image.

Excel export fails
  Install an Excel writer such as openpyxl:

      python -m pip install openpyxl

  CSV and overlay export may still succeed even if the Excel file cannot be
  written.

The scale bar appears incorrect
  Check the pixels-per-micrometre value, scale-bar length, image dimensions,
  position, and label. Remember that the label is entered manually.

Source-code structure
--------------------
The script is organised into the following main components:

- Imports and dependency setup.
- Polygon geometry helpers (area, perimeter, self-intersection test).
- .pnoa writer and reader (to_pnoa, parse_pnoa).
- Image reading and writing that tolerates non-ASCII paths.
- detect_gap, roi_mask and analyse_image: the measurement pipeline, usable
  without the GUI.
- ToolTip: hover tooltips for GUI elements.
- Item: one loaded image with its polygons, undo history and result.
- RoiEditor: the image canvas with pin, polygon, pan and zoom interaction.
- NeuriteApp: interface, ROI commands, analysis and export.
- Main application startup and optional configuration loading.

Creator and attribution
-----------------------
Created by Eylan Yutuc.

If this script is adapted, redistributed, or incorporated into another
workflow, retain creator attribution where appropriate and document any
changes that could affect image processing, measurements, exports, or
interpretation.

Suggested citation wording
--------------------------
Yutuc, E. Neurite Outgrowth Analysis v6.8. Python graphical image-analysis
software for neurite-like structure quantification. Version 6.8.

License
-------
No explicit licence is declared in the supplied script. Before redistribution,
modification, or incorporation into a larger software package, add an
appropriate licence and clarify the permitted use, modification, and
redistribution terms.

Disclaimer
----------
This software is provided for research and educational use. The creator makes
no guarantee that the generated measurements are suitable for a particular
experimental, clinical, regulatory, diagnostic, or publication purpose.
Users are responsible for validating the workflow, calibration, segmentation,
quality-control procedures, and interpretation of results for their own data.
