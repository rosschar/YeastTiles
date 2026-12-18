# YeastTiles

See [design.md](design.md) for the project overview and pipeline.

Two installable packages live under `src/`:

- `tileclass` — tile-grid viewer/classifier (`tiled_viewer` entry point)
- `yeastprep` — raw-image prep pipeline (`yeastprep` / `yeastprep-batch` entry points)

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for environment
management. Clone the repo, then sync the profile that matches the machine:

```bash
uv sync --extra gpu       # NVIDIA GPU workstation
uv sync --extra gpu-amd   # AMD GPU workstation (Linux only)
uv sync --extra lite      # laptop / tablet / anything else
```

- **`gpu`** -- the whole pipeline: `yeastprep` data reduction, denoise,
  deconvolution, segmentation, tile generation, and VICReg/classifier
  training. Pulls the CUDA 13.2 torch build on Linux/Windows.
- **`gpu-amd`** -- the same as `gpu`, on the ROCm 7.2 torch build (Linux
  x86_64 only; see "Installation notes" below).
- **`lite`** -- `tiled_viewer` browsing and annotation, running and
  fine-tuning the classifier, and plotting. Pulls the CPU-only torch build
  on Linux/Windows (a few hundred MB instead of several GB of CUDA
  libraries). A project can consist of nothing but its packed `.tiles`
  containers -- `tiled_viewer` has no notion of FOVs, raw stacks, or a
  `yeastprep` project, so point it at container files directly (see "Using
  tileclass" below). `yeastprep` also launches here: its Classifier Training
  and Classify Tiles pages work, Denoise needs nothing beyond torch, and
  the Segmentation page says it needs the `prep` extra.

The profiles are declared conflicting, so one environment holds one of
them. Pass the same `--extra` on every later `uv sync` -- a bare `uv sync`
removes the extras again. (`uv run` doesn't; it leaves an already-synced
environment alone.)

A fresh clone has no profile, so a bare `uv run yeastprep` before the first
`uv sync --extra ...` stops with a dialog naming the missing package and
listing the three profiles to choose from. torch is only pulled in by the
`classification` extra and the profiles built on it, because which build
(CUDA, ROCm, CPU) it should be depends on the machine. `uv.lock` pins every
build, so the same profile gives the same versions on every platform.

Tests and the dev group: `uv sync --extra gpu` already includes the `dev`
group (pytest) by default. Notebooks under `notebooks/` need
`--extra notebooks` on top of `gpu`.

### Installation notes

- **macOS (Apple silicon).** Every profile uses the regular PyPI torch,
  which runs on the GPU through Apple's Metal backend (MPS); the profiles
  only differ in which packages come along.
- **Intel Macs, including iMacs with AMD Radeon GPUs, can't run any
  profile.** PyTorch stopped publishing Intel-Mac wheels after 2.2, and
  ROCm doesn't exist on macOS, so there's no torch build to install. They
  can still run the base install (`uv sync` with no extras) to browse and
  hand-annotate tiles in `tiled_viewer`; run classification on another
  machine. Supporting them would take a separate old stack (torch 2.2.2 on
  Python 3.12 or older, against the 3.13 pin), with unreliable MPS on those
  GPUs, so it isn't set up.
- **AMD GPUs (`gpu-amd`) are Linux x86_64 only** -- PyTorch publishes no
  ROCm wheels for Windows or macOS. The machine needs a ROCm-supported
  Radeon/Instinct GPU with AMD's Linux driver installed. ROCm torch drives
  the GPU through the same `torch.cuda` API, so the code is the same as on
  NVIDIA; the training page's device picker just labels it "ROCm".
- **Windows.** `gpu` (NVIDIA) and `lite` both work; there's no AMD GPU
  option.

### Building-block extras

The profiles are bundles of smaller extras, which can still be combined by
hand for an unusual machine:

- `classification` -- torch, pyvistra/qtkit, scikit-learn, plotting.
- `prep` -- cellpose, scipy/vispy (Segmentation).
- `psf` -- `psfkit`, for calculating 2D and 3D PSFs. Deconvolution
  can also use existing PSF TIFFs.
- `notebooks` -- jupyter.

Without a profile, torch comes from plain PyPI (CUDA 13.0 on Linux
x86_64, CPU-only on Windows). The base install with no extras at all is
just the Qt tile viewer; Auto-Annotate then shows a dialog about the
missing `classification` packages rather than crashing.

### Third-party packages

`pyvistra` and `qtkit` (`classification`) and `psfkit` (`psf`) are
git-URL dependencies in `pyproject.toml` -- `uv sync` clones them itself.

### GPU / PyTorch

The torch build per profile is set in `[tool.uv.sources]` /
`[[tool.uv.index]]` in `pyproject.toml`: the `pytorch-cu132` index for
`gpu`, `pytorch-rocm72` for `gpu-amd`, `pytorch-cpu` for `lite`, PyPI on
macOS. For a GPU machine whose driver doesn't support CUDA 13.2 or ROCm 7.2,
point that index at a different `download.pytorch.org/whl/cuXXX` or
`.../rocmX.Y` URL and re-run `uv lock`.

This only works through `uv sync` / `uv run` (uv's project workflow) -- `pip
install` doesn't read `[tool.uv.sources]`. `uv.lock` and `.python-version`
are committed, so `uv sync` on a new machine installs Python 3.13 if needed
and reproduces the exact resolved versions, including the pinned git
commits, without re-resolving.

## Data model

A "project" is just a folder that holds raw multi-channel Z-stacks (`.ims`/
`.czi`/`.nd2`). There's no separate raw-input picker -- you point `yeastprep`
at that folder and it creates numbered stage subfolders in place, alongside
the raw files:

```
<project>/
  <stem>.ims / .czi / .nd2   raw 3D stacks (untouched by yeastprep)
  01_reduced/       <stem>.tiff   multichannel 2D: [brightfield, target, other fluorescence...]
  02_denoised/      <stem>.tiff   optional
  03_deconvolved/   <stem>.tiff   optional
  05_tiles/         <fov>.tiles (packed cell crops) + tile_index.csv
                    + <fov>.txt annotations + categories.tsv
  06_classifier/    classifier training runs (weights + metadata)
  .yeastprep_project.json   per-project params, run history, source-stage choices
```

Pipeline, in order (see [design.md](design.md) for the full rationale):

1. **Raw -> Reduced (01_reduced)**: the brightfield channel is flattened to
   its best-focus 2D plane; every fluorescence channel is sum-projected.
   The selected target remains channel 1 and the other fluorescence channels
   follow it. All are saved as one multichannel TIFF per field of view -- this is the
   step that collapses the large raw footprint down to something small
   enough to work with directly.
2. **Denoise (02_denoised)** -- optional. Any or all channels of each image are
   denoised by a small network fitted to that image alone (self-supervised,
   Noise2Self-style; about 30 s per channel on an Apple M5) -- nothing to
   train beforehand and no checkpoints. See `core/denoise.py`.
3. **Deconvolve (03_deconvolved)** -- optional, Poisson-ML deconvolution of
   any selected fluorescence channels. Each channel must be assigned its own
   wavelength-appropriate PSF; brightfield is passed through because the
   fluorescence PSF model does not apply to transmitted-light contrast. Reads from
   02_denoised if that ran, else 01_reduced.
   Open a field on the **Deconvolve** tab, then click **Fill from image
   metadata** in the **PSF Calculator**. The calculator matches the field
   to its original acquisition and lists its fluorescence channels. It
   uses the selected channel's emission wavelength and fills the available
   NA, immersion RI, sampling and axial range. A same-stem microscope
   metadata text file can supply objective settings and the acquired Z span.
   Confirm the sample RI and enter any missing values. The calculator's
   numerical axial spacing and grid settings can still be set independently.
   Selecting a fluorescence channel in the calculator also selects the matching
   processed channel. When you select a PSF file, YeastPrep looks for PSFs for
   the other emission wavelengths in the same folder. Use filenames such as
   `psf_445nm.tif` and `psf_510nm.tif`. If several files match a channel, choose
   one manually. Review the checked channels and PSF assignments before running
   the batch.

Reduced TIFFs created by older versions still contain only brightfield and
the original target, so the processing pages can only list those two planes.
Re-run Data Reduction from the raw acquisition to create multichannel reduced
TIFFs before processing additional channels. Use a separate project copy when
comparing against an existing analyzed project so masks and annotations remain
associated with their original images.
4. **Segment**: Cellpose masks each cell in the brightfield channel of
   whichever 2D stage is currently the "source" (see below) -- masks are
   cellpose's own `_seg.npy` sidecars, kept in a `.cellpose_bf/` subfolder
   of that stage's folder (next to brightfield-only copies of the images)
   rather than in a numbered folder of their own, so the real Cellpose GUI
   can open that folder directly for manual correction.
5. **Tile (05_tiles)**: crops every segmented cell into a fixed-size
   3-channel tile (brightfield, target, mask), packed into one compressed
   container per FOV (`05_tiles/<fov>.tiles`, see
   `tileclass/tile_container.py`) so each FOV keeps its own annotation
   sidecar file without needing thousands of loose per-cell files on disk.
   **Tiles are the project's primary data** -- what gets pooled
   across experiments, annotated, and used for classification; everything
   upstream exists to produce them
   reproducibly, not as an end in itself.

Since Denoise/Deconvolve are optional, "the source stage" for Segmentation
and Tile Generation is resolved automatically (most-downstream stage that
has output wins: deconvolved > denoised > reduced), or pinned explicitly
via the tree panel's source dropdown -- persisted per-project.

**Archiving raw/intermediate data**: raw stacks are large and are expected
to eventually move to a storage server and get deleted from the local
disk once a stage has consumed them (the same will likely happen to
01-03 once tiling is done). The app is built around that: freshness is
inferred live from what's on disk, and a stage whose producer folder has
been emptied out shows as a distinct "archived" status (blue) rather than
a false "stale" (amber) -- it just means "can't verify, presumed fine,"
not "something's wrong." Nothing needs to be marked or configured for
this; it self-heals if the archive is ever remounted.

## Using yeastprep (processing pipeline)

```bash
uv run yeastprep [path-to-project-folder]
```

The window has three parts: a navigation strip across the top, a sidebar
with the project tree, and the current page filling the rest. The strip has
one chip per pipeline stage (colored by that stage's status), followed by
the Classifier Training and Classify Tiles pages. Click a chip to open its
page; the current page is underlined, and a thin bar under a chip shows a
batch or training run still going on that page.

The project tree lists every stage's files. **Click a file** to select it --
a "Selection" panel under the tree then lists exactly which tasks apply to
it right now (e.g. a 01_reduced file might offer *Denoise this file*,
*Deconvolve this file*, *Segment this file*, *Preview*), computed from the
project's actual current state rather than a fixed rule. **Click one of
those actions** to jump to the page that handles it, with the file already
loaded. Checkboxes in the tree control which files a page's batch button
processes; batch buttons enable only once there's something valid to run.

To run just the first stage (Raw -> Reduced) without the GUI:

```bash
uv run yeastprep-batch <input_folder> <output_folder> [--pattern "*.ims"] [options]
```

It flattens every matching raw stack into a multichannel TIFF in
`<output_folder>`, skipping (and reporting) files that fail rather than
aborting the run. `--help` lists the options (tiling, focus prominence,
channel numbers).

To remove a blurry border, set **Border crop** in **Data Reduction → Field
Flattening** or pass `--crop-border-percent 10` to `yeastprep-batch`.
**Off** (0) keeps the full field. A nonzero value retains a centered square
after trimming at least that percentage from each of the four edges. At
10%, a square field keeps approximately the middle 80% of its width and
height. Rectangular fields lose extra pixels along their longer axis.
The processed preview and saved brightfield and target images all use the
same crop, with their pixel spacing preserved.

Use a separate project/output folder to compare crop sizes on the same
fields. Data Reduction refuses to overwrite a reduced TIFF with a
different-sized image. Rerun any downstream processing, segmentation,
and tile export on the cropped outputs so the masks and tiles use the new
coordinates.

### Segment microscope-processed images directly

1. Open the folder containing the source images. Set **Raw file type**
   to match them, including `*.tif` or `*.tiff` for TIFF exports.
2. Under **Segmentation / Tile Generation source**, choose
   **Direct from source images (skip preprocessing)**.
3. Select a source image and click **Preview direct segmentation**. In
   **Direct source view**, choose the segmentation channel and the Z view.
   Use **Middle slice**, select a specific Z slice, or choose
   **Maximum-intensity projection**. A single-plane image uses its one
   plane. Check the source fields and click **Segment & Save Selected**.
4. In **Tile Generation**, select the fields under **00 · Direct views**
   and export tiles as usual.

This route bypasses Data Reduction's field flattening and border crop,
Denoise, and Deconvolve. YeastPrep stores the selected 2D view of all
channels and its masks under `00_direct/`. It uses the first time frame
of each input file. The view keeps the source XY coordinates. It supports
single-channel imports as well as multichannel inputs. For classification
or VICReg, use a checkpoint trained on the numbered acquisition channels
in those tiles.

To compare a different slice or projection for the same field, use a
separate project copy. YeastPrep protects existing views and tiles from
being replaced with a different source view.

### Keep the Z stack through processing

Choose **3D stack (optional volume processing)** in the segmentation source
menu. Select a source file and click **Set up 3D segmentation**. The middle
slice, selected slice, or maximum-intensity projection is still the 2D image
used for Cellpose and the tile grid.

- Leave the 3D preprocessing controls empty when the microscope software
  has already processed the stack.
- Check **Denoise** for each channel you want denoised. The existing
  denoiser runs independently on each Z slice.
- To calculate PSFs, click **Calculate 3D PSFs…**. YeastPrep reads the
  stack's X, Y and Z pixel sizes and the emission wavelengths for its
  fluorescence channels. Check the optical settings and enter any missing
  values. Choose **Calculate and Save All 3D PSFs…** to write one calibrated
  OME-TIFF per channel to a folder, or select one channel and use **Compute**
  and **Save PSF As…**. Saved PSFs are assigned to their acquisition channels.
- You can also select an existing 3D PSF TIFF with matching stack spacing.
  Set the camera offset and background in per-voxel units. The Deconvolve
  page's PSF Calculator still offers **Projected 2D PSF** for flattened images.

Click **Segment & Save Selected**. Optional processing writes a
lossless full-resolution stack to `00_processed_volumes/`. Segmentation
uses an associated 2D view under **00 · 3D segmentation views**, and Tile
Generation reads that view. Each input file uses its first time frame.

## Using tileclass (tile viewer / annotation)

```bash
uv run tiled_viewer <fov>.tiles [<more>.tiles ...] [--fov NAME ...]
```

Also reachable from yeastprep's Tile Generation page ("Open in Tile
Viewer"). Browses the cell tiles of one or more `.tiles` containers in a
grid (one container per FOV; tiles are shown by FOV and cell index), and
annotates them. Each container keeps its own annotation sidecar
(`<fov>.txt` next to it), so passing several containers pools tiles from
several experiments into one session.

In **View → Colors**, select **Outline** on **Segmentation mask**
to show its perimeter while leaving the inside of
the cell clear. **Additive** and **Overlay** show a filled mask. Use the
channel checkboxes to control which planes are in the composite and the
swatches to set each plane's color. Visibility, color, contrast, opacity,
and blend mode are saved automatically. The UMAP tile grid reads the same
settings for each field. **Black out pixels outside the mask** is saved
with those settings. It is available in the viewer's **Colors** controls
and beside the UMAP tile grid. In UMAP, changing it applies to the fields
in the current lasso, or the plotted pool if the grid is empty.

### Acquisition channels and original Z slices

**Tile Generation** exports every channel in the selected processing stage
and the segmentation mask. Channels display their one-based acquisition
number and emission wavelength where recorded. An older tile or reduced
TIFF may lack this metadata. Re-export tiles from a multichannel TIFF to
use all its channels, or rerun Data Reduction first if the TIFF still
contains only two planes.

To inspect features that are hard to see in a projection, right-click a tile,
choose **View Full Size**, then **Inspect Original Z Stack**. Use the Z slider and
independent channel checkboxes and colors. The optional outline shows the
2D Cellpose footprint at each slice. Keep the matching raw stack in the
project root and the packed tiles in `05_tiles/`. The viewer uses the first
time frame of the original acquisition, as the reduction pipeline does.
Older tiles need a saved centroid
and their matching `01_reduced` image so their crop can be aligned.


### Export calibrated cell TIFFs for Fiji

For individual cells, select tiles in the viewer and use **File → Export
Selected Cells as TIFFs**. To export across time points, check the desired
fields in the **Classify Tiles** pool and click **Export Cell TIFFs from Checked
Fields**. The batch includes all cells in each checked field, regardless of
annotation category. Choose an output folder. Each run creates a new
`tile_stacks_*` folder with one subfolder per field and one losslessly
compressed `<cell_id>_stack.ome.tif` per cell. Cancelling keeps completed TIFFs.

Choose **Original source image** to crop the project input, including all
available Z slices. Choose **Processed image used for this tile** to crop
the recorded stage image. That is a full stack for 3D mode and a single
plane for the 2D workflow. Re-export older packed tiles to record their
processed source. The export dialog defaults to the saved blackout
setting and lets you override it. When enabled, the export zeroes pixels
outside the cell footprint on every slice. Otherwise it preserves the
source pixel values across the full crop. The XY window follows the tile
size and clips at the image boundary.

Use **Plugins → Bio-Formats → Bio-Formats Importer** in Fiji to open the TIFF
as a hyperstack. The TIFF stores the source reader's available pixel and Z
spacing, channel names and wavelengths, and the crop's origin in the source.
It stores the viewer's channel colors and embeds visibility, contrast,
opacity and blend settings as OME annotations. Other readers can interpret
display settings differently. Each TIFF also embeds the available acquisition
and processing metadata in its OME annotation
so the information travels with an individual crop. The same information is
available in the field folder as `source_metadata.json` and any copied
microscope metadata text files. Use the original image as the authoritative
record for proprietary fields the source readers do not expose.

Annotating: click / Shift-click / Ctrl-click (or Ctrl+A) to select tiles,
then press a number key to apply that category -- the legend under the
toolbar lists them (Annotate > Manage Categories... edits the list). The list
is shared by every FOV in a project, kept in `05_tiles/categories.tsv` (one
name per line, in number-key order); copy that file into another project's
`05_tiles/` to reuse the same categories there. T picks
a category from a list instead, Delete clears it. Annotate > Auto-Annotate
Page runs the deployed classifier on the current page's un-annotated tiles;
its predictions show a confidence and a dashed outline until you accept them
(A) or relabel them. Group by Category (G) sorts the page so the least
confident predictions come first; Clear AI Predictions drops every
unconfirmed prediction so a newer model can redo them.

Training the classifier and pretraining the VICReg backbone happen on
**Classifier Training**. In **Input channels**, choose any subset of the
numbered channels available in the checked fields. The checkpoint records
that selection for inference and UMAP embedding extraction. Choose
**ImageNet weights** when starting with a different set of input channels.
Older two-plane checkpoints still use their original inputs.

On the Classify Tiles page, **Run Inference on Pool**
scores every tile in the checked FOVs and saves the latest predictions in
`05_tiles/<fov>.predictions.json`. Human-reviewed annotations are preserved.
These include both manually assigned labels and AI labels accepted by a human.

- In **Results**, **Save Counts by Source (CSV)** exports counts by project,
  FOV, time, and category, with the total and percentage for each source.
  The `human_reviewed` and `ai` rows contain all available labels from each
  source. The `human_reviewed_paired` and `ai_paired` rows count the same
  cells with labels from both sources. **Save Per-Tile Table (CSV)** includes
  both categories and the AI confidence on each cell's row.
- **Annotation Analytics** reads time in hours from the FOV name, for example
  `wt_0hr_field01` or `wt_12hr_field01`. Each tile takes the time of its
  source FOV. The plot pools fields at the same time and shows counts and
  the share of each source in each category. **Compare the same reviewed
  cells** limits the plot to the paired rows. In **Setup**, you can edit
  missing times or exclude fields. The exported counts retain the FOV
  and project identifiers.
- For projects classified with earlier versions, rerun **Run Inference on
  Pool** with the intended checkpoint. Before rerunning, the exports can
  include the AI predictions still present in the annotations. Predictions
  that were overwritten or accepted have to be recomputed for a comparison.
  The CSV's `ai_prediction_run` identifies the saved run for each FOV.

The **Embeddings** tab shows a UMAP of a backbone's tile embeddings.
VICReg pretraining learns from every pooled tile without labels;
every few epochs (the "kNN score every" setting) it scores the backbone with
a kNN vote over the annotated tiles -- the same score as Explore Embeddings
-- and saves the best-scoring epoch, or the last epoch when there are no
annotations or the setting is 0. Both pages share one
classification pool of projects, kept between sessions (select a project's
05 · Tiles entry in the tree and choose "Add Project to Classification
Pool", or use "Add project..."), and both use only human-set or accepted
annotations as ground truth. The project list is shared, but each page has
its own FOV checkboxes (right-click a project to check/uncheck all, or check
only one FOV): narrowing Classify Tiles to a few FOVs to sample a
sub-population for Explore Embeddings leaves the training FOVs alone. A
training run saves to the first pooled project's `06_classifier/` folder;
"Deploy Latest" then makes it the model the tile viewer and Classify Tiles
use.

## Tests

```bash
uv run pytest
```
