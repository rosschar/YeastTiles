# Scratch design document for YeastTiles project

## Project overview

This project provides a self-contained implementation for processing images of yeast cells: brightfield + DAPI-stained. The goal is to build an intuitive pipeline for processing raw data (3D, 2 or more channels): reducing them into much smaller 2D images. Individual yeast cells are segmented, cropped, and masked; this is the primary input for a neural-network based classifier to score each yeast tile.

## Project dependencies

This project depends on cellpose-SAM (the default 'cellpose' install from PyPI as of August, 2026), PyQt, pyvistra and pytorch. Cellpose is used for yeast segmentation. pyvistra is used to render images. Optional denoising fits a small self-supervised network to each image (`core/denoise.py`).


## General pipeline

1) Raw data (3D, 2 or more channel). Default format is imaris, but pyvistra handles the io via `pyvistra.io.load_image`. One of the channels must be a brightfield channel because it will be used for yeast segmentation.

2a) First a focal slice would need to be extracted from the brightfield channel to obtain the 'best' image for yeast segmentation. Because of the large field of view typically collected for the experiment, the sample is not perfectly flat and needs to be corrected. This is done via polynomial fitting under the folder notebooks/01_flatten_field.ipynb. Once corrected, a uniform focal plane with the best defocus value for a good contrast of yeast cells is chosen (typically +1 micron defocus, giving dark inside and light boundary). This is the input for cellpose for individual yeast cell segmentation.

2b) Separately, every fluorescence channel is sum-projected to reduce the 3D acquisition to much smaller 2D images. A selected target channel remains the primary classifier channel. Any fluorescence projection can be deconvolved with an equivalent 2D PSF that is also sum-projected from a 3D PSF using matching optical parameters as the acquired data (NA, emission wavelength, lateral pixel spacing). Each wavelength requires its own PSF assignment. The axial pixel spacing is oversampled to ensure complete depth of focus coverage for the data. So, if data is acquired over a 10 micron axial range, then the PSF should at least cover 10 microns with spacing at least 2.3x Nyquist in z. These processed images are then used with the output from 2a to create yeast tiles.

Implementation note: 2a and 2b's outputs are saved together as one multichannel TIFF per FOV. Channel 0 is the flattened brightfield, channel 1 is the selected target, and all remaining fluorescence projections follow. Embedded metadata records each plane's original acquisition index, name, wavelength, and role. Segmentation only reads channel 0; optional denoising can process any plane, while deconvolution can process any fluorescence plane with a channel-specific PSF. Both stages preserve unselected planes and write the complete stack under `02_denoised/` / `03_deconvolved/`. Manual mask correction in the real Cellpose GUI operates on a brightfield-only companion TIFF generated alongside each combined file (`core/combined_tiff.py::write_brightfield_tiff`, kept in a `.cellpose_bf/` subfolder so it doesn't get mistaken for another FOV) -- cellpose-SAM (4.x) removed the old channel-picker/chan2 selection, so opening the multichannel file directly would segment on fluorescence too.

3) A yeast 'tile' is a homogeneously sized (64x64 pixels) from applying the yeast segmentation results from 2a to crop a 64x64 region around each individual cell. The mask file is a binary 'image' containing 255 pixel value for a cell and 0 outside. The image themselves are not masked.


4) The yeast tiles are then fed into a neural network using self-supervised 
VICReg scheme to generate high-quality embeddings for sample efficient image classification in the next step. A text file keep track of the classification of each tile, which is used for training a lightweight neural network doing the
 actual classification.


 ## Desired features for the project


 1) For every step 1-2a/2b, it's helpful to have a visual check before moving to the next stage, per image. For step 1, we need a decent multi-channel visualizer  which can be 'borrowed' from pyvistra. For step 2, we need a way to visualize and diagnose the field flattening process and tune its parameters.

 2) The corpus of data (yeast tiles) should be allowed to accumulate to gradually improve the classifier as more data is collected and annotated. This places  some burden on the organization of the data. A good UI must be designed to allow  users to "pool" tiles from various experiments (preferably organized in individual   folders) for a 'global' training run of the network. The networks (the embedding  generator and the classifier) should be able to be trained separately. This is  because we want to separate the quality of the embedding from the self-supervised  training from the supervised training aspect for maximum flexibility.

 3) The same folder 'pooling' can be used for training cellpose models to improve its performance tailored to our specific experiment. However, the cellpose UI itself must be used for streamlined mask correction (it generates .npy files  for each corrected segmentation results in the same folder). Re-training the   cellpose network is typically done per-folder, but we want to get around that  because we want to be able to train cellpose with a more diverse dataset that  may be organized in different folders. This project should have a UI to easily  train cellpose models and quickly assess its performance. Pyvistra can be used  for the visualization here.

 4) Once cropped, we already have a decent yeast tile viewer. We'll just have to
 polish it with sensible defaults for a typical dataset acquired in our experiments.

