"""vdm: vision-based displacement measurement pipeline (CES 6876 project).

Modules
-------
config   load the project YAML
imageio  read RAW (CR2/DNG via rawpy) or TIFF/PNG/JPG as 8-bit grayscale
exif     capture time, focal length and camera model (exiftool, exifread fallback)
tags     AprilTag 36h11 detection, sub-pixel corners, centers, edge length, roll axis
calib    ChArUco board (AprilTag 36h11 dictionary), detection and intrinsic calibration
pose     tag/board pose, camera tilt, coplanarity
synth    synthetic renderers used for verification and the self-test
stats    error metrics
"""
__version__ = "3.1.0"
