# Stereo 3D Structure Reconstruction via Epipolar Geometry

A pipeline that takes stereo image pairs and produces colored 3D point cloud reconstructions. Two approaches are implemented: one for uncalibrated images and one for calibrated images.

## Methods

**Method 1 — Uncalibrated (`flickr.py`, Flickr1024 dataset)**

Uses a stereo pair of a historic building. SIFT keypoints are extracted from both images and matched with FLANN. The fundamental matrix is estimated with `cv2.findFundamentalMat` and used to rectify the images via `stereoRectifyUncalibrated`. A disparity map is then computed with SGBM and converted to a point cloud. Since no camera intrinsics are available, depth is in arbitrary units.

**Method 2 — Calibrated (`kitti.py`, KITTI dataset)**

Uses a pre-rectified stereo pair of a street scene. With the focal length, baseline, and principal point from the KITTI calibration file, SGBM is applied directly to get a disparity map. Depth is computed as `depth = (f × baseline) / disparity` and each pixel is back-projected into real metric 3D space.

## Requirements

```bash
pip install numpy opencv-python matplotlib
```

## Usage

```bash
python flickr.py   # → flickr_pointcloud.ply
python kitti.py    # → kitti_pointcloud.ply
```
