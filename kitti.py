import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv

# Load the stereo images
# Load color image separately to use for point cloud coloring
img1_color = cv.imread('assets/KITTI/L.png')
img1_color = cv.cvtColor(img1_color, cv.COLOR_BGR2RGB)
img1 = cv.cvtColor(img1_color, cv.COLOR_RGB2GRAY)
img2 = cv.imread('assets/KITTI/R.png', cv.IMREAD_GRAYSCALE)

plt.subplot(121)
plt.imshow(img1_color)
plt.axis('off')
plt.subplot(122)
plt.imshow(img2, cmap='gray')
plt.axis('off')
plt.show()

# Camera parameters from KITTI calibration file (P2, P3)
# f  = focal length in pixels
# cx = horizontal principal point
# cy = vertical principal point
# baseline = physical distance between the two color cameras in meters
f        = 718.856
cx       = 607.190
cy       = 185.216
baseline = 0.54

# Compute a disparity map using OpenCV's stereo semi-global block matching StereoSGBM.
# KITTI images are already rectified so SGBM can be applied directly.
stereo = cv.StereoSGBM_create(minDisparity=16, numDisparities=200, blockSize=7)
disparity = stereo.compute(img1, img2).astype(np.float32) / 16.0

plt.imshow(disparity)
plt.axis('off')
plt.title('Disparity Map')
plt.show()

# Convert disparity to metric depth using:
# depth = (focal_length x baseline) / disparity
# Filter out invalid disparity values (pixels SGBM could not confidently match)
mask_valid = disparity > disparity.min()
depth = np.zeros_like(disparity)
depth[mask_valid] = (f * baseline) / disparity[mask_valid]

plt.imshow(depth, cmap='plasma')
plt.axis('off')
plt.title('Depth Map (meters)')
plt.colorbar(label='depth (m)')
plt.show()

# bring each pixel into 3D space using camera parameters:
# X = (u - cx) * depth / f
# Y = (v - cy) * depth / f
# Z = depth
h, w = depth.shape
u_coords, v_coords = np.meshgrid(np.arange(w), np.arange(h))

X = (u_coords[mask_valid] - cx) * depth[mask_valid] / f
Y = (v_coords[mask_valid] - cy) * depth[mask_valid] / f
Z = depth[mask_valid]

points_3d = np.stack([X, Y, Z], axis=-1)

# Sample RGB color from the left image at each valid pixel position
colors = img1_color[mask_valid]

# Save point cloud as PLY file 
# Each point has real XYZ coordinates in meters and RGB color
def save_ply(filename, points, colors):
    with open(filename, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")

save_ply('kitti_pointcloud.ply', points_3d, colors)
print(f"Saved {len(points_3d)} points to kitti_pointcloud.ply")
