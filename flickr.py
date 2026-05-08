import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv

# Load the stereo images
# Load color image separately to use for point cloud coloring
img1_color = cv.imread('assets/Flickr1024/L.png')
img1_color = cv.cvtColor(img1_color, cv.COLOR_BGR2RGB)
img1 = cv.cvtColor(img1_color, cv.COLOR_RGB2GRAY)
img2 = cv.imread('assets/Flickr1024/R.png', cv.IMREAD_GRAYSCALE)

plt.subplot(121)
plt.imshow(img1)
plt.axis('off')
plt.subplot(122)
plt.imshow(img2)
plt.axis('off')
plt.show()

# Use SIFT to extract keypoints and descriptors from the two images.
# Use a FLANN-based nearest neighbor search to filter good matches.
sift = cv.SIFT_create()

# Find the keypoints and descriptors with SIFT
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)

FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=50)
flann = cv.FlannBasedMatcher(index_params, search_params)
matches = flann.knnMatch(des1, des2, k=2)

pts1 = []
pts2 = []

for i, (m, n) in enumerate(matches):
    if m.distance < 0.8 * n.distance:
        pts2.append(kp2[m.trainIdx].pt)
        pts1.append(kp1[m.queryIdx].pt)

pts1 = np.int32(pts1)
pts2 = np.int32(pts2)

# Estimate the fundamental matrix
F, mask = cv.findFundamentalMat(pts1, pts2, cv.FM_LMEDS)

# Select only the inlier points
pts1 = pts1[mask.ravel() == 1]
pts2 = pts2[mask.ravel() == 1]

# Compute the epipolar lines in image 1 corresponding to points in image 2
lines1 = cv.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2, F)

# Compute the epipolar lines in image 2 corresponding to points in image 1
lines2 = cv.computeCorrespondEpilines(pts1.reshape(-1, 1, 2), 1, F)

# Helper function to draw the epipolar lines
def drawlines(img1, img2, lines, pts1, pts2):
    r, c = img1.shape
    img1 = cv.cvtColor(img1, cv.COLOR_GRAY2BGR)
    img2 = cv.cvtColor(img2, cv.COLOR_GRAY2BGR)
    for r, pt1, pt2 in zip(lines, pts1, pts2):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x0, y0 = map(int, [0, -r[2] / r[1]])
        x1, y1 = map(int, [c, -(r[2] + r[0] * c) / r[1]])
        img1 = cv.line(img1, (x0, y0), (x1, y1), color, 1)
        img1 = cv.circle(img1, tuple(pt1), 5, color, -1)
        img2 = cv.circle(img2, tuple(pt2), 5, color, -1)
    return img1, img2

# Draw epipolar lines corresponding to points in right image on left image
lines1 = lines1.reshape(-1, 3)
img5, img6 = drawlines(img1, img2, lines1, pts1, pts2)

# Draw epipolar lines corresponding to points in left image on right image
lines2 = lines2.reshape(-1, 3)
img3, img4 = drawlines(img2, img1, lines2, pts2, pts1)

plt.subplot(121)
plt.imshow(img5)
plt.axis('off')
plt.subplot(122)
plt.imshow(img3)
plt.axis('off')
plt.show()

# Compute a disparity map using OpenCV's stereo semi-global block matching StereoSGBM.
# Flickr1024 images are already vertically rectified so we can apply SGBM directly.
stereo = cv.StereoSGBM_create(minDisparity=16, numDisparities=200, blockSize=7)
disparity = stereo.compute(img1, img2).astype(np.float32) / 16.0

plt.imshow(disparity)
plt.axis('off')
plt.title('Disparity Map')
plt.show()

# Convert disparity map to 3D point cloud.
# Since we have no camera parameters, depth is in arbitrary units.
# Each pixel (u, v) with disparity d becomes a 3D point (u, v, d).
# Color is sampled from the original left image at each pixel position.

# Filter out invalid disparity values (pixels SGBM could not confidently match)
mask_valid = disparity > disparity.min()

h, w = disparity.shape
u_coords, v_coords = np.meshgrid(np.arange(w), np.arange(h))

# Stack pixel coordinates and disparity into 3D points
points_3d = np.stack([
    u_coords[mask_valid],   # X — horizontal position
    v_coords[mask_valid],   # Y — vertical position
    disparity[mask_valid]   # Z — disparity 
], axis=-1)

# Sample RGB color from the left image at each valid pixel position
colors = img1_color[mask_valid]

# Save point cloud as PLY file
# Each point has XYZ position and RGB color from the original image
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

save_ply('flickr_pointcloud.ply', points_3d, colors)
print(f"Saved {len(points_3d)} points to flickr_pointcloud.ply")
