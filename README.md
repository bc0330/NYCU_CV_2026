# NYCU Computer Vision 2026

## HW1
Zhang's Camera Calibration. First, we have to capture images with the checkerboard in it. By defining a coordinate system on the checkerboard, we can get the world coordinates of the corners of the checkerboard. 

By locating the corners on the image plane, we obtain pairs of world and image coordinates of corners. For each image, we can derive the Homography matrix using these pairs of coordinates. 

After that, with the Homographies of many views, we can compute the intrinsic matrix K via Cholesky Factorization. 

Eventually, with H and K, we can find the extrinsics R and T for each view. Then, we can plot the camera poses in 3D space.

