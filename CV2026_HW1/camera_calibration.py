import numpy as np
import cv2
import glob
import matplotlib.pyplot as plt
import camera_calibration_show_extrinsics as show
from PIL import Image
import os

os.makedirs('output', exist_ok=True)
# prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
# (8,6) is for the given testing images.
# If you use the another data (e.g. pictures you take by your smartphone), 
# you need to set the corresponding numbers.
corner_x = 7
corner_y = 7
objp = np.zeros((corner_x*corner_y,3), np.float32)
objp[:,:2] = np.mgrid[0:corner_x, 0:corner_y].T.reshape(-1,2)

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d points in real world space
imgpoints = [] # 2d points in image plane.

# Make a list of calibration images
images = glob.glob('data/*.jpg')

# Step through the list and search for chessboard corners
print('Start finding chessboard corners...')
for idx, fname in enumerate(images):
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    base = os.path.splitext(os.path.basename(fname))[0]
    plt.figure()
    plt.imshow(gray, cmap='gray')
    plt.savefig(f'output/{base}_gray.png')
    plt.close()

    #Find the chessboard corners
    print('find the chessboard corners of',fname)
    ret, corners = cv2.findChessboardCorners(gray, (corner_x,corner_y), None)

    # If found, add object points, image points
    if ret == True:
        objpoints.append(objp)
        imgpoints.append(corners)

        # Draw and display the corners
        cv2.drawChessboardCorners(img, (corner_x,corner_y), corners, ret)
        plt.figure()
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.savefig(f'output/{base}_corners.png')
        plt.close()


#######################################################################################################
#                                Homework 1 Camera Calibration                                        #
#               You need to implement camera calibration(02-camera p.76-80) here.                     #
#   DO NOT use the function directly, you need to write your own calibration function from scratch.   #
#                                          H I N T                                                    #
#                        1.Use the points in each images to find Hi                                   #
#                        2.Use Hi to find out the intrinsic matrix K                                  #
#                        3.Find out the extrensics matrix of each images.                             #
#######################################################################################################
print('Camera calibration...')
img_size = img[0].shape
# You need to comment these functions and write your calibration function from scratch.
# Notice that rvecs is rotation vector, not the rotation matrix, and tvecs is translation vector.
# In practice, you'll derive extrinsics matrixes directly. The shape must be [pts_num,3,4], and use them to plot.
# ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_size,None,None)
# Vr = np.array(rvecs)
# Tr = np.array(tvecs)
# extrinsics = np.concatenate((Vr, Tr), axis=1).reshape(-1,6)


def calculate_homography(objpoints, imgpoints):
    objpoints = np.asarray(objpoints)
    imgpoints = np.asarray(imgpoints)
    
    # Construct the A matrix for homography estimation
    num_points = len(objpoints)
    A = np.zeros((2 * num_points, 9))
    
    for i in range(num_points):
        x, y = objpoints[i][:2]
        u, v = imgpoints[i][0]
        
        A[2 * i] = [-x, -y, -1, 0, 0, 0, x * u, y * u, u]
        A[2 * i + 1] = [0, 0, 0, -x, -y, -1, x * v, y * v, v]
        
    # Perform SVD to find the homography matrix
    U, S, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    H = H / H[2, 2]  # Normalize the homography matrix
    return H

def get_vij(H, i, j):
    i -= 1
    j -= 1
    return np.array([H[0, i] * H[0, j],
                     H[0, i] * H[1, j] + H[1, i] * H[0, j],
                     H[1, i] * H[1, j],
                     H[2, i] * H[0, j] + H[0, i] * H[2, j],
                     H[2, i] * H[1, j] + H[1, i] * H[2, j],
                     H[2, i] * H[2, j]])

def calculate_intrinsic_matrix(homographies):
    # Build the V matrix to solve Vb = 0
    V = []
    for H in homographies:
        v12 = get_vij(H, 1, 2)
        v11 = get_vij(H, 1, 1)
        v22 = get_vij(H, 2, 2)
        V.append(v12)
        V.append(v11 - v22)
    V = np.array(V) 
    
    # Solve for b using SVD
    U, S, Vt = np.linalg.svd(V)
    b = Vt[-1]
    
    # Reconstruct the symmetric matrix B
    B = np.array([[b[0], b[1], b[3]],
                  [b[1], b[2], b[4]],
                  [b[3], b[4], b[5]]])
    if B[0, 0] < 0:
        B = -B       # Ensure positive definiteness
    
    # Extract K using Cholesky Factorization
    L = np.linalg.cholesky(B)
    K = np.linalg.inv(L.T)
    K = K / K[2, 2]  # Normalize K
    
    return K

def calculate_extrinsics(H, K):
    K_inv = np.linalg.inv(K)
    h1 = H[:, 0]
    h2 = H[:, 1]
    h3 = H[:, 2]
    
    v1 = K_inv @ h1
    v2 = K_inv @ h2
    v3 = K_inv @ h3
    
    lambda_ = 1.0 / np.linalg.norm(v1)
    r1 = lambda_ * v1
    r2 = lambda_ * v2
    t = lambda_ * v3
    
    if t[2] < 0:
        r1 = -r1
        r2 = -r2
        t = -t
    
    r3 = np.cross(r1, r2)
    
    Q = np.column_stack((r1, r2, r3))
    U, S, Vt = np.linalg.svd(Q)
    R = U @ Vt
    
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    
    t = t.reshape(3, 1)
    
    return np.concatenate((R, t), axis=1)

def caliberate_camera(objpoints, imgpoints):
    homographies = []
    for objp, imgp in zip(objpoints, imgpoints):
        H = calculate_homography(objp, imgp)
        homographies.append(H)
    
    K = calculate_intrinsic_matrix(homographies)
    
    extrinsics = []
    for H in homographies:
        extrinsic = calculate_extrinsics(H, K)
        extrinsics.append(extrinsic)
    
    return K, np.array(extrinsics)

mtx, extrinsics = caliberate_camera(objpoints, imgpoints)


# show the camera extrinsics
print('Show the camera extrinsics')
# plot setting
# You can modify it for better visualization
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')
# camera setting
camera_matrix = mtx
cam_width = 0.064/0.1
cam_height = 0.032/0.1
scale_focal = 1600
# chess board setting
board_width = 8
board_height = 6
square_size = 1
# display
# True -> fix board, moving cameras
# False -> fix camera, moving boards
min_values, max_values = show.draw_camera_boards(ax, camera_matrix, cam_width, cam_height,
                                                scale_focal, extrinsics, board_width,
                                                board_height, square_size, True)

X_min = min_values[0]
X_max = max_values[0]
Y_min = min_values[1]
Y_max = max_values[1]
Z_min = min_values[2]
Z_max = max_values[2]
max_range = np.array([X_max-X_min, Y_max-Y_min, Z_max-Z_min]).max() / 2.0

mid_x = (X_max+X_min) * 0.5
mid_y = (Y_max+Y_min) * 0.5
mid_z = (Z_max+Z_min) * 0.5
ax.set_xlim(mid_x - max_range, mid_x + max_range)
ax.set_ylim(mid_y - max_range, 0)
ax.set_zlim(mid_z - max_range, mid_z + max_range)

ax.set_xlabel('x')
ax.set_ylabel('z')
ax.set_zlabel('-y')
ax.set_title('Extrinsic Parameters Visualization')
plt.savefig('output/extrinsics.png')
plt.close()

#animation for rotating plot
"""
for angle in range(0, 360):
    ax.view_init(30, angle)
    plt.draw()
    plt.pause(.001)
"""
