import os
import shutil
import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import Delaunay


def _check_visible(M, P1, P2, P3):
    tri_normal = np.cross(P2 - P1, P3 - P2)
    cam_dir = M[2, :3]
    return np.dot(cam_dir, tri_normal) < 0


def obj_main(P, p_img2, M, tex_name, im_index, output_dir, name=None):
    img = cv2.imread(tex_name)
    if img is None:
        raise FileNotFoundError(f"could not read texture image: {tex_name}")
    H, W = img.shape[:2]

    stem = name if name is not None else f'model{im_index}'

    # 2D Delaunay on the image points
    tri = Delaunay(p_img2[:, :2]).simplices  # (n_tri, 3), 0-indexed

    # mesh triangulation figure
    fig = plt.figure(4 + im_index)
    ax = fig.add_subplot(111, projection='3d')
    verts = P[tri]  # (n_tri, 3, 3)
    coll = Poly3DCollection(verts, edgecolor='k', linewidth=0.3, alpha=0.6)
    ax.add_collection3d(coll)
    ax.auto_scale_xyz(P[:, 0], P[:, 1], P[:, 2])
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    fig.savefig(os.path.join(output_dir, f'mesh_triangulation_{stem}.png'), dpi=150)
    plt.close(fig)

    obj_path = os.path.join(output_dir, f'{stem}.obj')
    mtl_path = os.path.join(output_dir, f'{stem}.mtl')

    # write .obj
    with open(obj_path, 'w') as fid:
        fid.write('# obj file\n')
        fid.write(f'mtllib {stem}.mtl\n\n')
        fid.write('usemtl Texture\n')

        for x, y, z in P:
            fid.write(f'v {x:f} {y:f} {z:f}\n')
        fid.write('\n\n\n')

        for u, v in p_img2[:, :2]:
            fid.write(f'vt {u / W:f} {1 - v / H:f}\n')
        fid.write('\n\n\n')

        for i0, i1, i2 in tri:  # 0-indexed
            visible = _check_visible(M, P[i0], P[i1], P[i2])
            # OBJ uses 1-indexed vertex/UV indices
            a, b, c = i0 + 1, i1 + 1, i2 + 1
            if visible:
                fid.write(f'f {a}/{a} {b}/{b} {c}/{c}\n')
            else:
                fid.write(f'f {b}/{b} {a}/{a} {c}/{c}\n')

    # copy texture next to the .mtl so MeshLab/Blender find it via basename
    tex_basename = os.path.basename(tex_name)
    tex_dst = os.path.join(output_dir, tex_basename)
    if os.path.abspath(tex_name) != os.path.abspath(tex_dst):
        shutil.copyfile(tex_name, tex_dst)

    # write .mtl
    with open(mtl_path, 'w') as fid_mtl:
        fid_mtl.write('# MTL file\n')
        fid_mtl.write('newmtl Texture\n')
        fid_mtl.write('Ka 1 1 1\nKd 1 1 1\nKs 1 1 1\n')
        fid_mtl.write(f'map_Kd {tex_basename}\n')

    print(f"wrote {obj_path}")
    print(f"wrote {mtl_path}")
