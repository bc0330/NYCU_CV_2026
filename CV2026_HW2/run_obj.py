import argparse
import os
import numpy as np
import scipy.io as sio
from obj_main import obj_main


def parse_args():
    parser = argparse.ArgumentParser(description='build .obj mesh from SfM .mat')
    parser.add_argument('--mode', choices=['statue', 'mesona'], default='mesona',
                        help='which .mat to load (default: mesona)')
    parser.add_argument('--output-dir', default='output')
    return parser.parse_args()


def _scalar(x):
    a = np.asarray(x).squeeze()
    return a.item() if a.shape == () else a


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    mat_path = os.path.join(args.output_dir, f'{args.mode}_sfm_data.mat')
    data = sio.loadmat(mat_path)

    P = np.asarray(data['P'], dtype=np.float64)
    p_img2 = np.asarray(data['p_img2'], dtype=np.float64)
    M = np.asarray(data['M'], dtype=np.float64)
    tex_name = str(_scalar(data['tex_name']))
    im_index = int(_scalar(data['im_index']))

    obj_main(P, p_img2, M, tex_name, im_index, args.output_dir, name=f'model_{args.mode}')


if __name__ == '__main__':
    main()
