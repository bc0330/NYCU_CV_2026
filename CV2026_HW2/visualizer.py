import open3d as o3d
import numpy as np
import cv2

class Visualizer:
    @staticmethod
    def draw_epipolar_lines(img1, img2, pts1, pts2, F, num_lines=20, save_path=None, seed=0):
        """Draw points on each image and the corresponding epipolar lines on the other.
        Line in image 2 for point x in image 1: l' = F @ x.
        Line in image 1 for point x' in image 2: l  = F.T @ x'."""
        img1 = img1.copy()
        img2 = img2.copy()
        rng = np.random.default_rng(seed)
        if len(pts1) > num_lines:
            idx = rng.choice(len(pts1), num_lines, replace=False)
            pts1 = pts1[idx]
            pts2 = pts2[idx]

        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        def line_endpoints(line, w, h):
            a, b, c = line
            if abs(b) > 1e-6:
                return (0, int(round(-c / b))), (w - 1, int(round(-(a * (w - 1) + c) / b)))
            return (int(round(-c / a)), 0), (int(round(-c / a)), h - 1)

        for p1, p2 in zip(pts1, pts2):
            color = tuple(int(c) for c in rng.integers(0, 255, 3))
            l2 = F @ np.array([p1[0], p1[1], 1.0])
            p_a, p_b = line_endpoints(l2, w2, h2)
            cv2.line(img2, p_a, p_b, color, 1)
            cv2.circle(img2, (int(round(p2[0])), int(round(p2[1]))), 4, color, -1)
            cv2.circle(img1, (int(round(p1[0])), int(round(p1[1]))), 4, color, -1)

            l1 = F.T @ np.array([p2[0], p2[1], 1.0])
            p_a, p_b = line_endpoints(l1, w1, h1)
            cv2.line(img1, p_a, p_b, color, 1)

        # pad to same height for hstack
        h = max(h1, h2)
        if h1 != h:
            img1 = cv2.copyMakeBorder(img1, 0, h - h1, 0, 0, cv2.BORDER_CONSTANT)
        if h2 != h:
            img2 = cv2.copyMakeBorder(img2, 0, h - h2, 0, 0, cv2.BORDER_CONSTANT)
        combined = np.hstack([img1, img2])
        if save_path:
            cv2.imwrite(save_path, combined)
        return combined


    def clean_pointclouds(self, points_3d, colors=None):
        """
        statistical outlier removal to clean the pointclouds
        """
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_3d)
        
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(colors)
        
        # statistical outlier removal 
        pcd, index = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        
        # select inlier points
        inlier_pointclouds = pcd.select_by_index(index)
        
        return inlier_pointclouds
        
    def show_pointclouds(self, cloud):
        if isinstance(cloud, np.ndarray):
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(cloud)
        else:
            pcd = cloud
                    
        # visualization and render settings
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name='SfM Result', width=1024, height=768)
        
        # add coordinate axes for reference
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
        vis.add_geometry(pcd)
        vis.add_geometry(axes)
        
        opt = vis.get_render_option()
        opt.point_size = 5.0  
        opt.background_color = np.asarray([0.1, 0.1, 0.1]) 
        
        vis.run()
        vis.destroy_window()
    
    def save_pointclouds(self, cloud, filename = "SfM.ply"):
        if isinstance(cloud, np.ndarray):            
            pcd = o3d.geometry.PointCloud()            
            pcd.points = o3d.utility.Vector3dVector(cloud)        
        else:            
            pcd = cloud        
        o3d.io.write_point_cloud(filename, pcd)