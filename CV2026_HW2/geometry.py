import cv2
import numpy as np


class SfMGeometry:
    def __init__(self, K1, K2=None):
        self.K1 = K1
        self.K2 = K2 if K2 is not None else K1

    # ------------------------------------------------------------------
    # Step 2: F via normalized 8-point + RANSAC
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_points(pts):
        # Hartley normalization: centroid -> origin, mean dist -> sqrt(2)
        centroid = pts.mean(axis=0)
        shifted = pts - centroid
        mean_dist = np.sqrt((shifted ** 2).sum(axis=1)).mean()
        scale = np.sqrt(2) / mean_dist if mean_dist > 1e-12 else 1.0
        T = np.array([[scale, 0, -scale * centroid[0]],
                      [0, scale, -scale * centroid[1]],
                      [0, 0, 1]])
        pts_h = np.hstack([pts, np.ones((len(pts), 1))])
        pts_norm = (T @ pts_h.T).T
        return pts_norm, T

    def compute_F_normalized_8pt(self, pts1, pts2):
        p1n, T1 = self._normalize_points(pts1)
        p2n, T2 = self._normalize_points(pts2)
        x1, y1 = p1n[:, 0], p1n[:, 1]
        x2, y2 = p2n[:, 0], p2n[:, 1]
        A = np.column_stack([x2 * x1, x2 * y1, x2,
                             y2 * x1, y2 * y1, y2,
                             x1, y1, np.ones_like(x1)])
        _, _, Vt = np.linalg.svd(A)
        F = Vt[-1].reshape(3, 3)
        # rank-2 enforcement
        U, S, Vt2 = np.linalg.svd(F)
        S[2] = 0
        F = U @ np.diag(S) @ Vt2
        # denormalize
        F = T2.T @ F @ T1
        return F / F[2, 2] if abs(F[2, 2]) > 1e-12 else F

    @staticmethod
    def _sampson_distance(F, pts1, pts2):
        N = len(pts1)
        p1h = np.hstack([pts1, np.ones((N, 1))])
        p2h = np.hstack([pts2, np.ones((N, 1))])
        Fp1 = (F @ p1h.T).T
        Ftp2 = (F.T @ p2h.T).T
        num = np.sum(p2h * Fp1, axis=1) ** 2
        denom = Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2
        return num / np.maximum(denom, 1e-12)

    def compute_F_ransac(self, pts1, pts2, threshold=1.0, iters=2000, seed=42):
        rng = np.random.default_rng(seed)
        N = len(pts1)
        best_inliers = np.zeros(N, dtype=bool)
        best_count = 0
        for _ in range(iters):
            idx = rng.choice(N, 8, replace=False)
            try:
                F_cand = self.compute_F_normalized_8pt(pts1[idx], pts2[idx])
            except np.linalg.LinAlgError:
                continue
            d = self._sampson_distance(F_cand, pts1, pts2)
            inliers = d < threshold ** 2
            count = int(inliers.sum())
            if count > best_count:
                best_count = count
                best_inliers = inliers
        # refit on the full inlier set
        F = self.compute_F_normalized_8pt(pts1[best_inliers], pts2[best_inliers])
        return F, best_inliers

    # ------------------------------------------------------------------
    # Step 4: 4 candidate (R, t) from E (per spec hint)
    # ------------------------------------------------------------------
    @staticmethod
    def decompose_E(E):
        # enforce two equal singular values and a zero third (spec hint)
        U, S, Vt = np.linalg.svd(E)
        m = (S[0] + S[1]) / 2
        E = U @ np.diag([m, m, 0]) @ Vt
        U, _, Vt = np.linalg.svd(E)
        # ensure proper rotations (det = +1) by flipping sign columns
        if np.linalg.det(U) < 0:
            U[:, -1] *= -1
        if np.linalg.det(Vt) < 0:
            Vt[-1, :] *= -1
        W = np.array([[0, -1, 0],
                      [1,  0, 0],
                      [0,  0, 1]])
        R1 = U @ W @ Vt
        R2 = U @ W.T @ Vt
        t = U[:, 2:3]
        return [(R1, t), (R1, -t), (R2, t), (R2, -t)]

    # ------------------------------------------------------------------
    # Step 5: cheirality test to pick the right (R, t)
    # ------------------------------------------------------------------
    def _count_in_front(self, R, t, pts1, pts2):
        P1 = self.K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = self.K2 @ np.hstack([R, t])
        pts4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
        pts3d = pts4d[:3] / pts4d[3]
        z1 = pts3d[2]
        z2 = (R @ pts3d + t)[2]
        return int(np.sum((z1 > 0) & (z2 > 0)))

    def estimate_pose(self, pts1, pts2):
        # Step 2: F via normalized 8-point + RANSAC
        F, inliers = self.compute_F_ransac(pts1, pts2, threshold=1.0)

        # Essential matrix from F and intrinsics
        E = self.K2.T @ F @ self.K1

        # Step 4 + 5: decompose E into 4 candidates, pick the one with the
        # most points triangulated in front of *both* cameras.
        in1 = pts1[inliers]
        in2 = pts2[inliers]
        candidates = self.decompose_E(E)
        best = None
        best_count = -1
        for R, t in candidates:
            count = self._count_in_front(R, t, in1, in2)
            if count > best_count:
                best_count = count
                best = (R, t)
        R, t = best

        mask = inliers.astype(np.uint8).reshape(-1, 1)
        return R, t, mask, F

    # ------------------------------------------------------------------
    # Step 6: triangulation (unchanged)
    # ------------------------------------------------------------------
    def triangulate_points(self, pts1, pts2, R, t, mask):
        pts1_inliers = pts1[mask.ravel() == 1]
        pts2_inliers = pts2[mask.ravel() == 1]
        cord1 = self.K1 @ np.hstack((np.eye(3), np.zeros((3, 1))))
        cord2 = self.K2 @ np.hstack((R, t))
        pts4d_hom = cv2.triangulatePoints(cord1, cord2, pts1_inliers.T, pts2_inliers.T)
        points_3d = pts4d_hom[:3] / pts4d_hom[3]
        return points_3d.T
