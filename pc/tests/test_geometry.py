import cv2
import numpy as np
import pytest

from eagleeye.geometry import (
    CalibrationError, house_to_unity, pixel_to_ground, ray_height_at, solve_pose,
    undistort_to_normalized, unity_quat_to_house_R, unity_to_house,
)

K = np.array([[600.0, 0, 640], [0, 600, 360], [0, 0, 1]])
D = np.array([0.05, -0.01, 0.002, 0.0])
CAM_C = np.array([0.0, 1.2, 0.0])


def look_pose(center, pitch_down_deg):
    """rvec, tvec of a camera at `center` (house frame, y up) looking toward +z, pitched down."""
    p = np.radians(pitch_down_deg)
    z = np.array([0, -np.sin(p), np.cos(p)])          # camera forward
    y = -(np.array([0, 1.0, 0]) - z[1] * z)            # camera down, orthogonal to forward
    y /= np.linalg.norm(y)
    x = np.cross(y, z)                                 # camera right (x × y = z)
    R = np.vstack([x, y, z])
    return cv2.Rodrigues(R)[0].ravel(), -R @ center


RVEC, TVEC = look_pose(CAM_C, 30)


def project(pts):
    out, _ = cv2.fisheye.projectPoints(np.asarray(pts, float).reshape(-1, 1, 3), RVEC, TVEC, K, D)
    return out.reshape(-1, 2)


def camera_center(rvec, tvec):
    R = cv2.Rodrigues(np.asarray(rvec, float))[0]
    return -R.T @ np.asarray(tvec, float).ravel()


def qrot(q, v):
    """Rotate v by unit quaternion q=(x,y,z,w) via Hamilton product q v q*."""
    x, y, z, w = q
    def mul(a, b):
        ax, ay, az, aw = a; bx, by, bz, bw = b
        return np.array([aw*bx + ax*bw + ay*bz - az*by, aw*by - ax*bz + ay*bw + az*bx,
                         aw*bz + ax*by - ay*bx + az*bw, aw*bw - ax*bx - ay*by - az*bz])
    return mul(mul(q, [*v, 0]), [-x, -y, -z, w])[:3]


def test_unity_roundtrip():
    p = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
    assert np.allclose(house_to_unity(unity_to_house(p)), p)
    assert np.allclose(unity_to_house([1, 2, 3]), [1, 2, -3])


def test_quat_matches_mirrored_rotation():
    rng = np.random.default_rng(0)
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    v = rng.normal(size=3)
    R = unity_quat_to_house_R(q)
    assert np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R @ unity_to_house(v), unity_to_house(qrot(q, v)))


def test_quat_unity_yaw_right():
    # Unity +90° yaw turns forward (+z) to the right (+x); in house frame forward is -z.
    s = np.sqrt(0.5)
    R = unity_quat_to_house_R([0, s, 0, s])
    assert np.allclose(R @ [0, 0, -1], [1, 0, 0])


def test_undistort_roundtrip():
    n = np.array([[0.1, -0.2], [0.5, 0.3]])
    px = cv2.fisheye.distortPoints(n.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    assert np.allclose(undistort_to_normalized(px, K, D), n, atol=1e-6)


def spread_points():
    ground = [[-1.5, 0, 1.5], [1.5, 0, 1.5], [-1.5, 0, 5], [1.5, 0, 5]]
    heads = [[-1, 1.6, 2.5], [1, 1.6, 2.5], [-1.2, 1.6, 4.5], [1.2, 1.6, 4.5]]
    return np.array(ground + heads, float)


def test_solve_pose_recovers_camera():
    world = spread_points()
    px = project(world) + np.random.default_rng(1).normal(scale=0.5, size=(len(world), 2))
    res = solve_pose(world, px, K, D)
    assert np.linalg.norm(camera_center(res.rvec, res.tvec) - CAM_C) < 0.02
    assert res.reproj_px < 1.0
    assert len(res.inliers) == len(world)


def test_solve_pose_rejects_few_points():
    world = spread_points()[:5]
    with pytest.raises(CalibrationError, match="at least 6"):
        solve_pose(world, project(world), K, D)


def test_solve_pose_rejects_collinear():
    world = np.array([[x, 0, 3.0] for x in np.linspace(-1.5, 1.5, 8)])
    with pytest.raises(CalibrationError, match="spread"):
        solve_pose(world, project(world), K, D)


def test_pixel_to_ground_roundtrip():
    g = np.array([0.5, 0.0, 3.0])
    got = pixel_to_ground(project([g])[0], K, D, RVEC, TVEC, floor_y=0.0)
    assert got is not None and np.linalg.norm(got - g) < 1e-3


def test_pixel_above_horizon_returns_none():
    # Top edge of a camera pitched 30° down with ~34° half-FOV vertical looks above the horizon.
    assert pixel_to_ground(np.array([640.0, 0.0]), K, D, RVEC, TVEC, floor_y=0.0) is None


def test_ray_height_at_recovers_head_height():
    head = np.array([0.4, 1.65, 3.0])
    px = project([head])[0]
    assert ray_height_at(px, K, D, RVEC, TVEC, (0.4, 3.0)) == pytest.approx(1.65, abs=1e-3)


def test_ray_height_at_behind_camera_is_none():
    px = project([[0.0, 0.5, 3.0]])[0]
    assert ray_height_at(px, K, D, RVEC, TVEC, (0.0, -3.0)) is None


# Wide doorbell-like lens: portrait 1536x2048, f=780; image corners are beyond 90° off-axis.
KW = np.array([[780.0, 0, 768], [0, 780, 1024], [0, 0, 1]])
DW = np.array([0.05, -0.01, 0.002, 0.0])
RVEC_W, TVEC_W = look_pose(CAM_C, 10)


def test_pixel_past_lens_fov_returns_none():
    # Undistorting a pixel past the lens model's valid angle returns garbage that can "hit the floor".
    for px in ([0.0, 0.0], [0.0, 2016.0], [1504.0, 2016.0]):
        assert pixel_to_ground(np.array(px), KW, DW, RVEC_W, TVEC_W, floor_y=0.0) is None, px


def test_far_hit_near_horizon_returns_none():
    g = np.array([0.0, 0.0, 40.0])  # a real floor point, but 40 m away: just below the horizon
    px, _ = cv2.fisheye.projectPoints(g.reshape(1, 1, 3), RVEC_W, TVEC_W, KW, DW)
    assert pixel_to_ground(px.ravel(), KW, DW, RVEC_W, TVEC_W, floor_y=0.0) is None


def test_wide_lens_floor_point_near_bottom_edge_recovered():
    g = np.array([1.0, 0.0, 0.4])
    px, _ = cv2.fisheye.projectPoints(g.reshape(1, 1, 3), RVEC_W, TVEC_W, KW, DW)
    got = pixel_to_ground(px.ravel(), KW, DW, RVEC_W, TVEC_W, floor_y=0.0)
    assert got is not None and np.linalg.norm(got - g) < 1e-3


def wide_spots(noise_px, seed):
    """7 stand-still spots spread across a wide doorbell view: head (1.6 m) + ankle (0 m) pairs."""
    xz = [(-2.5, 1.0), (2.5, 1.0), (-1.5, 2.5), (1.5, 2.5), (0.0, 1.5), (-3.0, 4.0), (3.0, 4.0)]
    world = np.array([[x, y, z] for x, z in xz for y in (1.6, 0.0)])
    px, _ = cv2.fisheye.projectPoints(world.reshape(-1, 1, 3), RVEC_W, TVEC_W, KW, DW)
    noise = np.random.default_rng(seed).normal(scale=noise_px, size=(len(world), 2))
    return world, px.reshape(-1, 2) + np.clip(noise, -2.5 * noise_px, 2.5 * noise_px)  # keypoint noise, no outliers


def test_solve_pose_keeps_noisy_edge_points():
    for seed in range(20):
        world, px = wide_spots(noise_px=2.0, seed=seed)
        res = solve_pose(world, px, KW, DW)
        assert len(res.inliers) == len(world), (seed, len(res.inliers))


def test_solve_pose_still_rejects_gross_outlier():
    world, px = wide_spots(noise_px=1.0, seed=0)
    px[4] += [120, -80]  # a mis-detected head
    res = solve_pose(world, px, KW, DW)
    assert 4 not in res.inliers and len(res.inliers) == len(world) - 1


def test_floor_cov_is_long_along_the_line_of_sight():
    from eagleeye.geometry import contact_cov, floor_cov
    from eagleeye.placement_sim import sim_calib
    c = sim_calib()
    assert np.allclose(floor_cov(c, np.array([0.0, 0.0, 3.0]), 0.5, 0.03), np.diag([0.03**2, 0.5**2]), atol=1e-9)
    near, far = (np.sqrt(contact_cov(c, np.array([0.0, 0.0, z]))[1, 1]) for z in (2.0, 4.0))
    assert near < 0.06 and near < far < 0.2  # grazing rays give a worse distance
