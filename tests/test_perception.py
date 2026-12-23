"""Geometry, sampling and regression checks using recorded observations."""
import unittest
from pathlib import Path
import numpy as np

from geometry import (intrinsics, transform, camera_to_world, world_to_camera,
                      project, backproject, depth_to_cloud, wrist_pose, WORKSPACE_MIN)
from localization import segment_cube, estimate_centers
from sampling import random_sampling, voxel_downsampling, farthest_point_sampling, coverage_mm

DATA = Path(__file__).resolve().parents[1]/"data"


def cloud(xyz):
    xyz = np.asarray(xyz, dtype=float)
    return np.column_stack([xyz, np.tile([.8,.3,.1], (len(xyz),1))])


class GeometryTests(unittest.TestCase):
    def test_intrinsics(self):
        K = intrinsics(640,480,50)
        np.testing.assert_allclose(K, [[514.68166092,0,319.5],[0,514.68166092,239.5],[0,0,1]])
        with self.assertRaises(ValueError):
            intrinsics(640,480,0)

    def test_camera_axes(self):
        p = np.array([1.,2.,3.])
        R = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        cv = np.array([[1.,2.,3.]])
        world = camera_to_world(cv,p,R)
        np.testing.assert_allclose(world,[[3.,3.,0.]])
        np.testing.assert_allclose(world_to_camera(world,p,R),cv)

    def test_projection_roundtrip(self):
        K = intrinsics(640,480,50)
        pixels = np.array([[0.,0.],[639.,479.],[319.5,239.5]])
        depths = np.array([1.,2.,3.])
        np.testing.assert_allclose(project(backproject(pixels,depths,K),K),pixels,atol=1e-12)

    def test_bad_geometry(self):
        with self.assertRaises(ValueError):
            transform(np.zeros(3),np.diag([1.,1.,-1.]))
        with self.assertRaises(ValueError):
            backproject(np.array([[1,2]]),np.array([0]),np.eye(3))
        with self.assertRaises(ValueError):
            project(np.array([[1,2,-1]]),np.eye(3))

    def test_depth_and_color_filter(self):
        rgb = np.array([[[255,0,0],[0,255,0],[0,0,255],[0,0,0]]],dtype=np.uint8)
        depths = np.array([[1.,np.nan,0.,2.]])
        c,pix = depth_to_cloud(rgb,depths,np.array([[True,True,True,False]]),
                              np.eye(3),np.zeros(3),np.eye(3),crop=False)
        np.testing.assert_allclose(c,[[0,0,-1,1,0,0]])
        np.testing.assert_array_equal(pix,[[0,0]])


class LocalizationTests(unittest.TestCase):
    def test_top_estimator(self):
        x,y = np.meshgrid(np.linspace(.5,.55,10),np.linspace(-.025,.025,10))
        c = cloud(np.column_stack([x.ravel(),y.ravel(),np.full(x.size,.4)]))
        c = np.vstack([c,[[.5,0,.4,.1,.1,.1],[.5,0,.7,.8,.3,.1]]])
        cube,mask = segment_cube(c)
        self.assertEqual(mask.sum(),100)
        est,top = estimate_centers(cube)
        self.assertEqual(len(top),100)
        np.testing.assert_allclose(est["top_mean"],[.525,0,.375],atol=1e-12)
        np.testing.assert_allclose(est["top_median"],[.525,0,.375],atol=1e-12)

    def test_too_few_points(self):
        c = cloud([[.5,0,.4]]*29)
        with self.assertRaises(ValueError):
            segment_cube(c)
        with self.assertRaises(ValueError):
            estimate_centers(c)


class SamplingTests(unittest.TestCase):
    def test_random_is_repeatable(self):
        c = cloud(np.arange(60).reshape(-1,3))
        a = random_sampling(c,10)
        np.testing.assert_array_equal(a,random_sampling(c,10))
        self.assertEqual(len(np.unique(a,axis=0)),10)

    def test_voxel_centroid(self):
        c = cloud([[.01,.01,.01],[.03,.03,.03],[.12,0,0]])
        out = voxel_downsampling(c,.1,np.zeros(3))
        np.testing.assert_allclose(out[:,:3],[[.02,.02,.02],[.12,0,0]],atol=1e-8)

    def test_fps_unique_indices_with_duplicate_xyz(self):
        c = cloud([[0,0,0],[0,0,0],[1,0,0],[2,0,0]])
        c[:,3]=np.arange(4)/4
        a = farthest_point_sampling(c,4)
        self.assertEqual(len(np.unique(a,axis=0)),4)
        np.testing.assert_array_equal(a,farthest_point_sampling(c,4))

    def test_coverage(self):
        c = cloud([[0,0,0],[.01,0,0],[.02,0,0]])
        np.testing.assert_allclose(coverage_mm(c,c[[0,2]]),[0,10,0])

    def test_invalid_sampling(self):
        c=cloud([[0,0,0]])
        with self.assertRaises(ValueError):
            random_sampling(c,2)
        with self.assertRaises(ValueError):
            farthest_point_sampling(c,0)
        with self.assertRaises(ValueError):
            voxel_downsampling(c,0,np.zeros(3))


class RecordedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(DATA/"fixed_rgbd.npz",allow_pickle=False) as data:
            cls.K,cls.pos,cls.rot = (data[k] for k in ("K","position","rotation"))
            cls.truth=data["truth"]
            cls.clouds=[depth_to_cloud(data["rgb"][i],data["depth"][i],data["valid"][i],
                                      cls.K,cls.pos,cls.rot) for i in range(3)]

    def test_fixed_reconstruction_and_reprojection(self):
        for (c,pix),n in zip(self.clouds,(73164,72651,73164)):
            self.assertEqual(len(c),n)
            uv = project(world_to_camera(c[:,:3],self.pos,self.rot),self.K)
            self.assertLess(np.linalg.norm(uv-pix,axis=1).max(),.001)

    def test_fixed_localization_regression(self):
        for i,((c,_),n,m,b,t) in enumerate(zip(self.clouds,
                (977,864,991),(340,260,356),(3.022,1.820,17.952),(3.500,3.592,3.152))):
            cube,_ = segment_cube(c)
            centers,top = estimate_centers(cube)
            self.assertEqual(len(cube),n)
            self.assertEqual(len(top),m)
            for method,error in [("bbox",b),("top_mean",t)]:
                self.assertAlmostEqual(1000*np.linalg.norm(centers[method]-self.truth[i]),error,places=2)

    def test_sampling_fixture(self):
        c,_ = self.clouds[2]
        a = random_sampling(c,1024)
        b = farthest_point_sampling(c,1024)
        v = voxel_downsampling(c,.015,WORKSPACE_MIN)
        self.assertEqual((len(a),len(b),len(v)),(1024,1024,2838))
        self.assertLess(np.percentile(coverage_mm(c,b),95),np.percentile(coverage_mm(c,a),95))

    def test_wrist_transform_four_stages(self):
        with np.load(DATA/"wrist_rgbd.npz",allow_pickle=False) as d:
            self.assertEqual(len(d["stage_names"]),4)
            for i in range(4):
                T = wrist_pose(d["tcp_positions"][i],d["tcp_rotations"][i],d["T_tc"])
                np.testing.assert_allclose(T[:3,3],d["wrist_positions"][i],atol=1e-12)
                np.testing.assert_allclose(T[:3,:3],d["wrist_rotations"][i],atol=1e-12)
                self.assertAlmostEqual(1000*np.linalg.norm(T[:3,3]-d["tcp_positions"][i]),116.619,places=3)


if __name__=="__main__":
    unittest.main()
