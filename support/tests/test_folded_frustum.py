"""Geometry checks for connected three-facet perspective grids."""
import importlib
import unittest
from types import SimpleNamespace
import torch

fold = importlib.import_module('4k4World.representations.frustumgs.folded')
geo = importlib.import_module('4k4World.representations.frustumgs.voxel_geometry')
fg = importlib.import_module('4k4World.representations.frustumgs.frustumgs')
Sampler = importlib.import_module('4k4World.pipeline.frustum.observations').DepthPointVoxelFeatureSampler


class FoldedTest(unittest.TestCase):
    def test_roundtrip_and_entire_seams(self):
        for cx in [480., 423.]:
            k = torch.tensor([800., 760., 960.+cx, 244.],dtype=torch.float64)
            col = torch.tensor([12., 350., 955., 1100., 1750., 2000., 2350., 2850.],dtype=k.dtype)
            row = torch.linspace(0,511,len(col),dtype=k.dtype)
            depth = torch.linspace(1,50,len(col),dtype=k.dtype)
            xyz = fold.unproject(depth,row,col,k,960)
            d,v,u,valid = fold.project(xyz,k,960)
            self.assertTrue(bool(valid.all()))
            for a,b in [(d,depth),(v,row),(u,col)]: torch.testing.assert_close(a,b)
            for seam in [960.,1920.]:
                cols = torch.full_like(row,seam)
                a = fold.unproject(depth,row,cols-1e-7,k,960)
                b = fold.unproject(depth,row,cols+1e-7,k,960)
                torch.testing.assert_close(a,b,atol=2e-8,rtol=1e-8)
            mid = torch.full_like(row,1400)
            xyz = fold.unproject(depth,row,mid,k,960)
            expected = torch.stack([(mid-k[2])/k[0]*depth,(row-k[3])/k[1]*depth,depth],-1)
            torch.testing.assert_close(xyz,expected)

    def test_voxelization_and_offsets_use_local_depth(self):
        k = torch.tensor([700.,680.,1400.,250.])
        args = SimpleNamespace(plane_w=2880,plane_h=512,num_plane=402,folded_frustum=True,
            near_scale=1.,far_scale=75.,first_level_scale=10.,first_level_num_plane=384,
            delta_M=0.,plane_sampling_mode='hybrid_uniform_disparity')
        depths=geo.build_planes_depth(args,'cpu',k)
        coords=torch.tensor([[30,100,200],[120,200,1500],[220,350,2700]],dtype=torch.int32)
        xyz=fold.unproject(depths[coords[:,0].long()],coords[:,1],coords[:,2],k,960)
        nk=torch.eye(3);nk[0,0]=k[0]/2880;nk[1,1]=k[1]/512;nk[0,2]=k[2]/2880;nk[1,2]=k[3]/512
        got,valid=geo.points_to_voxels(xyz,nk,depths,args)
        self.assertTrue(bool(valid.all()));torch.testing.assert_close(got,coords)
        offsets=Sampler._point_offsets_inside_voxels(xyz,coords,k,args)
        torch.testing.assert_close(offsets,torch.zeros_like(offsets),atol=3e-4,rtol=0)
        torch.testing.assert_close(geo.voxel_coords_to_xyz(coords,nk,args,'cpu',k),xyz)

    def test_covariance_rotates_with_side_facet(self):
        m=fg.FGModel(plane_h=512,plane_w=2880,num_plane=402,first_level_num_plane=384,delta_M=0.)
        m.planes_depth=m.planes_depth.cpu()
        m.configure_scale_reference(plane_h=512,plane_w=960,pad_left=960)
        m.folded_frustum=True
        k=torch.tensor([800.,760.,1440.,256.]);m.set_scene_plane_geometry(k)
        features=torch.zeros(3,56);features[:,49:52]=torch.tensor([.01,.02,.03]).log();features[:,52:56]=torch.tensor([.8,.2,.1,.3])
        coords=torch.tensor([[30.,100.,400.],[30.,100.,1360.],[30.,100.,2320.]])
        m.load_planes2gs(features,coords,sh_degree=3,scales_are_ndc=True)
        covariance=m._covariance6_to_matrix(m._covariance_precomp)
        *_,angles,centers=fold.facet_parameters(k,960)
        for i in [0,2]:
            r=fold.rotation(angles[i]);torch.testing.assert_close(covariance[i],r@covariance[1]@r.T)
        self.assertTrue(bool((torch.linalg.eigvalsh(covariance)>0).all()))

if __name__=='__main__': unittest.main()
