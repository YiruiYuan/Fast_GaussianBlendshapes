
import torch
from torch import nn
import torch.nn.functional as F

import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation

import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from utils.general_utils import strip_symmetric, build_scaling_rotation

from .rot import matrix_to_quaternion, quaternion_raw_multiply
from diff_gaussian_rasterization import RotSH3_C3

from .adamacc import AdamAcc

from enum import Enum

only_SH0 = False

class DummyObj:
    def __init__(self):
        pass

class View(Enum):
    GROUND_TRUTH = 1
    COLOR_OVERLAY = 2
    SHAPE_OVERLAY = 4
    SHAPE = 8
    LANDMARKS = 16
    HEATMAP = 32
    DEPTH = 64
    MASK = 128

class BoundingCylinder:
    def __init__(self, center, R, half_H):
        self.center = center
        self.R = R
        self.half_H = half_H
        if isinstance(center, list):
            self.center = torch.tensor(center).float().cuda()
        if isinstance(center, np.ndarray):
            self.center = torch.from_numpy(center).cuda()

    def compute_loss(self, pos):
        dist = (pos - self.center)
        #dist_xy = (dist[...,:2] * dist[...,:2]).sum(-1)
        dist_xy = dist[...,0] * dist[...,0] + dist[...,2] * dist[...,2]
        dist_xy = torch.sqrt(dist_xy + 1e-8)
        dist_xy = torch.clip(dist_xy - self.R, 0.)
        #dist_z = torch.abs(dist[...,2])
        dist_z = torch.abs(dist[...,1])
        dist_z = torch.clip(dist_z - self.half_H, 0.)
        L2 = dist_xy * dist_xy + dist_z * dist_z
        return L2

    def hard_constraint(self, pos):
        dist = (pos - self.center)
        #dist_xy = (dist[...,:2] * dist[...,:2]).sum(-1)
        dist_xy = dist[...,0] * dist[...,0] + dist[...,2] * dist[...,2]
        dist_xy = torch.sqrt(dist_xy + 1e-8)
        k_xy = torch.clip(self.R / dist_xy, 0., 1.)
        #dist_z = torch.abs(dist[...,2])
        dist_z = torch.abs(dist[...,1])
        k_z = torch.clip(self.half_H / dist_z, 0., 1.)
        # pos2 = self.center + torch.cat([
        #     dist[...,:2] * k_xy,
        #     dist[...,2:3] * k_z
        # ],dim=-1)
        pos2 = self.center + torch.cat([
            dist[...,0:1] * k_xy[...,None],
            dist[...,1:2] * k_z[...,None],
            dist[...,2:3] * k_xy[...,None]
        ],dim=-1)
        pos.data = pos2.detach()

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree : int, model_type: int):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.color_grad_accum = torch.empty(0)
        self.opacity_grad_accum = torch.empty(0)
        self.scaling_grad_accum = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        # model_type=0 upper teeth, move with back head anchor
        # model_type=1 lower teeth, move with jaw
        self.model_type = model_type

        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )

    def restore(self, model_args, training_args):
        (self.active_sh_degree,
         self._xyz,
         self._features_dc,
         self._features_rest,
         self._scaling,
         self._rotation,
         self._opacity,
         self.max_radii2D,
         xyz_gradient_accum,
         denom,
         opt_dict,
         self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        # if self.optimizer is not None: # for test case ?
        #    self.optimizer.load_state_dict(opt_dict)

    def sample_possion_points(self,v,f,N):
        import point_cloud_utils as pcu
        f_i, bc = pcu.sample_mesh_poisson_disk(v,f,N)
        print('expect point number %d, get %d' % (N, bc.shape[0]))
        return f_i, bc

    ########################

    def prepare_xyz(self, params, args):

        pos_before = self._xyz
        if self.model_type == 0:
            ###### Move with anchors on the back of the head
            ## transfer position
            frameR = params.frameR.to(args.data_device).repeat(pos_before.shape[0],1,1)
            framet = params.framet.to(args.data_device)
            frameNR = params.frameNR.to(args.data_device).repeat(pos_before.shape[0],1,1)
            pos_after = torch.bmm(frameR, pos_before.unsqueeze(-1)).squeeze(-1) + framet[...,0]
            self.processed_xyz = pos_after
            ## rotate gaussians
            rotation = self.rotation_activation(self._rotation)
            rot_q = matrix_to_quaternion(frameNR)
            rot_q = quaternion_raw_multiply(rot_q, rotation)
            self.processed_rotation = rot_q
            ## rotate SH
            features_dc = self._features_dc
            features_rest = self._features_rest
            _features = torch.cat((features_dc, features_rest), dim=1)  # BxLx3
            self.processed_features = RotSH3_C3(frameNR, _features)

        elif self.model_type == 1:
            ###### Move with jaw
            ## transfer position
            rjawTrans = params.rjawTrans.to(args.data_device).repeat(pos_before.shape[0],1,1)
            rjawTransN = params.rjawTransN.to(args.data_device).repeat(pos_before.shape[0],1,1)
            pos_after = torch.bmm(rjawTrans[:,:3,:3], pos_before.unsqueeze(-1)).squeeze(-1) + rjawTrans[:,:3,3]
            self.processed_xyz = pos_after
            ## rotate gaussians
            rotation = self.rotation_activation(self._rotation)
            rot_q = matrix_to_quaternion(rjawTransN)
            rot_q = quaternion_raw_multiply(rot_q, rotation)
            self.processed_rotation = rot_q
            ## rotate SH
            features_dc = self._features_dc
            features_rest = self._features_rest
            _features = torch.cat((features_dc, features_rest), dim=1)  # BxLx3
            self.processed_features = RotSH3_C3(rjawTransN, _features)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        #return self.rotation_activation(self._rotation)
        return self.processed_rotation

    @property
    def get_xyz(self):
        return self.processed_xyz
        #return self._xyz

    @property
    def get_features(self):
        return self.processed_features
        #features_dc = self._features_dc
        #features_rest = self._features_rest
        #return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    # def get_covariance(self, scaling_modifier = 1):
    #     return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    # def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
    #     self.spatial_lr_scale = spatial_lr_scale
    #     fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
    #     fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
    #     features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
    #     features[:, :3, 0 ] = fused_color
    #     features[:, 3:, 1:] = 0.0
    #
    #     print("Number of points at initialisation : ", fused_point_cloud.shape[0])
    #
    #     dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
    #     scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
    #     rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
    #     rots[:, 0] = 1
    #
    #     opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
    #
    #     self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
    #     self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
    #     self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
    #     self._scaling = nn.Parameter(scales.requires_grad_(True))
    #     self._rotation = nn.Parameter(rots.requires_grad_(True))
    #     self._opacity = nn.Parameter(opacities.requires_grad_(True))
    #     self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def create_from_face(self, mesh_file, offset,
                         args, spatial_lr_scale: float, replace_v = None):

        self.spatial_lr_scale = spatial_lr_scale

        import point_cloud_utils as pcu

        v, f = pcu.load_mesh_vf(mesh_file)
        v = v + offset

        #face_id, barycentric_coord = pcu.sample_mesh_poisson_disk(v,f,int(args.init_face_point_number * 0.1))
        face_id, barycentric_coord = self.sample_possion_points(v, f, int(args.init_face_point_number * 0.1))

        p_face_id = f[face_id]
        v_id_xyz = v[p_face_id]
        point_vertices = (v_id_xyz * barycentric_coord[...,None]).sum(-2)
        point_vertices = torch.from_numpy(point_vertices).float().cuda()

        fused_color = (torch.rand(point_vertices.shape[0],3)/255.).float().cuda()
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        dist2 = torch.clamp_min(distCUDA2(point_vertices), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((point_vertices.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((point_vertices.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(point_vertices.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device="cuda")

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        # self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        # self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")

        if only_SH0:
            l = [
                {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
                {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
                #{'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
                {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
                {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
                {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
            ]
        else:
            l = [
                {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
                {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
                {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
                {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
                {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
                {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
            ]

        #self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.optimizer = AdamAcc(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init * self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final * self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        self._allocate_stats()

    def _allocate_stats(self):
        num_points = self._xyz.shape[0]
        device = self._xyz.device if num_points > 0 else self._xyz.device

        self.xyz_gradient_accum = torch.zeros((num_points, 1), device=device)
        self.denom = torch.zeros((num_points, 1), device=device)
        self.max_radii2D = torch.zeros((num_points), device=device)
        self.color_grad_accum = torch.zeros((num_points, 1), device=device)
        self.opacity_grad_accum = torch.zeros((num_points, 1), device=device)
        self.scaling_grad_accum = torch.zeros((num_points, 1), device=device)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    # dump for C++ viewer
    def save_npy_forviewer(self, path):
        # seems no more things to do
        return self.save_npy(path)

    def save_npy(self, path):
        mkdir_p(path)
        features_dc = self._features_dc
        features_reset = self._features_rest
        _xyz = self._xyz
        _features = torch.cat((features_dc, features_reset),dim=1)
        _scaling = self._scaling
        _rotation = self._rotation
        _opacity = self._opacity

        np.save(os.path.join(path, "pos.npy"), _xyz.cpu().detach().numpy())
        np.save(os.path.join(path, "shs.npy"), _features.cpu().detach().numpy())  # 71600x16x3
        np.save(os.path.join(path, "scale.npy"), _scaling.cpu().detach().numpy())  # 71600x3
        np.save(os.path.join(path, "rot.npy"), _rotation.cpu().detach().numpy())  # 71600x4
        np.save(os.path.join(path, "opacity.npy"), _opacity.cpu().detach().numpy())  # 71600x1

    # def save_ply(self, path):
    #     mkdir_p(os.path.dirname(path))
    #
    #     xyz = self._xyz.detach().cpu().numpy()
    #
    #     normals = np.zeros_like(xyz)
    #     f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    #     f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    #     opacities = self._opacity.detach().cpu().numpy()
    #     scale = self._scaling.detach().cpu().numpy()
    #     rotation = self._rotation.detach().cpu().numpy()
    #
    #     dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]
    #
    #     elements = np.empty(xyz.shape[0], dtype=dtype_full)
    #     attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
    #     elements[:] = list(map(tuple, attributes))
    #     el = PlyElement.describe(elements, 'vertex')
    #     PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])), axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        #self._features_rest = optimizable_tensors["f_rest"]
        if "f_rest" in optimizable_tensors:
            self._features_rest = optimizable_tensors["f_rest"]
        else:
            tmp = self._features_rest[valid_points_mask].detach()
            self._features_rest = nn.Parameter(tmp.requires_grad_(True))
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.color_grad_accum = self.color_grad_accum[valid_points_mask]
        self.opacity_grad_accum = self.opacity_grad_accum[valid_points_mask]
        self.scaling_grad_accum = self.scaling_grad_accum[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation,
                              new_xyz_gradient_accum = None, new_denom = None, new_max_radii2D = None):
        d = {"xyz": new_xyz,
             "f_dc": new_features_dc,
             "f_rest": new_features_rest,
             "opacity": new_opacities,
             "scaling": new_scaling,
             "rotation": new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        #self._features_rest = optimizable_tensors["f_rest"]
        if "f_rest" in optimizable_tensors:
            self._features_rest = optimizable_tensors["f_rest"]
        else:
            tmp = torch.cat([self._features_rest, new_features_rest],dim=0).detach()
            self._features_rest = nn.Parameter(tmp.requires_grad_(True))
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        if new_xyz_gradient_accum is not None:
            self.xyz_gradient_accum = torch.cat([self.xyz_gradient_accum, new_xyz_gradient_accum],dim=0)
            self.denom = torch.cat([self.denom, new_denom],dim=0)
            self.max_radii2D = torch.cat([self.max_radii2D, new_max_radii2D], dim=0)
        else:
            self.xyz_gradient_accum = torch.zeros((self._scaling.shape[0], 1), device="cuda")
            self.denom = torch.zeros((self._scaling.shape[0], 1), device="cuda")
            self.max_radii2D = torch.zeros((self._scaling.shape[0]), device="cuda")

        self._allocate_stats()

    def _prepare_scores(self, scores, target_length):
        if scores.ndim > 1:
            scores = scores.squeeze(-1)
        scores = scores.reshape(-1)
        num_scores = scores.shape[0]
        if num_scores < target_length:
            padding = torch.zeros(target_length - num_scores, device=scores.device, dtype=scores.dtype)
            scores = torch.cat((scores, padding), dim=0)
        elif num_scores > target_length:
            scores = scores[:target_length]
        return scores

    def densify_and_split(self, scores, score_threshold, scene_extent, N=2):
        if self._scaling.shape[0] == 0:
            return

        num_gaussians = self._scaling.shape[0]
        scores = self._prepare_scores(scores, num_gaussians)
        scaling_ws = self.scaling_activation(self._scaling)

        selected_pts_mask = scores >= score_threshold
        dense_mask = torch.max(scaling_ws, dim=1).values > self.percent_dense * scene_extent
        selected_pts_mask = torch.logical_and(selected_pts_mask, dense_mask)

        if not torch.any(selected_pts_mask):
            return

        stds = scaling_ws[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device=scaling_ws.device)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self._xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(scaling_ws[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device=scaling_ws.device, dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, scores, score_threshold, scene_extent):
        if self._scaling.shape[0] == 0:
            return

        num_gaussians = self._scaling.shape[0]
        scores = self._prepare_scores(scores, num_gaussians)
        scaling_ws = self.scaling_activation(self._scaling)

        selected_pts_mask = scores >= score_threshold
        compact_mask = torch.max(scaling_ws, dim=1).values <= self.percent_dense * scene_extent
        selected_pts_mask = torch.logical_and(selected_pts_mask, compact_mask)

        if not torch.any(selected_pts_mask):
            return

        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, args=None):
        if self._scaling.shape[0] == 0:
            return

        denom = torch.clamp(self.denom, min=1.0)
        geom_scores = torch.nan_to_num(self.xyz_gradient_accum / denom)

        combined_scores = geom_scores
        if args is not None:
            color_scores = torch.nan_to_num(self.color_grad_accum / denom)
            opacity_scores = torch.nan_to_num(self.opacity_grad_accum / denom)
            scaling_scores = torch.nan_to_num(self.scaling_grad_accum / denom)
            combined_scores = (
                geom_scores
                + args.densify_error_weight_color * color_scores
                + args.densify_error_weight_opacity * opacity_scores
                + args.densify_error_weight_scale * scaling_scores
            )
            if getattr(args, "densify_error_bias", 0.0) != 0.0:
                combined_scores = combined_scores + args.densify_error_bias

        scores = combined_scores.squeeze(-1)

        self.densify_and_clone(scores, max_grad, extent)
        self.densify_and_split(scores, max_grad, extent)

        scores = self._prepare_scores(scores, self._scaling.shape[0])

        if args is not None:
            shrink_factor = getattr(args, "densify_shrink_factor", 1.0)
            shrink_threshold = getattr(args, "densify_shrink_threshold", max_grad)
            min_world_scale = getattr(args, "densify_min_effective_scale", 0.0) * extent
            self._shrink_gaussians(scores, shrink_threshold, shrink_factor, min_world_scale)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size  # have BUG !!
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)

        if args is not None and getattr(args, "prune_error_threshold", None) is not None:
            low_error_mask = scores < args.prune_error_threshold
            sufficient_vis = self.denom.squeeze(-1) >= getattr(args, "prune_min_vis_frames", 0)
            prune_mask = torch.logical_or(prune_mask, torch.logical_and(low_error_mask, sufficient_vis))

        self.prune_points(prune_mask)

        self._allocate_stats()

        torch.cuda.empty_cache()

    def _shrink_gaussians(self, scores, threshold, factor, min_world_scale):
        if factor >= 1.0 or self._scaling.shape[0] == 0:
            return

        scores = self._prepare_scores(scores, self._scaling.shape[0])

        with torch.no_grad():
            shrink_mask = scores >= threshold
            if min_world_scale > 0.0:
                current_scale = self.scaling_activation(self._scaling)
                shrink_mask = torch.logical_and(
                    shrink_mask,
                    current_scale.max(dim=1).values > min_world_scale,
                )

            if torch.any(shrink_mask):
                current_scale = self.scaling_activation(self._scaling[shrink_mask])
                new_scale = current_scale * factor
                if min_world_scale > 0.0:
                    new_scale = torch.clamp(new_scale, min=min_world_scale)
                new_scale = torch.clamp(new_scale, min=1e-4)
                self._scaling[shrink_mask] = self.scaling_inverse_activation(new_scale)

    def accumulate_attribute_grads(self, visibility_filter):
        if self._scaling.shape[0] == 0 or visibility_filter is None:
            return

        if visibility_filter.dtype != torch.bool:
            visibility_filter = visibility_filter.bool()
        if visibility_filter.numel() == 0 or not torch.any(visibility_filter):
            return

        grads = []
        if self._features_dc.grad is not None:
            grads.append(self._features_dc.grad.detach().view(self._features_dc.shape[0], -1))
        if self._features_rest.grad is not None:
            grads.append(self._features_rest.grad.detach().view(self._features_rest.shape[0], -1))
        if grads:
            color_grad = torch.cat(grads, dim=1)
            color_norm = torch.nan_to_num(torch.norm(color_grad, dim=1, keepdim=True))
            self.color_grad_accum[visibility_filter] += color_norm[visibility_filter]

        if self._opacity.grad is not None:
            opacity_grad = torch.nan_to_num(torch.abs(self._opacity.grad.detach()))
            self.opacity_grad_accum[visibility_filter] += opacity_grad[visibility_filter]

        if self._scaling.grad is not None:
            scaling_grad = torch.nan_to_num(torch.norm(self._scaling.grad.detach(), dim=1, keepdim=True))
            self.scaling_grad_accum[visibility_filter] += scaling_grad[visibility_filter]

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1





