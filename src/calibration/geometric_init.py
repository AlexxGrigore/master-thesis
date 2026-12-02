"""Geometric initialisation of the kinematic parameters (start point of Stage 1).

For heliostats with a large mount reorientation, one gradient descent from the nominal
parameters lands in a wrong local basin. The single rotation that maps the nominal forward
normals onto the desired normals (the bisector of the sun direction and the measured
centroid direction) has a closed form (Kabsch / Wahba). ``geometric_init`` uses it as the
start, which puts Stage 1 in the right basin deterministically.
"""

from __future__ import annotations

import logging

import torch
from artist.util import indices

log = logging.getLogger(__name__)


def concentrator_normal_from_motors(kinematic, motor_positions: torch.Tensor, device):
    """Rigid-body concentrator surface normal for each sample's motor positions,
    evaluated under the kinematics' CURRENT parameters (no B-spline surface).

    Returns a unit direction tensor [N, 3].
    """
    normal_local = torch.tensor([0.0, -1.0, 0.0, 0.0], device=device)
    orientations = kinematic._compute_orientations_from_motor_positions(
        motor_positions.to(device), device
    )
    return torch.nn.functional.normalize((orientations @ normal_local)[:, :3], dim=-1)


def true_concentrator_normal(
    ray_origins: torch.Tensor,
    incident_rays: torch.Tensor,
    target_centroids: torch.Tensor,
    device,
):
    """The physical mirror normal that reflects the sun onto the GT centroid c_gt.

    Pure geometry (no kinematics, no perturbation values): the normal is the
    bisector of the direction toward the sun and the direction toward c_gt. By
    construction of the synthetic data, this equals the true mirror normal at the
    recorded motors m_c. Returns a unit direction tensor [N, 3].
    """
    to_sun    = torch.nn.functional.normalize(-incident_rays[:, :3].to(device), dim=-1)
    to_target = torch.nn.functional.normalize(
        target_centroids[:, :3].to(device) - ray_origins, dim=-1
    )
    return torch.nn.functional.normalize(to_sun + to_target, dim=-1)


def geometric_init(kinematic, hg, train_motor_pos, train_rays, train_centroids,
                    train_active_mask, base_pos_dev, cfg, device):
    """Seed the Stage-1 orientation parameters from a closed-form mount-misorientation
    estimate (Kabsch / Wahba), then fit the 4 tilts + 2 phi_0 to reproduce it.

    Rationale (see AA23_METHOD_STUDY.md): for heliostats with a large mount
    reorientation, a single gradient descent from nominal lands in a wrong local
    basin. The optimal single rotation ``dR`` mapping the nominal forward normals
    onto the desired (sun<->c_gt bisector) normals is available in closed form; using
    it as the start puts Stage 1 in the correct basin deterministically. Stroke /
    offset / linkage are left at nominal here (orientation-only seed); the main
    Stage-1 loop then refines everything per config.
    """
    ia = indices.actuator_initial_angle
    is_ = indices.actuator_initial_stroke_length

    def _med_angle(x, y):
        c = (torch.nn.functional.normalize(x, dim=-1)
             * torch.nn.functional.normalize(y, dim=-1)).sum(-1).clamp(-1.0, 1.0)
        return torch.arccos(c).median()

    # Normal clouds at the current (nominal) parameters.
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=train_active_mask, device=device)
        rep = base_pos_dev.repeat_interleave(train_active_mask, dim=0)
        pad = torch.zeros(rep.shape[0], 1, device=device)
        kinematic.active_heliostat_positions = (
            kinematic.active_heliostat_positions + torch.cat([rep, pad], dim=1)
        )
        origins = kinematic.active_heliostat_positions[:, :3]
        a = concentrator_normal_from_motors(kinematic, train_motor_pos, device)
        b = true_concentrator_normal(origins, train_rays, train_centroids, device)

        # Kabsch: rotation R minimizing sum||b_i - R a_i||^2.
        Hm = a.T @ b
        U, S, Vt = torch.linalg.svd(Hm)
        d = torch.sign(torch.det(Vt.T @ U.T))
        R = Vt.T @ torch.diag(torch.tensor([1.0, 1.0, float(d)], device=device)) @ U.T
        if _med_angle(a @ R, b) < _med_angle(a @ R.T, b):
            R = R.T
        t_target = torch.nn.functional.normalize(a @ R.T, dim=-1)
        dR_angle = torch.arccos(((torch.trace(R) - 1) / 2).clamp(-1.0, 1.0)).item()

    # Fit the orientation params (rotation tilts + phi_0) to reproduce t_target.
    b_rot = getattr(cfg, "_BOUND_ROTATION_TRAIN_RAD", 0.5)
    b_ang = getattr(cfg, "_BOUND_ACTUATOR_ANGLE_TRAIN_RAD", 0.5)
    angle0 = kinematic.actuators.optimizable_parameters[:, ia, :].detach().clone()
    stroke0 = kinematic.actuators.optimizable_parameters[:, is_, :].detach().clone()
    opt = torch.optim.Adam(
        [
            {"params": kinematic.rotation_deviation_parameters, "lr": getattr(cfg, "GEOMETRIC_INIT_LR", 3e-3)},
            {"params": kinematic.actuators.optimizable_parameters, "lr": getattr(cfg, "GEOMETRIC_INIT_LR", 3e-3)},
        ],
        lr=getattr(cfg, "GEOMETRIC_INIT_LR", 3e-3),
    )
    for _ in range(int(getattr(cfg, "GEOMETRIC_INIT_EPOCHS", 200))):
        opt.zero_grad()
        hg.activate_heliostats(active_heliostats_mask=train_active_mask, device=device)
        nfwd = concentrator_normal_from_motors(kinematic, train_motor_pos, device)
        loss = ((nfwd - t_target) ** 2).sum(-1).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            # Orientation-only seed: keep stroke at nominal, clamp to bounds.
            kinematic.actuators.optimizable_parameters.data[:, is_, :] = stroke0
            kinematic.rotation_deviation_parameters.data.clamp_(-b_rot, b_rot)
            kinematic.actuators.optimizable_parameters.data[:, ia, :].clamp_(
                angle0 - b_ang, angle0 + b_ang
            )
    with torch.no_grad():
        resid = _med_angle(
            concentrator_normal_from_motors(kinematic, train_motor_pos, device), t_target
        ).item()
    log.info(
        f"Geometric init: dR angle = {dR_angle * 1000:.0f} mrad  |  "
        f"seed normal residual = {resid * 1000:.1f} mrad"
    )
