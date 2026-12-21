"""Tests of the set_up_pcr_run task."""
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from core.sim_env import SimEnv


PCR_TASK = "set_up_pcr_run"


def apply_torque(env, joint, torque, seconds=0.3):
    m, d = env.model, env.data
    dof = m.joint(joint).dofadr[0]
    d.qfrc_applied[dof] = torque
    mujoco.mj_step(m, d, nstep=round(seconds / m.opt.timestep))
    d.qfrc_applied[dof] = 0


def test_lever_stops_on_open_lid_and_holds_closed_lid_until_released():
    env = SimEnv(PCR_TASK, seed=1)
    env.reset(seed=1)
    m, d = env.model, env.data
    lid, lever = d.joint("lid"), d.joint("lid_lever")
    apply_torque(env, "lid_lever", -0.35)
    assert lever.qpos[0] > -0.42  # Still on the open side of the detent.
    mujoco.mj_step(m, d, nstep=round(0.3 / m.opt.timestep))
    assert abs(lever.qpos[0]) < 0.02

    lid.qpos[0] = -1.52
    mujoco.mj_step(m, d, nstep=round(1 / m.opt.timestep))
    apply_torque(env, "lid_lever", -0.35)
    apply_torque(env, "lid", 2, 0.5)
    assert lever.qpos[0] < -0.85 and lid.qpos[0] < -1.85
    apply_torque(env, "lid_lever", 0.45)
    apply_torque(env, "lid", 2, 0.5)
    assert lid.qpos[0] > -1.5


@pytest.mark.parametrize("offset_mm, should_close", [(0, True), (5, True), (9, False)])
def test_lid_and_latch_require_clearance_over_plate(offset_mm, should_close):
    env = SimEnv(PCR_TASK, seed=1)
    env.reset(seed=1)
    m, d = env.model, env.data
    seat = d.site("plate_seat")
    q = env._obj_qadr["pcr_plate"]
    d.qpos[q:q + 3] = seat.xpos + np.array([offset_mm, 0, 14]) * 0.001
    d.qpos[q + 3:q + 7] = [1, 0, 0, 0]
    env.forward()
    mujoco.mj_step(m, d, nstep=round(0.4 / m.opt.timestep))
    # Release the lid past its balance point and let gravity close it.
    lid = d.joint("lid")
    lid.qpos[0], lid.qvel[0] = -1.52, 0
    env.forward()
    mujoco.mj_step(m, d, nstep=round(1 / m.opt.timestep))
    offset = d.body("pcr_plate").xpos - seat.xpos
    assert bool(lid.qpos[0] <= -1.85) == should_close
    if should_close:
        assert np.all(np.abs(offset) <= [0.00125, 0.00125, 0.001])
    else:
        assert offset[2] > 0.005
        platen = m.geom("lid_heated_platen_collision").id
        assert any(platen in contact.geom for contact in d.contact)

    # Apply the same lever load to a seated plate and one perched on the rail.
    apply_torque(env, "lid_lever", -0.35)
    lever = d.joint("lid_lever")
    if not should_close:
        pin = m.geom("latch_pin").id
        assert any(pin in contact.geom for contact in d.contact)
        assert lever.qpos[0] > -0.42
    mujoco.mj_step(m, d, nstep=round(0.3 / m.opt.timestep))
    assert bool(-0.95 <= lever.qpos[0] <= -0.85) == should_close


def test_nested_articulated_lid_is_one_payload_and_self_contact_is_not_an_obstacle():
    env = SimEnv(task=PCR_TASK, seed=1)
    env.reset(seed=1, randomize_init=True)
    env.max_len = 10**9
    arm, m, d = env.arms[0], env.model, env.data
    lid = m.body("lid").id
    corners = np.array([[i, j, k] for i in (-1, 0, 1)
                        for j in (-1, 0, 1) for k in (-1, 0, 1)])
    cloud = []
    for g in range(m.ngeom):
        if m.geom_group[g] == 3 and env._ancestor_in(int(m.geom_bodyid[g]), {lid}):
            centre, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            cloud.append((centre + corners * half) @ d.geom_xmat[g].reshape(3, 3).T
                         + d.geom_xpos[g])
    points = np.vstack(cloud)
    start = np.array([-0.12, points[:, 1].max() - 0.028,
                      points[:, 2].max() - 0.021])
    down = R.from_euler("xyz", [np.pi, 0, 0]).as_euler("xyz")
    env.move_to(start + [0, 0, 0.06], down, 0)
    env.move_to(start, down, 0)
    for s in np.arange(0.01, 0.06, 0.01):
        env.move_to(start - [0, s, 0.30 * s], down, 0)

    touched = {f"{arm}_{side}_finger": set() for side in ("left", "right")}
    for contact in d.contact[: d.ncon]:
        for finger, other in ((contact.geom1, contact.geom2),
                              (contact.geom2, contact.geom1)):
            name = m.body(int(m.geom_bodyid[finger])).name or ""
            other_body = int(m.geom_bodyid[other])
            if name in touched and env._ancestor_in(other_body, {lid}):
                touched[name].add(m.body(other_body).name)
    assert "lid" in touched[f"{arm}_left_finger"]
    assert "lid_lever" in touched[f"{arm}_right_finger"]

    same_arm_geoms = {g for g in range(m.ngeom)
                      if (m.body(int(m.geom_bodyid[g])).name or "").startswith(arm + "_")}
    assert not env.ctl._arm_contacts(arm) & same_arm_geoms
    lid_geoms = {g for g in range(m.ngeom)
                 if env._ancestor_in(int(m.geom_bodyid[g]), {lid})}
    assert env.ctl._held_payload_geoms(arm) == lid_geoms




def test_robot_clear_includes_fixed_machine_and_articulated_children(monkeypatch):
    env = SimEnv(PCR_TASK, seed=1)
    finger = next(iter(env.finger_roots()))
    for name in ("cycler", "lid", "lid_lever"):
        touched = env.model.body(name).id
        monkeypatch.setattr(env, "contact_body_pairs", lambda: [(finger, touched)])
        assert not env.robot_clear(["cycler"])
        assert env.robot_clear(["pcr_plate"])
