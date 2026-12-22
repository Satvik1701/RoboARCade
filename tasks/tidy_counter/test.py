"""Tests of the tidy_counter task."""


def test_drawer_rails_resist_drift_but_move_in_both_directions():
    import mujoco
    import numpy as np
    from core.sim_env import SimEnv

    env = SimEnv("tidy_counter", seed=0)
    env.reset(seed=0)
    m, d = env.model, env.data
    joints = [m.joint(f"wooden_cabinet_1_{level}_level") for level in ("top", "middle", "bottom")]
    dofs = [j.dofadr[0] for j in joints]
    positions = [j.qposadr[0] for j in joints]

    def travel(force):
        start = d.qpos[positions]
        d.qfrc_applied[dofs] = force
        mujoco.mj_step(m, d, nstep=round(1 / m.opt.timestep))
        return d.qpos[positions] - start

    # Estimate rail resistance at 1% of each 3 kg drawer's weight (0.3 N).
    # Negative force opens the drawers. Check motion over one second per load.
    assert np.all(np.abs(travel(-0.2)) < 0.00005)
    assert np.all(travel(-1.0) < -0.01)
    assert np.all(travel(1.0) > 0.01)


def test_closed_hand_pushing_cabinet_holds_steady():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from core.sim_env import SimEnv

    # Short reproduction of the cabinet push in tidy_counter 337701.
    env = SimEnv("tidy_counter", seed=337701)
    env.reset(seed=337701)
    arm = env.arms[0]
    down = [np.pi, 0, 0]
    env.move_to([0.11, 0.015, 1.25], down, 1)
    env.move_to([0.11, 0.015, 1.25], down, 0)
    env.move_to([0.07, -0.09, 1.086], down, 0)
    env.move_to([0.07, 0.11, 1.086], down, 0)
    assert env.model.body("wooden_cabinet_1_base").id in env.ctl._payload_contact_baseline(arm)

    pose = env.observe_proprio(arm)
    rot = Rotation.from_euler("xyz", pose.eef_euler)
    heights = []
    for _ in range(60):
        env.ctl._hold_pose(pose.eef_pos, rot, 0, arm)
        heights.append(env.observe_proprio(arm).eef_pos[2])
    assert np.ptp(heights[10:]) < 0.001  # Under 1 mm after the first half second.


def test_payload_requires_two_fingers_on_the_same_movable_part():
    import mujoco
    import numpy as np
    from core.sim_env import SimEnv

    env = SimEnv("tidy_counter", seed=337701)
    arm, m = env.arms[0], env.model
    env.curr_gripper_open[arm] = 0
    left, right = sorted(env.finger_roots(arm))
    base = m.body("wooden_cabinet_1_base").id
    drawer = m.body("wooden_cabinet_1_cabinet_top").id
    bottle = m.body("wine_bottle_1_main").id

    def touch(a, b):
        contact = mujoco.MjContact()
        contact.geom1, contact.geom2 = m.body_geomadr[[a, b]]
        assert mujoco.mj_addContact(m, env.data, contact) == 0

    # A closed hand pushing the cabinet still counts as contact for motion retries.
    touch(left, right)
    touch(base, right)
    assert base in env.ctl._payload_contact_baseline(arm)
    assert env.ctl._payload(arm) is None
    touch(left, drawer)
    assert env.ctl._payload(arm) is None
    touch(right, drawer)
    assert env.ctl._payload(arm) is None

    # Incidental contacts must not add their mass to a real grasp.
    touch(left, bottle)
    assert env.ctl._payload(arm) is None
    touch(bottle, right)
    bodies, masses = env.ctl._payload(arm)
    np.testing.assert_array_equal(bodies, [bottle])
    np.testing.assert_array_equal(masses, [m.body_mass[bottle]])

    # A grasped hinge can move under gravity. Count only the part being turned.
    mujoco.mj_resetData(m, env.data)
    knob = m.body("flat_stove_1_button").id
    touch(left, knob)
    touch(right, knob)
    bodies, masses = env.ctl._payload(arm)
    np.testing.assert_array_equal(bodies, [knob])
    np.testing.assert_array_equal(masses, [m.body_mass[knob]])
    env.curr_gripper_open[arm] = 1
    assert env.ctl._payload(arm) is None


def test_tidy_bowl_invariant_is_the_cabinet_volume_below_its_top():
    import mujoco
    import numpy as np
    from core.grade_episode import make_checker
    from core.sim_env import SimEnv
    env = SimEnv("tidy_counter", seed=0)
    env.reset(seed=0)
    inside, _ = make_checker({"pred": "over_site", "obj": "akita_black_bowl_1_main", "site": "wooden_cabinet_1_body_region",
                              "lo": [-0.127, -0.1105, -0.109], "hi": [0.127, 0.1105, 0.1]})
    m, d = env.model, env.data
    adr = m.joint("akita_black_bowl_1_joint0").qposadr[0]
    site = d.site("wooden_cabinet_1_body_region")
    R, c0 = site.xmat.reshape(3, 3).copy(), site.xpos.copy()

    def place(rel):
        d.qpos[adr:adr + 3] = c0 + R @ np.asarray(rel)
        d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)

    place([0.0, 0.0, 0.05])
    assert inside(env)
    place([0.0, 0.0, 0.107])
    assert not inside(env)
    place([0.0, 0.0, 0.25])
    assert not inside(env)
    place([0.0, -0.25, 0.05])
    assert not inside(env)
