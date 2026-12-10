#dev/creator-tubakhxn
import sys, os, time, math, json, threading, queue
import numpy as np
import mujoco

MM = 1e-3
RAD = math.pi / 180.0
A0, A2, A3 = 114.0, 120.0, 100.0
GRIPPER_OFFSET = 100.0
LIMITS = [[-135.0, 135.0], [0.0, 180.0], [-110.0, 110.0]]
HOME = [0.0, 0.0, 0.0]
GEAR = 180.0 / math.pi

T = 0.35
CUBE = 0.015
GRIP_OPEN, GRIP_CLOSE = 0.0, 0.028
TABLE_HX, TABLE_HY = 0.378, 0.315

CUBE_START = (0.20, 0.0)
BIN_POS = (0.15, 0.17)
BIN_HALF = (0.065, 0.050)
BIN_WALL, BIN_H, BIN_FLOOR = 0.006, 0.040, 0.004
START_TCP = (0.21, 0.0, T + 0.10)

DARK, GREEN, METAL = (56, 71, 66), (105, 159, 126), (189, 202, 187)
BLUE_BIN = (0.10, 0.35, 0.95)
RED_CUBE = (0.90, 0.10, 0.10)

JNAMES = ("J1_base", "J2_shoulder", "J3_elbow")

def last_link():
    return A3 + GRIPPER_OFFSET

def max_reach():
    return A2 + last_link()

def pose(a):
    t1, t2, t3 = (v * RAD for v in a)
    r, z = A2 * math.cos(t2), A0 + A2 * math.sin(t2)
    L = last_link()
    pt = lambda rr, zz: [rr * math.cos(t1), rr * math.sin(t1), zz]
    return [[0, 0, 0], [0, 0, A0], pt(r, z), pt(r + L * math.cos(t2 + t3), z + L * math.sin(t2 + t3))]

def tcp_mm(a):
    return np.array(pose(a)[3])

def allowed_angle(value, limits, reference):
    lo, hi = limits
    eps = 1e-8
    first, last = math.ceil((lo - value - eps) / 360), math.floor((hi - value + eps) / 360)
    if first > last:
        return None
    turn = max(first, min(last, round((reference - value) / 360)))
    return max(lo, min(hi, value + 360 * turn))

def inverse(target, ref=(0.0, 0.0, 0.0)):
    x, y, z = target
    L = last_link()
    rho, h = math.hypot(x, y), z - A0
    cs = (rho * rho + h * h - A2 * A2 - L * L) / (2 * A2 * L)
    if not math.isfinite(cs) or abs(cs) > 1 + 1e-12:
        return []
    bend = math.degrees(math.acos(max(-1.0, min(1.0, cs))))
    d = math.degrees(math.atan2(y, x))
    bases = [(ref[0], 0.0)] if rho < 1e-9 else [(d, rho), (d + 180, -rho)]
    out = []
    for base, reach in bases:
        j1 = allowed_angle(base, LIMITS[0], ref[0])
        if j1 is None:
            continue
        for e in (bend, -bend):
            j3 = allowed_angle(e, LIMITS[2], ref[2])
            if j3 is None:
                continue
            er = e * RAD
            delta = math.atan2(L * math.sin(er), A2 + L * math.cos(er))
            j2 = allowed_angle(math.degrees(math.atan2(h, reach) - delta), LIMITS[1], ref[1])
            if j2 is None:
                continue
            q = [j1, j2, j3]
            if math.dist(pose(q)[3], target) > 1e-6:
                continue
            if not any(all(abs(a - b) < 1e-7 for a, b in zip(q, s)) for s in out):
                out.append(q)
    return out

def ik_pick(p_world, ref):
    tgt = ((p_world[0]) / MM, (p_world[1]) / MM, (p_world[2] - T) / MM)
    d = math.degrees(math.atan2(tgt[1], tgt[0]))
    allq = inverse(tgt, ref)

    sols = [q for q in allq if abs(q[0] - d) < 90 and q[2] < 0] or \
           [q for q in allq if abs(q[0] - d) < 90] or allq
    if not sols:
        raise ValueError("(%.0f, %.0f, %.0f) mm is out of reach / outside the joint limits" % tgt)
    return np.array(sols[0])

def frustum(h, r1, r2, sides):
    v = [[0, 0, 0], [0, 0, h]]
    for rr, zz in ((r1, 0), (r2, h)):
        for i in range(sides):
            a = 2 * math.pi * i / sides
            v.append([rr * math.cos(a), rr * math.sin(a), zz])
    f = []
    for i in range(sides):
        j = (i + 1) % sides
        A, A2_, B, B2 = 2 + i, 2 + j, 2 + sides + i, 2 + sides + j
        f += [[A, A2_, B2], [A, B2, B], [0, A2_, A], [1, B, B2]]
    return np.array(v), np.array(f)

def rgba(c, a=1):
    return f"{c[0]} {c[1]} {c[2]} {a}"

def _f(vals):
    return " ".join(f"{v:.6g}" for v in np.asarray(vals).ravel())

def _rgb(c):
    return f"{c[0] / 255:.3f} {c[1] / 255:.3f} {c[2] / 255:.3f} 1"

def build_xml():
    meshes = {}

    def fr(h, r1, r2, sides, mat, pos, along="z"):
        key = (h * MM, r1 * MM, r2 * MM, sides)
        name = meshes.setdefault(key, f"cone{len(meshes)}")
        eul = f' euler="0 {math.pi / 2:.8f} 0"' if along == "x" else ""
        return f'<geom type="mesh" mesh="{name}" material="{mat}" pos="{_f(np.array(pos) * MM)}"{eul}/>'

    def housing(r):
        s = (f'<geom type="cylinder" fromto="0 {-17 * MM:.6g} 0 0 {17 * MM:.6g} 0" size="{r * MM:.6g}" material="dark"/>\n')
        for sd in (-1, 1):
            s += (f'          <geom type="cylinder" fromto="0 {sd * 17 * MM:.6g} 0 0 {sd * 19 * MM:.6g} 0" '
                  f'size="{r * .65 * MM:.6g}" material="green"/>\n')
        return s

    off = GRIPPER_OFFSET * MM
    body = max(14.0, min(46.0, GRIPPER_OFFSET)) * MM
    tool = ""
    if off > body:
        tool += f'<geom type="cylinder" fromto="{-off:.5f} 0 0 {-body:.5f} 0 0" size="{6 * MM:.4f}" material="metal"/>\n'
    tool += f'              <geom type="box" pos="{-body * .715:.5f} 0 0" size="{body * .285:.5f} {8 * MM:.4f} {6 * MM:.4f}" material="green"/>\n'
    tool += f'              <geom type="box" pos="{-body * .355:.5f} 0 0" size="{body * .075:.5f} {11 * MM:.4f} {5 * MM:.4f}" material="dark"/>\n'
    fingers = ""
    fl = body * .28
    for nm, sd in (("fingerL", 1), ("fingerR", -1)):
        jn = "fL" if sd > 0 else "fR"
        fingers += f"""
              <body name="{nm}" pos="0 {sd * 0.032} 0" gravcomp="1">
                <inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>
                <joint name="{jn}" type="slide" axis="0 {-sd} 0" range="0 0.014" damping="2"/>
                <geom name="pad_{jn}" type="box" pos="{-fl / 2 + 0.002:.5f} 0 0" size="{fl / 2 + 0.002:.5f} 0.006 0.010" material="metal" contype="1" conaffinity="1" friction="2.0 0.05 0.002"/>
                <geom type="box" pos="{-fl * .3:.5f} {-sd * 0.0045} 0" size="{fl * .3 + 0.002:.5f} 0.0015 0.010" material="dark"/>
              </body>"""

    I = '<inertial pos="0 0 0" mass="0.2" diaginertia="1e-3 1e-3 1e-3"/>'
    lo = [[math.radians(a), math.radians(b)] for a, b in LIMITS]
    arm = f"""
    <body name="base" pos="0 0 {T}">
      <inertial pos="0 0 0" mass="1" diaginertia="1e-2 1e-2 1e-2"/>
      {fr(13, 32, 32, 24, "dark", [0, 0, 0])}
      {fr(33, 28, 25, 24, "green", [0, 0, 13])}
      {fr(7, 26, 26, 24, "dark", [0, 0, 46])}
      <body name="link1" gravcomp="1">
        {I}
        <joint name="J1_base" type="hinge" axis="0 0 1" range="{lo[0][0]:.5f} {lo[0][1]:.5f}"/>
        {fr(A0 - 53, 21, 14, 24, "metal", [0, 0, 53])}
        <body name="link2" pos="0 0 {A0 * MM:.6g}" gravcomp="1">
          {I}
          <joint name="J2_shoulder" type="hinge" axis="0 -1 0" range="{lo[1][0]:.5f} {lo[1][1]:.5f}"/>
          {housing(17)}          {fr(A2, 15, 12, 8, "green", [0, 0, 0], "x")}
          <body name="link3" pos="{A2 * MM:.6g} 0 0" gravcomp="1">
            {I}
            <joint name="J3_elbow" type="hinge" axis="0 -1 0" range="{lo[2][0]:.5f} {lo[2][1]:.5f}"/>
          {housing(14)}          {fr(A3, 12, 6, 8, "metal", [0, 0, 0], "x")}
            <body name="tool" pos="{A3 * MM:.6g} 0 0" gravcomp="1">
              <inertial pos="0 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
              <body name="tcp" pos="{off:.6g} 0 0" gravcomp="1">
                <inertial pos="0 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
                {tool}
                <site name="tip" size="0.004" rgba="1 1 1 0"/>{fingers}
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""
    asset_meshes = "\n    ".join(f'<mesh name="{n}" vertex="{_f(frustum(*k)[0])}" face="{_f(frustum(*k)[1])}"/>'
                                 for k, n in meshes.items())
    bx, by = BIN_POS
    hx, hy = BIN_HALF
    w, bh = BIN_WALL, BIN_H
    bc = f"{BLUE_BIN[0]} {BLUE_BIN[1]} {BLUE_BIN[2]} 1"
    walls = ""
    for dx, dy, sx, sy in [(hx - w, 0, w, hy), (-(hx - w), 0, w, hy), (0, hy - w, hx, w), (0, -(hy - w), hx, w)]:
        walls += (f'      <geom type="box" pos="{dx} {dy} {BIN_FLOOR + bh / 2}" size="{sx} {sy} {bh / 2}" rgba="{bc}" '
                  f'contype="1" conaffinity="1" friction="1 0.01 0.001"/>\n')
    x = f"""
<mujoco model="Robot Arm Teleop">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1600" offheight="900"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.28 0.28 0.28" specular="0.05 0.05 0.05"/>
    <rgba haze="0.95 0.96 0.95 1"/>
    <quality shadowsize="4096"/>
    <map znear="0.005" zfar="30"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.99 0.99 0.99" rgb2="0.86 0.90 0.90" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.88 0.85" rgb2="0.82 0.85 0.81" width="512" height="512"
             mark="edge" markrgb="0.66 0.72 0.66"/>
    <material name="floor" texture="grid" texrepeat="10 10" reflectance="0.0" specular="0"/>
    <material name="dark"  rgba="{_rgb(DARK)}"  specular="0.3" shininess="0.3"/>
    <material name="green" rgba="{_rgb(GREEN)}" specular="0.3" shininess="0.3"/>
    <material name="metal" rgba="{_rgb(METAL)}" specular="0.5" shininess="0.5"/>
    {asset_meshes}
  </asset>
  <default>
    <geom contype="0" conaffinity="0"/>
    <joint armature="0.05" damping="0.6"/>
  </default>
  <worldbody>
    <light pos="0.3 -0.5 2.0" dir="-0.15 0.25 -1" directional="true" castshadow="false" diffuse="0.38 0.38 0.36" specular="0.06 0.06 0.06"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" contype="1" conaffinity="1"/>

    <body name="table">
      <geom name="table_top" type="box" pos="0 0 {T-0.015}" size="{TABLE_HX} {TABLE_HY} 0.015" rgba="0.78 0.80 0.83 1" contype="1" conaffinity="1" friction="1 0.01 0.001"/>
"""
    for lx in (TABLE_HX - 0.04, -(TABLE_HX - 0.04)):
        for ly in (TABLE_HY - 0.04, -(TABLE_HY - 0.04)):
            x += f'      <geom type="box" pos="{lx} {ly} {(T-0.03)/2}" size="0.03 0.03 {(T-0.03)/2}" rgba="0.55 0.56 0.60 1"/>\n'
    x += "    </body>\n"
    x += f"""
    <body name="bin" pos="{bx} {by} {T}">
      <geom type="box" pos="0 0 {BIN_FLOOR / 2}" size="{hx} {hy} {BIN_FLOOR / 2}" rgba="{bc}" contype="1" conaffinity="1" friction="1 0.01 0.001"/>
{walls}    </body>

    <body name="cube" pos="{CUBE_START[0]} {CUBE_START[1]} {T + CUBE}">
      <freejoint name="cube_j"/>
      <geom name="cube_geom" type="box" size="{CUBE} {CUBE} {CUBE}" rgba="{RED_CUBE[0]} {RED_CUBE[1]} {RED_CUBE[2]} 1" contype="1" conaffinity="1" friction="1.5 0.02 0.002" mass="0.03"/>
    </body>
"""
    x += arm
    x += f"""
  </worldbody>
  <equality>
    <joint joint1="fR" joint2="fL" polycoef="0 1 0 0 0"/>
  </equality>
  <tendon>
    <fixed name="grip"><joint joint="fL" coef="1"/><joint joint="fR" coef="1"/></fixed>
  </tendon>
  <actuator>
    <position name="J1_base_deg"     joint="J1_base"     kp="{60/GEAR**2:.6f}" kv="{6/GEAR**2:.6f}" gear="{GEAR:.5f}" ctrlrange="{LIMITS[0][0]} {LIMITS[0][1]}"/>
    <position name="J2_shoulder_deg" joint="J2_shoulder" kp="{60/GEAR**2:.6f}" kv="{6/GEAR**2:.6f}" gear="{GEAR:.5f}" ctrlrange="{LIMITS[1][0]} {LIMITS[1][1]}"/>
    <position name="J3_elbow_deg"    joint="J3_elbow"    kp="{50/GEAR**2:.6f}" kv="{5/GEAR**2:.6f}" gear="{GEAR:.5f}" ctrlrange="{LIMITS[2][0]} {LIMITS[2][1]}"/>
    <position name="gripper_m"       tendon="grip"       kp="300" kv="20" ctrlrange="0 0.028"/>
  </actuator>
</mujoco>
"""
    return x

DEFAULT_CFG = {
    "camera_index": 0, "camera_width": 640, "camera_height": 480,
    "sensitivity": 1.0,
    "gain_xy": 0.55,
    "gain_z": 0.45,
    "deadzone_xy": 0.012,
    "deadzone_z": 0.012,
    "hand_smoothing": 0.45,
    "target_smoothing": 0.25,
    "max_speed_xy": 0.30,
    "max_speed_z": 0.20,
    "pinch_close": 0.32,
    "pinch_open": 0.50,
    "gesture_hold": 0.35,
    "auto_hover": 0.10,
    "auto_grab_time": 0.9,
    "auto_drop_time": 0.9,
    "auto_timeout": 8.0,
    "lost_timeout": 0.30,
    "workspace": {"x": [0.10, 0.28], "y": [-0.22, 0.22], "z_above_table": [0.014, 0.20]},
    "max_radius_from_shoulder": 0.305,
    "min_radius_from_shoulder": 0.200,
}

def load_cfg(path=None):
    cfg = json.loads(json.dumps(DEFAULT_CFG))
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    try:
        with open(path) as fh:
            user = json.load(fh)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    except FileNotFoundError:
        pass
    except Exception as e:
        print("[config] could not read config.json:", e)
    return cfg

class Shared:

    def __init__(self):
        self.lock = threading.Lock()
        self.hands = {"R": None, "L": None, "pinchR": False, "pinchL": False,
                      "fistR": False, "fistL": False, "palmR": False, "palmL": False, "t": 0.0}
        self.cam = {"ok": False, "fps": 0.0, "msg": "starting camera..."}
        self.status = {"target": START_TCP, "grip": "OPEN", "fps": 0.0, "text": "Starting", "estop": False,
                       "paused": False, "sens": 1.0, "active": False, "in_bin": False}
        self.cmds = queue.Queue()
        self.quit = threading.Event()

    def set_hands(self, h):
        with self.lock:
            self.hands = h

    def get_hands(self):
        with self.lock:
            return dict(self.hands)

    def set_status(self, s):
        with self.lock:
            self.status = s

    def get_status(self):
        with self.lock:
            return dict(self.status)

def ik_nearest(p_world, ref):
    tgt = (p_world[0] / MM, p_world[1] / MM, (p_world[2] - T) / MM)
    d = math.degrees(math.atan2(tgt[1], tgt[0]))
    allq = inverse(tgt, ref)
    sols = [q for q in allq if abs(q[0] - d) < 90 and q[2] < 0] or [q for q in allq if abs(q[0] - d) < 90] or allq
    if not sols:
        return None
    return np.array(min(sols, key=lambda q: np.linalg.norm(np.array(q) - np.array(ref))))

class Teleop:
    CTRL_STEPS = 8

    def __init__(self, cfg):
        self.cfg = cfg
        self.m = mujoco.MjModel.from_xml_string(build_xml())
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep * self.CTRL_STEPS
        self.cube_adr = self.m.joint("cube_j").qposadr[0]
        self.cube_dof = self.m.joint("cube_j").dofadr[0]
        self.cube_id = self.m.body("cube").id
        self.sens = float(cfg["sensitivity"])
        ws = cfg["workspace"]
        self.xr, self.yr = ws["x"], ws["y"]
        self.zr = [T + ws["z_above_table"][0], T + ws["z_above_table"][1]]
        self.estop = False
        self.paused = False
        self.text = "Ready"
        self.reset()

    def joint_deg(self):
        return np.array([math.degrees(self.d.qpos[self.m.joint(n).qposadr[0]]) for n in JNAMES])

    def tcp_world(self):
        return self.d.site_xpos[self.m.site("tip").id].copy()

    def project(self, p):
        p = np.array(p, float)
        p[0] = np.clip(p[0], *self.xr)
        p[1] = np.clip(p[1], *self.yr)
        p[2] = np.clip(p[2], *self.zr)
        sh = np.array([0.0, 0.0, T + A0 * MM])
        v = p - sh
        r = np.linalg.norm(v)
        rmax, rmin = self.cfg["max_radius_from_shoulder"], self.cfg["min_radius_from_shoulder"]
        if r > rmax:
            p = sh + v * rmax / r
        elif r < rmin and r > 1e-6:
            p = sh + v * rmin / r
        return p

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.estop = False
        self.des = np.array(START_TCP, float)
        self.tgt = self.des.copy()
        q = ik_nearest(self.tgt, [0.0, 45.0, -60.0])
        for n, v in zip(JNAMES, q):
            self.d.qpos[self.m.joint(n).qposadr[0]] = math.radians(v)
        self.q_cmd = q.copy()
        self.d.ctrl[:3] = q
        self.grip_ctrl = GRIP_OPEN
        self.d.ctrl[3] = GRIP_OPEN
        self.grip_closed = False
        self.grip_src = None
        self.auto = None
        self.stage_t = 0.0
        self.gt = {"fist": 0.0, "palm": 0.0}
        self.gate = {"fist": False, "palm": False}
        self.anchor = {"R": None, "L": None}
        self.recal = False
        self.d.qpos[self.cube_adr:self.cube_adr + 7] = [CUBE_START[0], CUBE_START[1], T + CUBE, 1, 0, 0, 0]
        mujoco.mj_forward(self.m, self.d)
        self.text = "Ready - make a FIST to auto pick"

    def calibrate(self):
        self.anchor = {"R": None, "L": None}
        self.text = "Calibrated - hold hands steady"

    def update_gripper(self, snap):
        pr, pl = snap.get("pinchR") and snap["R"] is not None, snap.get("pinchL") and snap["L"] is not None
        if pr or pl:
            if not self.grip_closed:
                self.grip_src = "R" if pr else "L"
            self.grip_closed = True
        else:
            src = self.grip_src
            visible = snap["R"] is not None if src in (None, "R") else snap["L"] is not None

            if self.grip_closed and visible:
                self.grip_closed = False
                self.grip_src = None

    def held(self, snap, kind):
        on = snap.get(kind + "R", False) or snap.get(kind + "L", False)
        if not on:
            self.gt[kind] = 0.0
            self.gate[kind] = False
            return False
        if self.gate[kind]:
            return False
        self.gt[kind] += self.dt
        if self.gt[kind] >= self.cfg["gesture_hold"]:
            self.gt[kind] = 0.0
            self.gate[kind] = True
            return True
        return False

    def set_stage(self, name):
        self.auto = name
        self.stage_t = 0.0
        if name is None:
            self.text = "Ready - make a FIST to auto pick"
            return
        msgs = {"approach": "AUTO: moving to cube", "descend": "AUTO: going down", "grab": "AUTO: grabbing",
                "lift": "AUTO: lifting", "carry": "AUTO: carrying to bin",
                "wait": "Over bin - show OPEN PALM to drop", "drop": "AUTO: dropping", "home": "AUTO: returning"}
        self.text = msgs[name]

    def reached(self):
        near = np.linalg.norm(self.tgt - self.des) < 0.003 and np.linalg.norm(self.tcp_world() - self.tgt) < 0.012
        return near or self.stage_t > self.cfg["auto_timeout"]

    def begin_auto(self):
        c = self.cube_pos()
        self.cube_xy = (float(c[0]), float(c[1]))
        self.grip_closed = False
        self.grip_src = None
        self.gate["palm"] = True
        self.set_stage("approach")

    def run_auto(self, snap):
        hov = T + self.cfg["auto_hover"]
        cx, cy = self.cube_xy
        st = self.auto
        self.stage_t += self.dt
        if st == "approach":
            self.des = np.array([cx, cy, hov])
            if self.reached():
                self.set_stage("descend")
        elif st == "descend":
            self.des = np.array([cx, cy, T + CUBE])
            if self.reached():
                self.set_stage("grab")
        elif st == "grab":
            self.grip_closed = True
            if self.stage_t > self.cfg["auto_grab_time"]:
                self.set_stage("lift")
        elif st == "lift":
            self.des = np.array([cx, cy, hov])
            if self.reached():
                self.set_stage("carry")
        elif st == "carry":
            self.des = np.array([BIN_POS[0], BIN_POS[1], hov])
            if self.reached():
                self.set_stage("wait")
                self.gt["palm"] = 0.0
        elif st == "wait":
            if self.held(snap, "palm"):
                self.set_stage("drop")
        elif st == "drop":
            self.grip_closed = False
            if self.stage_t > self.cfg["auto_drop_time"]:
                self.set_stage("home")
        elif st == "home":
            self.des = np.array(START_TCP, float)
            if self.reached():
                self.set_stage(None)

    def control(self, snap=None):
        cfg = self.cfg
        if self.estop or self.paused:
            return
        snap = snap or {"R": None, "L": None}
        active = False
        if self.auto is None and self.held(snap, "fist"):
            self.begin_auto()
        if self.auto is not None:
            self.anchor = {"R": None, "L": None}
            self.run_auto(snap)
            active = True
        else:
            g = self.sens
            for grp in ("R", "L"):
                h = snap.get(grp)
                if h is None:
                    self.anchor[grp] = None
                    continue
                active = True
                if self.anchor[grp] is None:
                    self.anchor[grp] = (h[0], h[1], self.des.copy())
                hx0, hy0, t0 = self.anchor[grp]

                def dz(v, z):
                    return math.copysign(max(0.0, abs(v) - z), v)
                if grp == "R":
                    self.des[0] = t0[0] + cfg["gain_xy"] * g * dz(-(h[1] - hy0), cfg["deadzone_xy"])
                    self.des[1] = t0[1] + cfg["gain_xy"] * g * dz(-(h[0] - hx0), cfg["deadzone_xy"])
                else:
                    self.des[2] = t0[2] + cfg["gain_z"] * g * dz(-(h[1] - hy0), cfg["deadzone_z"])
            self.update_gripper(snap)
        self.des = self.project(self.des)
        self.step_target()
        self.grip_slew()
        self.active = active

    def step_target(self):
        cfg = self.cfg
        step = (self.des - self.tgt) * cfg["target_smoothing"]
        lim = np.array([cfg["max_speed_xy"], cfg["max_speed_xy"], cfg["max_speed_z"]]) * self.dt
        step = np.clip(step, -lim, lim)
        new = self.project(self.tgt + step)
        q = ik_nearest(new, self.q_cmd)
        if q is None:
            self.des = self.tgt.copy()
            return

        dq = np.clip(q - self.q_cmd, -4.0, 4.0)
        self.q_cmd = self.q_cmd + dq
        self.tgt = new
        self.d.ctrl[:3] = self.q_cmd

    def grip_slew(self):
        goal = GRIP_CLOSE if self.grip_closed else GRIP_OPEN
        step = 0.08 * self.dt
        self.grip_ctrl += float(np.clip(goal - self.grip_ctrl, -step, step))
        self.d.ctrl[3] = self.grip_ctrl

    def advance(self):
        if self.paused:
            return
        for _ in range(self.CTRL_STEPS):
            mujoco.mj_step(self.m, self.d)

    def cube_pos(self):
        return self.d.xpos[self.cube_id].copy()

    def cube_in_bin(self):
        p = self.cube_pos()
        hx, hy = BIN_HALF
        inside = abs(p[0] - BIN_POS[0]) < hx - BIN_WALL and abs(p[1] - BIN_POS[1]) < hy - BIN_WALL
        speed = np.linalg.norm(self.d.qvel[self.cube_dof:self.cube_dof + 3])
        return bool(inside and p[2] < T + BIN_FLOOR + CUBE + 0.006 and speed < 0.02)

    def status(self, fps, tracked_r, tracked_l):
        in_bin = self.cube_in_bin()
        if self.estop:
            txt = "EMERGENCY STOP - press E-STOP or Reset"
        elif self.paused:
            txt = "PAUSED"
        elif in_bin:
            txt = "SUCCESS: cube is in the bin"
        else:
            txt = self.text
        return {"target": tuple(float(v) for v in self.tgt), "grip": "CLOSED" if self.grip_closed else "OPEN",
                "fps": fps, "text": txt, "estop": self.estop, "paused": self.paused, "sens": self.sens,
                "active": (tracked_r or tracked_l or self.auto is not None) and not self.estop and not self.paused, "in_bin": in_bin}

    def handle(self, cmd):
        if cmd == "reset":
            self.paused = False
            self.reset()
        elif cmd == "calibrate":
            self.calibrate()
        elif cmd == "pause":
            self.paused = not self.paused
        elif cmd == "estop":
            self.estop = not self.estop
            self.text = "E-STOP cleared" if not self.estop else self.text
        elif cmd == "sens+":
            self.sens = min(2.5, round(self.sens + 0.1, 2))
        elif cmd == "sens-":
            self.sens = max(0.4, round(self.sens - 0.1, 2))

BTN = [("CALIBRATE", "calibrate"), ("RESET", "reset"), ("PAUSE", "pause"), ("E-STOP", "estop"), ("-", "sens-"), ("+", "sens+")]
BAR_H = 52

class HandTracker(threading.Thread):
    def __init__(self, shared, cfg):
        super().__init__(daemon=True)
        self.sh, self.cfg = shared, cfg
        self.rects = []
        self.smooth = {"R": None, "L": None}
        self.pinch = {"R": False, "L": False}
        self.pcount = {"R": 0, "L": 0}
        self.fist = {"R": False, "L": False}
        self.palm = {"R": False, "L": False}
        self.last_seen = {"R": 0.0, "L": 0.0}
        self.last_xy = {"R": None, "L": None}
        self.ratio = {"R": None, "L": None}

    def _open(self):
        import cv2
        idx = self.cfg["camera_index"]
        cap = None
        for api in ((cv2.CAP_DSHOW, cv2.CAP_MSMF, 0) if os.name == "nt" else (0,)):
            c = cv2.VideoCapture(idx, api) if api else cv2.VideoCapture(idx)
            if c.isOpened():
                cap = c
                break
            c.release()
        if cap is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg["camera_width"])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg["camera_height"])
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _mouse(self, event, x, y, flags, param):
        import cv2
        if event == cv2.EVENT_LBUTTONDOWN:
            for (x0, y0, x1, y1, cmd) in self.rects:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    self.sh.cmds.put(cmd)

    def run(self):
        try:
            import cv2
            import mediapipe as mp
            hands_mod = mp.solutions.hands
            draw = mp.solutions.drawing_utils
        except Exception as e:
            self.sh.cam.update(ok=False, msg="OpenCV/MediaPipe import failed: %s" % e)
            print("[camera] import failed:", e)
            return
        win = "Hand Tracking - Teleoperation"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self._mouse)
        hands = hands_mod.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                min_detection_confidence=0.6, min_tracking_confidence=0.5)
        cap = None
        fails, t_fps, n_fps, fps = 0, time.time(), 0, 0.0
        t_retry = 0.0
        while not self.sh.quit.is_set():
            if cap is None:
                if time.time() - t_retry > 2.0:
                    t_retry = time.time()
                    cap = self._open()
                    fails = 0
                    if cap is None:
                        self.sh.cam.update(ok=False, msg="CAMERA NOT FOUND - retrying...")
                        print("[camera] cannot open camera %s, retrying..." % self.cfg["camera_index"])
            frame = None
            if cap is not None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    frame = None
                    if fails > 30:
                        print("[camera] camera disconnected")
                        cap.release()
                        cap = None
                        self.sh.cam.update(ok=False, msg="CAMERA DISCONNECTED - retrying...")
                else:
                    fails = 0
            if frame is None:
                canvas = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(canvas, self.sh.cam["msg"], (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                self.sh.set_hands({"R": None, "L": None, "pinchR": False, "pinchL": False,
                                   "fistR": False, "fistL": False, "palmR": False, "palmL": False, "t": time.time()})
                self._draw_ui(cv2, canvas)
                cv2.imshow(win, canvas)
                if (cv2.waitKey(30) & 0xFF) in (27, ord("q")):
                    self.sh.quit.set()
                self._key_cmds = None
                continue

            frame = cv2.flip(frame, 1)
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.time()
            found = {}
            if res.multi_hand_landmarks:
                items = []
                for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    items.append([hd.classification[0].label[0], lm, hd.classification[0].score])
                if len(items) == 2 and items[0][0] == items[1][0]:
                    items.sort(key=lambda it: it[1].landmark[9].x)
                    items[0][0], items[1][0] = "L", "R"
                for lab, lm, _ in items:
                    if lab in found:
                        continue
                    found[lab] = lm
                    draw.draw_landmarks(frame, lm, hands_mod.HAND_CONNECTIONS,
                                        draw.DrawingSpec(color=(0, 255, 255) if lab == "R" else (255, 160, 0), thickness=2, circle_radius=3),
                                        draw.DrawingSpec(color=(255, 255, 255), thickness=2))
            a = self.cfg["hand_smoothing"]
            h, w = frame.shape[:2]
            for lab in ("R", "L"):
                if lab in found:
                    lm = found[lab].landmark
                    cx = sum(lm[i].x for i in (0, 5, 9, 13, 17)) / 5
                    cy = sum(lm[i].y for i in (0, 5, 9, 13, 17)) / 5
                    s = self.smooth[lab]
                    self.smooth[lab] = (cx, cy) if s is None else (s[0] + a * (cx - s[0]), s[1] + a * (cy - s[1]))
                    palm = math.hypot(lm[0].x - lm[9].x, lm[0].y - lm[9].y) + 1e-6
                    ratio = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y) / palm
                    self.ratio[lab] = ratio
                    dw = lambda i: math.hypot(lm[i].x - lm[0].x, lm[i].y - lm[0].y)
                    self.fist[lab] = all(dw(t) < dw(p) for t, p in ((8, 6), (12, 10), (16, 14), (20, 18)))
                    self.palm[lab] = all(dw(t) > dw(p) * 1.15 for t, p in ((8, 6), (12, 10), (16, 14), (20, 18)))
                    want = self.pinch[lab]
                    if not self.pinch[lab] and ratio < self.cfg["pinch_close"]:
                        want = True
                    elif self.pinch[lab] and ratio > self.cfg["pinch_open"]:
                        want = False
                    self.pcount[lab] = self.pcount[lab] + 1 if want != self.pinch[lab] else 0
                    if self.pcount[lab] >= 2:
                        self.pinch[lab], self.pcount[lab] = want, 0
                    self.last_seen[lab] = now
                    wx, wy = int(lm[0].x * w), int(lm[0].y * h)
                    cv2.putText(frame, ("RIGHT" if lab == "R" else "LEFT") + (" FIST" if self.fist[lab] else " PALM" if self.palm[lab] else ""),
                                (wx - 30, min(h - 8, wy + 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 255) if lab == "R" else (255, 160, 0), 2)
            out = {"pinchR": False, "pinchL": False, "fistR": False, "fistL": False, "palmR": False, "palmL": False, "t": now}
            for lab in ("R", "L"):
                alive = now - self.last_seen[lab] < self.cfg["lost_timeout"] and self.smooth[lab] is not None
                out[lab] = self.smooth[lab] if alive else None
                if not alive:
                    self.smooth[lab] = None
                    self.pinch[lab] = False
                out["pinch" + lab] = self.pinch[lab] if alive else False
                out["fist" + lab] = self.fist[lab] if alive else False
                out["palm" + lab] = self.palm[lab] if alive else False
            self.sh.set_hands(out)

            n_fps += 1
            if now - t_fps >= 1.0:
                fps, n_fps, t_fps = n_fps / (now - t_fps), 0, now
            self.sh.cam.update(ok=True, fps=fps, msg="camera OK")
            canvas = self._compose(cv2, frame, out)
            cv2.imshow(win, canvas)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                self.sh.quit.set()
            elif k == ord("c"):
                self.sh.cmds.put("calibrate")
            elif k == ord("r"):
                self.sh.cmds.put("reset")
            elif k == ord("p"):
                self.sh.cmds.put("pause")
            elif k in (ord("e"), 32):
                self.sh.cmds.put("estop")
            elif k in (ord("+"), ord("=")):
                self.sh.cmds.put("sens+")
            elif k in (ord("-"), ord("_")):
                self.sh.cmds.put("sens-")
        if cap is not None:
            cap.release()
        hands.close()
        cv2.destroyAllWindows()

    def _compose(self, cv2, frame, hands):
        st = self.sh.get_status()
        h, w = frame.shape[:2]
        canvas = np.zeros((h + BAR_H, w, 3), np.uint8)
        canvas[:h] = frame
        font = cv2.FONT_HERSHEY_SIMPLEX
        x, y, z = st["target"]
        lines = [("X: %+.3f  Y: %+.3f  Z: %+.3f m" % (x, y, z - T), (80, 255, 80)),
                 ("GRIPPER: " + st["grip"], (0, 255, 255) if st["grip"] == "OPEN" else (80, 120, 255)),
                 ("TELEOP: " + ("ACTIVE" if st["active"] else "NO HANDS / HOLDING"), (80, 255, 80) if st["active"] else (0, 165, 255)),
                 ("RIGHT: %s   LEFT: %s" % ("TRACKED" if hands["R"] else "LOST", "TRACKED" if hands["L"] else "LOST"), (255, 255, 255)),
                 ("GESTURE R: %s  L: %s" % ("FIST" if hands["fistR"] else "PALM" if hands["palmR"] else "-", "FIST" if hands["fistL"] else "PALM" if hands["palmL"] else "-"), (255, 255, 255)),
                 ("FPS cam %.0f | sim %.0f   sens x%.1f" % (self.sh.cam["fps"], st["fps"], st["sens"]), (200, 200, 200))]
        for i, (t, c) in enumerate(lines):
            cv2.putText(canvas, t, (10, 22 + 22 * i), font, 0.55, (0, 0, 0), 3)
            cv2.putText(canvas, t, (10, 22 + 22 * i), font, 0.55, c, 1)
        t = st["text"]
        col = (0, 0, 255) if st["estop"] else ((0, 255, 0) if st["in_bin"] else (255, 255, 255))
        cv2.putText(canvas, t, (10, h - 12), font, 0.6, (0, 0, 0), 3)
        cv2.putText(canvas, t, (10, h - 12), font, 0.6, col, 1)
        self._draw_ui(cv2, canvas, st)
        return canvas

    def _draw_ui(self, cv2, canvas, st=None):
        h = canvas.shape[0] - BAR_H
        w = canvas.shape[1]
        st = st or self.sh.get_status()
        self.rects = []
        bx = 6
        for label, cmd in BTN:
            bw = 118 if len(label) > 2 else 40
            on = (cmd == "estop" and st["estop"]) or (cmd == "pause" and st["paused"])
            col = (0, 0, 200) if cmd == "estop" else (90, 90, 90)
            if on:
                col = (0, 120, 255)
            cv2.rectangle(canvas, (bx, h + 8), (bx + bw, h + BAR_H - 8), col, -1)
            cv2.rectangle(canvas, (bx, h + 8), (bx + bw, h + BAR_H - 8), (220, 220, 220), 1)
            cv2.putText(canvas, label, (bx + 8 if len(label) > 2 else bx + 12, h + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            self.rects.append((bx, h + 8, bx + bw, h + BAR_H - 8, cmd))
            bx += bw + 6

def run_app(cfg):
    shared = Shared()
    sim = Teleop(cfg)
    tracker = HandTracker(shared, cfg)
    tracker.start()
    from mujoco import viewer as mjv

    def on_key(keycode):
        c = chr(keycode).upper() if 0 < keycode < 256 else ""
        cmd = {"R": "reset", "P": "pause", "X": "estop", "C": "calibrate"}.get(c)
        if cmd:
            shared.cmds.put(cmd)
    try:
        v = mjv.launch_passive(sim.m, sim.d, key_callback=on_key)
    except TypeError:
        v = mjv.launch_passive(sim.m, sim.d)
    v.cam.azimuth, v.cam.elevation, v.cam.distance = 0, -52, 0.95
    v.cam.lookat[:] = [0.12, 0.05, T + 0.04]
    print("Viewer + webcam running.  FIST = auto pick + carry, OPEN PALM = drop.  Press Q to quit.")
    fps, n, t_fps = 0.0, 0, time.time()
    t_next = time.perf_counter()
    try:
        while v.is_running() and not shared.quit.is_set():
            while True:
                try:
                    sim.handle(shared.cmds.get_nowait())
                except queue.Empty:
                    break
            snap = shared.get_hands()
            sim.control(snap)
            sim.advance()
            n += 1
            now = time.time()
            if now - t_fps >= 1.0:
                fps, n, t_fps = n / (now - t_fps), 0, now
            st = sim.status(fps, snap["R"] is not None, snap["L"] is not None)
            shared.set_status(st)
            if hasattr(v, "set_texts"):
                x, y, z = st["target"]
                v.set_texts((mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             "TARGET X / Y / Z (m)\nGRIPPER\nHANDS\nFPS\nSTATUS",
                             "%+.3f  %+.3f  %+.3f\n%s\nR:%s  L:%s\n%.0f\n%s" % (
                                 x, y, z - T, st["grip"], "ok" if snap["R"] else "LOST", "ok" if snap["L"] else "LOST", fps, st["text"])))
            v.sync()
            t_next += sim.dt
            delay = t_next - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                t_next = time.perf_counter()
    finally:
        shared.quit.set()
        try:
            v.close()
        except Exception:
            pass
        tracker.join(timeout=2.0)

def selftest(cfg):
    sim = Teleop(cfg)

    def hands(fist=False, palm=False):
        return {"R": (0.5, 0.5), "L": None, "pinchR": False, "pinchL": False,
                "fistR": fist, "fistL": False, "palmR": palm, "palmL": False, "t": 0}

    def run(fist, palm, secs, until=None):
        for _ in range(int(secs / sim.dt)):
            sim.control(hands(fist, palm))
            sim.advance()
            if until and sim.auto == until:
                return True
        return False
    print("start cube", np.round(sim.cube_pos(), 3))
    run(False, False, 0.5)
    reached = run(True, False, 30.0, "wait")
    print("over bin  cube", np.round(sim.cube_pos(), 3), "TCP", np.round(sim.tcp_world(), 3))
    carried = reached and np.linalg.norm(sim.cube_pos()[:2] - np.array(BIN_POS)) < 0.03 and sim.cube_pos()[2] > T + 0.05
    run(False, False, 0.3)
    run(False, True, 1.0)
    for _ in range(int(15.0 / sim.dt)):
        sim.control(hands())
        sim.advance()
        if sim.auto is None:
            break
    run(False, False, 1.5)
    print("final     cube", np.round(sim.cube_pos(), 3), "in bin:", sim.cube_in_bin(), "stage:", sim.auto)
    ok = bool(carried and sim.cube_in_bin() and sim.auto is None)
    print("SELFTEST", "PASSED" if ok else "FAILED", "(carried=%s in_bin=%s)" % (carried, sim.cube_in_bin()))
    return ok

def main():
    cfg = load_cfg()
    if "--camera" in sys.argv:
        cfg["camera_index"] = int(sys.argv[sys.argv.index("--camera") + 1])
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest(cfg) else 1)
    run_app(cfg)

if __name__ == "__main__":
    main()
