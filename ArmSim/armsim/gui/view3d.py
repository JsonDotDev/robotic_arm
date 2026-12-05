"""3D view of the arm (pyqtgraph OpenGL)."""
from __future__ import annotations

from collections import deque

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.opengl import shaders
from PySide6 import QtCore, QtGui, QtWidgets

# Studio-style lighting (key light from the upper left + fill + ambient), relative to the camera,
# so light colours read as light from every angle. Same inputs as pyqtgraph's 'shaded' shader.
shaders.ShaderProgram("armlit", [
    shaders.VertexShader("""
        uniform mat4 u_mvp;
        uniform mat3 u_normal;
        attribute vec4 a_position;
        attribute vec3 a_normal;
        attribute vec4 a_color;
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            v_normal = normalize(u_normal * a_normal);
            v_color = a_color;
            gl_Position = u_mvp * a_position;
        }
    """),
    shaders.FragmentShader("""
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            vec3 n = normalize(v_normal);
            float key = max(dot(n, normalize(vec3(-0.5, 0.7, 0.6))), 0.0);
            float fill = max(dot(n, normalize(vec3(0.6, -0.2, 0.8))), 0.0);
            float rim = pow(1.0 - abs(n.z), 3.0);
            vec3 rgb = v_color.rgb * (0.32 + 0.62 * key + 0.25 * fill) + vec3(0.10) * rim;
            gl_FragColor = vec4(min(rgb, vec3(1.0)), v_color.a);
        }
    """),
])
SHADER = "armlit"

LINK_COLOR = (0.95, 0.96, 1.0, 1.0)
JOINT_COLOR = (0.94, 0.55, 0.16, 1.0)
WARN_COLOR = (0.93, 0.30, 0.30, 1.0)
HILITE = (0.25, 0.85, 1.0, 1.0)
TOOL_COLOR = (0.35, 0.75, 0.95, 1.0)
BASE_COLOR = (0.30, 0.33, 0.38, 1.0)
AXIS_COLORS = [(1, 0.3, 0.3, 1), (0.35, 0.9, 0.4, 1), (0.35, 0.55, 1, 1)]


def capped_cylinder(cols=28, top=1.0) -> gl.MeshData:
    """Unit cylinder (radius 1 at z=0, `top` at z=1) with end caps. Caps have their own
    vertices so the sides shade smoothly and the caps stay flat."""
    th = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    ring = np.stack([np.cos(th), np.sin(th)], 1)
    bot_ring = np.c_[ring, np.zeros(cols)]
    top_ring = np.c_[ring * top, np.ones(cols)]
    verts = np.vstack([bot_ring, top_ring, bot_ring, top_ring, [[0, 0, 0], [0, 0, 1]]])
    faces = []
    c0, c1 = 4 * cols, 4 * cols + 1
    for i in range(cols):
        j = (i + 1) % cols
        faces += [[i, j, cols + i], [j, cols + j, cols + i],                 # side
                  [c0, 2 * cols + j, 2 * cols + i], [c1, 3 * cols + i, 3 * cols + j]]   # caps
    return gl.MeshData(vertexes=verts.astype(np.float32), faces=np.array(faces, dtype=np.int32))


def capped_cone(top=0.72, cols=28) -> gl.MeshData:
    """Unit tapered tube: radius 1 at z=0, `top` at z=1, with end caps."""
    return capped_cylinder(cols, top)


def unit_box() -> gl.MeshData:
    """Box with x, y in [-1, 1] and z in [0, 1]."""
    v = np.array([[x, y, z] for z in (0, 1) for y in (-1, 1) for x in (-1, 1)], dtype=np.float32)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    md = gl.MeshData(vertexes=v, faces=np.array(f, dtype=np.int32))
    return md


CYL = capped_cylinder()
MESHES = {"round": CYL, "tapered": capped_cone(), "box": unit_box()}
SPHERE = gl.MeshData.sphere(rows=14, cols=20)


def hex_rgba(h, a=1.0):
    c = QtGui.QColor(h)
    return (c.redF(), c.greenF(), c.blueF(), a)


def seg_transform(p0, p1, r) -> pg.Transform3D | None:
    d = np.asarray(p1) - np.asarray(p0)
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return None
    tr = pg.Transform3D()
    tr.translate(*map(float, p0))
    z = d / L
    axis = np.cross([0, 0, 1], z)
    s = np.linalg.norm(axis)
    ang = np.degrees(np.arctan2(s, z[2]))
    if s < 1e-9:
        axis, ang = np.array([1.0, 0, 0]), (180.0 if z[2] < 0 else 0.0)
    else:
        axis = axis / s
    tr.rotate(ang, *map(float, axis))
    tr.scale(r, r, L)
    return tr


def sphere_transform(p, r) -> pg.Transform3D:
    tr = pg.Transform3D()
    tr.translate(*map(float, p))
    tr.scale(r, r, r)
    return tr


def axes_lines(T, length):
    o = T[:3, 3]
    pts, cols = [], []
    for k in range(3):
        pts += [o, o + T[:3, k] * length]
        cols += [AXIS_COLORS[k]] * 2
    return pts, cols


class LabelOverlay(QtWidgets.QWidget):
    """Text labels drawn over the 3D view (projected 3D points)."""

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.items = []     # (xyz, text, QColor)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground)
        self.font = QtGui.QFont()
        self.font.setPointSize(9)
        self.font.setBold(True)

    def paintEvent(self, ev):
        if not self.items:
            return
        v = self.view
        vp = (0, 0, v.width(), v.height())
        m = v.projectionMatrix(vp, vp) * v.viewMatrix()
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.TextAntialiasing)
        p.setFont(self.font)
        for xyz, text, col in self.items:
            q = m.map(QtGui.QVector3D(*map(float, xyz)))
            if abs(q.z()) > 1:
                continue
            x, y = (q.x() + 1) / 2 * self.width(), (1 - q.y()) / 2 * self.height()
            p.setPen(QtGui.QColor(0, 0, 0, 170))
            p.drawText(QtCore.QPointF(x + 7, y + 1), text)
            p.setPen(col)
            p.drawText(QtCore.QPointF(x + 6, y), text)
        p.end()


class View3D(gl.GLViewWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.setBackgroundColor(QtGui.QColor("#15171b"))
        self.show_frames = False
        self.show_trail = False
        self.show_workspace = False
        self.show_labels = True
        self.trail = deque(maxlen=3000)
        self._pools = {}
        self.scale = 0.6

        self.grid = gl.GLGridItem()
        self.grid.setColor((255, 255, 255, 28))
        self.addItem(self.grid)
        self.world_axes = gl.GLLinePlotItem(mode="lines", width=2, antialias=True)
        self.addItem(self.world_axes)
        self.base_item = gl.GLMeshItem(meshdata=CYL, smooth=True, shader=SHADER, color=BASE_COLOR)
        self.addItem(self.base_item)
        self.base_bar = gl.GLMeshItem(meshdata=CYL, smooth=True, shader=SHADER, color=BASE_COLOR)
        self.addItem(self.base_bar)

        self.ws_item = gl.GLScatterPlotItem(size=2.5, pxMode=True, color=(0.35, 0.75, 0.95, 0.25))
        self.ws_item.setGLOptions("translucent")
        self.ws_item.setVisible(False)
        self.addItem(self.ws_item)

        self.frames_item = gl.GLLinePlotItem(mode="lines", width=2, antialias=True)
        self.addItem(self.frames_item)
        self.tool_item = gl.GLLinePlotItem(mode="lines", width=6, antialias=True, color=TOOL_COLOR)
        self.addItem(self.tool_item)
        self.tcp_axes = gl.GLLinePlotItem(mode="lines", width=3, antialias=True)
        self.addItem(self.tcp_axes)

        self.target_sphere = gl.GLMeshItem(meshdata=SPHERE, smooth=True, shader=SHADER,
                                           color=(0.36, 0.79, 0.55, 0.9))
        self.addItem(self.target_sphere)
        self.target_axes = gl.GLLinePlotItem(mode="lines", width=2, antialias=True)
        self.addItem(self.target_axes)

        self.trail_item = gl.GLLinePlotItem(mode="line_strip", width=2, antialias=True,
                                            color=(0.95, 0.75, 0.3, 0.8))
        self.trail_item.setGLOptions("translucent")
        self.addItem(self.trail_item)

        self.real_trail = deque(maxlen=3000)
        self.real_trail_item = gl.GLLinePlotItem(mode="line_strip", width=3, antialias=True,
                                                 color=(1.0, 0.45, 0.1, 0.95))
        self.real_trail_item.setGLOptions("translucent")
        self.addItem(self.real_trail_item)
        self.ghost_item = gl.GLLinePlotItem(mode="line_strip", width=12, antialias=True,
                                            color=(1.0, 0.45, 0.1, 0.45))
        self.ghost_item.setGLOptions("translucent")
        self.ghost_item.setVisible(False)
        self.addItem(self.ghost_item)

        self.overlay = LabelOverlay(self)
        self.reset_camera("iso")

        state.robotChanged.connect(self.on_robot_changed)
        state.qChanged.connect(self.refresh)
        state.targetChanged.connect(self.refresh_target)
        state.gripperChanged.connect(self.refresh)
        state.feedbackChanged.connect(self.refresh_ghost)
        state.selectionChanged.connect(self.refresh)
        self.on_robot_changed()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.overlay.resize(self.size())

    def paintGL(self, *args, **kwargs):
        super().paintGL(*args, **kwargs)
        if not getattr(self, "_in_overlay", False):   # keep labels glued to the camera
            self._in_overlay = True
            self.overlay.update()
            self._in_overlay = False

    # ------------------------------------------------------------------ camera
    def reset_camera(self, view="iso"):
        m = self.state.robot.mount_xyz
        s = max(self.scale, m[2] * 1.3)
        center = QtGui.QVector3D(0.22 * self.scale, m[1] * 0.5, max(0.28 * s, m[2] * 0.55))
        presets = {"iso": (1.35, 20, -50), "front": (1.35, 4, -90), "side": (1.35, 4, 0), "top": (1.6, 89, -90)}
        dist, elev, az = presets.get(view, presets["iso"])
        self.setCameraPosition(pos=center, distance=dist * s, elevation=elev, azimuth=az)

    # ------------------------------------------------------------------ helpers
    def _pool(self, kind, i, color):
        pool = self._pools.setdefault(kind, [])
        mesh = SPHERE if kind == "sphere" else MESHES.get(kind.split("_")[-1], CYL)
        while len(pool) <= i:
            item = gl.GLMeshItem(meshdata=mesh, smooth=kind != "link_box", shader=SHADER, color=color)
            self.addItem(item)
            pool.append(item)
        item = pool[i]
        item.setColor(color)
        item.setVisible(True)
        return item

    def _hide_from(self, kind, i):
        for item in self._pools.get(kind, [])[i:]:
            item.setVisible(False)

    # ------------------------------------------------------------------ updates
    def on_robot_changed(self):
        r = self.state.robot
        if r.model == "parts":
            reach = sum(p.path_length() for p in r.parts if not p.is_joint)
        elif r.model == "chain":
            reach = sum(float(np.linalg.norm([j.side_x, j.side_y, j.length])) for j in r.joints)
        else:
            reach = sum(abs(j.a) + abs(j.d) for j in r.joints)
        reach += float(np.linalg.norm(r.tool.xyz))
        self.scale = max(reach, 0.15)
        s = self.scale
        self.grid.setSize(2.4 * s, 2.4 * s)
        sp = 0.05 if s > 0.4 else 0.02
        self.grid.setSpacing(sp, sp)
        L = 0.12 * s
        self.world_axes.setData(pos=np.array([[0, 0, 0], [L, 0, 0], [0, 0, 0], [0, L, 0], [0, 0, 0], [0, 0, L]]),
                                color=np.array([AXIS_COLORS[0]] * 2 + [AXIS_COLORS[1]] * 2 + [AXIS_COLORS[2]] * 2))
        self.link_r = 0.03 * s
        self.draw_base()
        if r is not getattr(self, "_last_robot", None):   # a different arm was loaded: re-frame it
            self._last_robot = r
            self.reset_camera("iso")
        self.clear_trails()
        if self.show_workspace:
            self.compute_workspace()
        self.refresh()
        self.refresh_target()
        self.refresh_ghost()

    def draw_base(self):
        """Pedestal on the floor; for a raised mount (e.g. a humanoid shoulder) a stand + bar."""
        r = self.state.robot
        col = hex_rgba(r.appearance.get("base_color", "#4a505a"))
        self.base_item.setColor(col)
        self.base_bar.setColor(col)
        m = r.mount_xyz
        if m[2] > 0.05:
            stand_r = 1.3 * self.link_r
            self.base_item.setTransform(seg_transform([0, 0, 0], [0, 0, m[2]], stand_r))
            tr = seg_transform([0, 0, m[2]], m, stand_r * 0.6) if np.linalg.norm(m[:2]) > 1e-3 else None
            self.base_bar.setVisible(tr is not None)
            if tr is not None:
                self.base_bar.setTransform(tr)
        else:
            j0 = r.joints[0] if r.n else None
            if j0 is None:
                h = 0.03
            elif r.model == "parts":
                h = 0.02
            elif r.model == "chain":
                h = max(j0.length * 0.35, 0.02) if j0.motion == "twist" else 0.02
            else:
                h = max(j0.d * 0.35, 0.02)
            self.base_item.setTransform(seg_transform(m, m + r.base_T[:3, 2] * h, 2.6 * self.link_r))
            self.base_bar.setVisible(False)

    def chain_points(self, frames, q):
        """The arm's centre line (for the feedback ghost)."""
        r = self.state.robot
        if r.model == "parts":
            geo, flange = r.part_geometry(q)
            pts = [r.base_T[:3, 3]]
            for g in geo:
                pts += [g[3]] if g[0] == "joint" else list(g[2][1:])
            return pts + [flange[:3, 3], frames[-1][:3, 3]]
        pts = [frames[0][:3, 3]]
        for i in range(r.n):
            pts += r.link_points(i, frames, q)[1:]
        return pts + [frames[-1][:3, 3]]

    def refresh(self, *_):
        st, r = self.state, self.state.robot
        q = st.q
        if len(q) != r.n:
            return
        frames = r.fk_all(q)
        app = r.appearance
        warn = not r.within_limits(q) or r.below_floor(q)
        link_col = WARN_COLOR if warn else hex_rgba(app.get("link_color", "#eef0f5"))
        joint_col = hex_rgba(app.get("joint_color", "#f08c2a"))
        shape = app.get("shape", "round")
        jstyle = app.get("joint_style", "housing")
        kscale = float(app.get("thickness_scale", 1.0))
        lkind = f"link_{shape}"
        radii = [1.0, 1.0, 0.85, 0.72, 0.62, 0.55] + [0.5] * 60
        cnt = {}

        def use(kind, color):
            i = cnt.get(kind, 0)
            cnt[kind] = i + 1
            return self._pool(kind, i, color)

        labels = []
        if r.model == "parts":
            self.draw_parts(q, use, labels, warn, link_col, joint_col, shape, jstyle, kscale, radii)
        else:
            axes = r.joint_axes(frames)
            for i, j in enumerate(r.joints):
                rad = (j.thickness / 2 if j.thickness > 0 else self.link_r * radii[i]) * kscale
                o, z = axes[i]
                if jstyle == "housing":
                    hous = 1.25 * rad
                    tr = seg_transform(o - z * hous, o + z * hous, rad * 1.35)
                    if tr is not None:
                        use("joint_round", joint_col).setTransform(tr)
                elif jstyle == "ball":
                    use("sphere", joint_col).setTransform(sphere_transform(o, rad * 1.18))
                pts = r.link_points(i, frames, q)
                for a, b in zip(pts[:-1], pts[1:]):
                    tr = seg_transform(a, b, rad)
                    if tr is not None:
                        use(lkind, link_col).setTransform(tr)
                        if shape != "box":
                            end_r = rad * (0.72 if shape == "tapered" else 1.0)
                            use("sphere", link_col).setTransform(sphere_transform(b, end_r))
                if self.show_labels:
                    labels.append((o + np.array([0, 0, rad * 1.6]), self.joint_tag(j, i),
                                   QtGui.QColor(240, 190, 130)))
        for kind in self._pools:
            self._hide_from(kind, cnt.get(kind, 0))

        # frames
        if self.show_frames:
            pts, cols = [], []
            for T in frames[:-1]:
                p, c = axes_lines(T, 0.07 * self.scale)
                pts += p
                cols += c
            self.frames_item.setData(pos=np.array(pts), color=np.array(cols))
            self.frames_item.setVisible(True)
        else:
            self.frames_item.setVisible(False)
        p, c = axes_lines(frames[-1], 0.08 * self.scale)
        self.tcp_axes.setData(pos=np.array(p), color=np.array(c))

        self.draw_tool(frames[-2], frames[-1])
        if self.show_labels:
            labels.append((frames[-1][:3, 3], f"TCP · {r.tool.name}", QtGui.QColor(120, 200, 245)))
            if self.state.show_target:
                labels.append((self.state.target[:3, 3], "target", QtGui.QColor(110, 210, 150)))
        # things at the same spot (a spherical wrist, TCP on target) share one label
        merged = []
        for pos, text, col in labels:
            for k, (p2, t2, c2) in enumerate(merged):
                if np.linalg.norm(pos - p2) < 0.04 * self.scale:
                    sep = " · " if (len(t2) > 3 or len(text) > 3) else "·"
                    merged[k] = (p2, f"{t2}{sep}{text}", c2)
                    break
            else:
                merged.append((pos, text, col))
        self.overlay.items = merged
        self.overlay.update()

        if self.show_trail:
            self.trail.append(frames[-1][:3, 3].copy())
            if len(self.trail) > 1:
                self.trail_item.setData(pos=np.array(self.trail))
            self.trail_item.setVisible(True)
        else:
            self.trail_item.setVisible(False)

    @staticmethod
    def joint_tag(j, i):
        first = j.name.split()[0] if j.name.split() else ""
        return first if (first[:1] in "Jj" and first[1:].isdigit()) else f"J{i + 1}"

    def draw_parts(self, q, use, labels, warn, link_col, joint_col, shape, jstyle, kscale, radii):
        """CAD-style arms: every part drawn with its own diameter, profile and colour."""
        r, sel = self.state.robot, self.state.selected_part
        kinds = {"round": "link_round", "square": "link_box", "box": "link_box", "tapered": "link_tapered"}
        geo, _ = r.part_geometry(q)
        ji = 0
        for g in geo:
            k = g[1]
            p = r.parts[k]
            chosen = k == sel
            if g[0] == "joint":
                ji, o, z = g[2], g[3], g[4]
                j = p.joint
                diam = p.diameter or (j.motor_diam * 1.15 if j.motor_diam > 0 else 2.7 * self.link_r * radii[ji])
                rad = diam / 2 * kscale
                col = HILITE if chosen else (hex_rgba(p.color) if p.color else joint_col)
                if jstyle == "ball":
                    use("sphere", col).setTransform(sphere_transform(o, rad))
                elif jstyle == "housing" or chosen:
                    half = (p.length if p.length > 0 else max(j.motor_len, diam * 0.8)) / 2 * kscale
                    tr = seg_transform(o - z * half, o + z * half, rad)
                    if tr is not None:
                        use("joint_round", col).setTransform(tr)
                if self.show_labels:
                    labels.append((o + np.array([0, 0, rad * 1.3]), self.joint_tag(j, ji),
                                   QtGui.QColor(120, 220, 255) if chosen else QtGui.QColor(240, 190, 130)))
            else:
                pts = g[2]
                diam = p.diameter or 2 * self.link_r * radii[min(ji, len(radii) - 1)]
                rad = diam / 2 * kscale
                shp = shape if p.shape == "auto" else p.shape
                col = HILITE if chosen else (WARN_COLOR if warn else (hex_rgba(p.color) if p.color else link_col))
                for a, b in zip(pts[:-1], pts[1:]):
                    tr = seg_transform(a, b, rad)
                    if tr is not None:
                        use(kinds.get(shp, "link_round"), col).setTransform(tr)
                        if shp not in ("square", "box"):
                            use("sphere", col).setTransform(
                                sphere_transform(b, rad * (0.72 if shp == "tapered" else 1.0)))
                if chosen and self.show_labels and len(pts) > 1:
                    labels.append(((pts[0] + pts[-1]) / 2 + np.array([0, 0, rad * 1.5]), p.label(),
                                   QtGui.QColor(120, 220, 255)))

    def draw_tool(self, F, T):
        r, g = self.state.robot, self.state.gripper / 100.0
        tool = r.tool
        Lt = float(np.linalg.norm(tool.xyz)) or 0.05
        segs = []
        if tool.kind == "claw":
            w = 0.036 * (1 - g) + 0.006
            base = 0.35 * Lt
            segs += [[-0.035, 0, base], [0.035, 0, base], [0, 0, 0], [0, 0, base]]
            for sgn in (-1, 1):
                segs += [[sgn * 0.035, 0, base], [sgn * w, 0, base + 0.25 * Lt],
                         [sgn * w, 0, base + 0.25 * Lt], [sgn * w, 0, Lt * 1.05]]
        elif tool.kind == "hand":
            k = Lt / 0.15
            palm = [[-0.04, 0, 0.02], [0.04, 0, 0.02], [0.04, 0, 0.09], [-0.04, 0, 0.09]]
            for a in range(4):
                segs += [palm[a], palm[(a + 1) % 4]]
            segs += [[0, 0, 0], [0, 0, 0.02]]
            curl = np.radians(80) * g
            for x in (-0.03, -0.01, 0.01, 0.03):
                p = np.array([x, 0, 0.09])
                ang = 0.0
                for seg_len in (0.028, 0.022, 0.018):
                    ang += curl
                    nxt = p + seg_len * np.array([0, np.sin(ang), np.cos(ang)])
                    segs += [p.tolist(), nxt.tolist()]
                    p = nxt
            p = np.array([0.04, 0, 0.035])
            ang = 0.0
            for seg_len in (0.03, 0.025):
                ang += curl * 0.8
                nxt = p + seg_len * np.array([np.cos(0.6) * np.cos(ang), np.sin(ang), np.sin(0.6) * np.cos(ang)])
                segs += [p.tolist(), nxt.tolist()]
                p = nxt
            segs = [list(np.array(s) * k) for s in segs]
        else:
            segs += [[0, 0, 0], list(tool.xyz)]
        if not segs:
            self.tool_item.setVisible(False)
            return
        P = np.array(segs, dtype=float)
        P = (F[:3, :3] @ P.T).T + F[:3, 3]
        self.tool_item.setData(pos=P)
        self.tool_item.setVisible(True)

    def refresh_target(self, *_):
        T = self.state.target
        self.target_sphere.setTransform(sphere_transform(T[:3, 3], 0.012 * self.scale))
        p, c = axes_lines(T, 0.06 * self.scale)
        self.target_axes.setData(pos=np.array(p), color=np.array(c))
        self.target_sphere.setVisible(self.state.show_target)
        self.target_axes.setVisible(self.state.show_target)
        if self.show_labels and hasattr(self, "link_r"):
            self.refresh()

    def refresh_ghost(self, *_):
        q = self.state.feedback_q
        if q is None or not self.state.show_ghost:
            self.ghost_item.setVisible(False)
            return
        if len(q) != self.state.robot.n:
            self.ghost_item.setVisible(False)
            return
        frames = self.state.robot.fk_all(q)
        pts = self.chain_points(frames, q)
        self.ghost_item.setData(pos=np.array(pts))
        self.ghost_item.setVisible(True)
        if self.show_trail:
            self.real_trail.append(frames[-1][:3, 3].copy())
            if len(self.real_trail) > 1:
                self.real_trail_item.setData(pos=np.array(self.real_trail))
        self.real_trail_item.setVisible(self.show_trail and len(self.real_trail) > 1)

    def compute_workspace(self, n=6000):
        r = self.state.robot
        rng = np.random.default_rng(0)
        pts = np.array([r.fk(r.random_q(rng))[:3, 3] for _ in range(n)])
        pts = pts[pts[:, 2] > -1e-3]
        self.ws_item.setData(pos=pts)
        self.ws_item.setVisible(True)

    def set_workspace(self, on):
        self.show_workspace = on
        if on:
            self.compute_workspace()
        else:
            self.ws_item.setVisible(False)

    def clear_trails(self):
        self.trail.clear()
        self.real_trail.clear()
        self.trail_item.setVisible(False)
        self.real_trail_item.setVisible(False)

    def set_trail(self, on):
        self.show_trail = on
        self.clear_trails()
        self.refresh()

    def set_frames(self, on):
        self.show_frames = on
        self.refresh()

    def set_labels(self, on):
        self.show_labels = on
        self.refresh()
