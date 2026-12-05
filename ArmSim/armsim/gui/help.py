"""In-app instructions: a collapsible 'How to use this tab' box per tab, and the User guide window."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from . import style

# key: (tab title, one-line purpose, [(section, what it does / how to use it), ...], tips)
HELP = {
    "build": (
        "Build",
        "Assemble your own arm from standard parts, CAD-style - no sketching. Pick joints and segments, then set "
        "their sizes and motors.",
        [
            ("Start from", "Load a ready-made style (industrial, humanoid, SCARA, simple 3-joint) or Blank and build "
                           "from there. Load replaces the current arm."),
            ("Add a part", "Joints move: Rotate turns around the arm's own length (base, forearm roll, wrist spin), "
                           "Up / down is a hinge (shoulder, elbow), Side to side is a hinge at 90° to it. Segments "
                           "are rigid: Straight tube, Offset bracket (steps sideways then forward), Bend / "
                           "L-bracket (a leg, a fixed bend, a second leg) and Custom (every field). New parts go "
                           "after the selected part."),
            ("Assembly", "The parts from the mount to the hand. Click one to edit it - it lights up blue in the 3D "
                         "view. ↑ ↓ reorder, Duplicate copies, Delete removes. The line underneath shows joints, "
                         "reach and moving mass."),
            ("Selected segment", "Length, diameter (0 = automatic), profile (round, square, tapered), side offsets, "
                                 "bend angle and direction, second leg, mass and colour. Only the fields the type "
                                 "uses are shown."),
            ("Selected joint", "Type, rest angle (where the slider reads 0°), limits, max speed, housing size and "
                               "colour. Motor: pick a catalogue motor or type your datasheet's torque, top speed, "
                               "mass and size. Gearbox: ratio, efficiency, mass. The result line shows the output "
                               "torque (motor × ratio × efficiency), the top speed it allows and whether it is "
                               "strong enough."),
            ("Motor check", "Needs = the worst gravity torque over thousands of poses with the active hand, times "
                            "the acceleration margin. Has = what the motor + gearbox deliver. Red means too weak. "
                            "Updates automatically shortly after each change; Run check does a finer pass."),
            ("Classic arms", "The classic industrial styles keep their segment-length editor in Setup (for the "
                             "exact analytic IK). Convert to parts turns them into an identical parts arm."),
        ],
        "Motor and gearbox values in the catalogue are typical figures - always enter your own datasheet numbers.",
    ),
    "train": (
        "Train",
        "Reinforcement learning: the arm teaches itself to reach targets by trial and error while you watch.",
        [
            ("1 · Task", "Reach a point (position only) or a pose (position + hand orientation), the tolerance "
                         "that counts as success, steps per attempt and the largest joint move per step. The "
                         "Jacobian hint gives the policy, for each joint, which way it moves the hand towards the "
                         "target - it learns far faster. Untick it to watch the network learn the arm's geometry "
                         "from scratch (needs many more steps)."),
            ("2 · Sim-to-real", "Domain randomisation: noise on the joint readings, on the actions, and random "
                                "link-length errors. Leave at 0 to learn fast; add some before using a policy on "
                                "the real arm."),
            ("3 · Algorithm", "Built-in PPO runs without extra installs. If Stable-Baselines3 is installed, its PPO "
                              "and SAC appear too (SAC is often more sample-efficient; try both). Train for = total "
                              "simulation steps."),
            ("4 · Train and watch", "Start trains in the background on a copy of the arm. The plots show the share "
                                    "of attempts that reached the target and the typical miss distance; the 3D "
                                    "view replays the newest policy trying to reach the green target."),
            ("5 · Use the policy", "Save / load policies, test them on 50 new targets, or let the policy drive "
                                   "the arm to the IK tab's target (the real arm follows if Mirror is on). The "
                                   "last trained policy also appears as the 'RL policy' solver in IK and Lab."),
        ],
        "Read docs/REINFORCEMENT_LEARNING.md for how it works, custom rewards, and running trained policies on "
        "the real arm.",
    ),
    "tracking": (
        "Tracking",
        "Compare how the real arm actually moved with what the simulation asked for, using the position "
        "reports from your microcontroller.",
        [
            ("Status", "Says whether the arm is connected, sending position reports and following (Mirror). "
                       "Turn on Position feedback in the Hardware tab; try Virtual arm (realistic) first."),
            ("Live plots", "Top: the chosen joint's simulated angle (orange) and real angle (dashed). Bottom: "
                           "distance between where the simulated and real hand are (mm). Compare against the "
                           "simulation pose or the last command actually sent."),
            ("Table", "Per joint: error now, RMS and max error over the window, lag (delay that best lines the "
                      "curves up) and load if the firmware sends L lines. Last row: hand position error."),
            ("3D view", "The orange ghost is the real arm. Paths draws the simulated (yellow) and real (orange) "
                        "hand paths so you can see where they differ."),
            ("Record & replay", "Record a session, save it as CSV, load it later, and replay it in 3D with the "
                                "slider - solid arm = simulation, ghost = real arm."),
            ("Test motion", "Runs a sine or step on one joint (or every joint in turn) around the current pose, "
                            "records it and reports error and lag - great for tuning drivers and spotting "
                            "backlash. Mirror must be on to move the real arm."),
        ],
        "Open-loop steppers only report the steps they were told to make. Add encoders on the joints to measure "
        "real motion (see the firmware example).",
    ),
    "view": (
        "3D view & toolbar",
        "Shows your arm, its hand, the IK target (green ball) and the tool centre point (TCP).",
        [
            ("Mouse", "Left-drag to orbit, mouse wheel to zoom, middle-drag (or Ctrl + left-drag) to pan."),
            ("Hand selector", "Swaps the end-effector. Each hand has its own TCP and mass, so IK targets and motor "
                              "torques update straight away."),
            ("Iso / Front / Side / Top", "Camera presets. Use them to get back to a sensible view."),
            ("Frames", "Draws the X (red), Y (green) and Z (blue) axes of every joint frame."),
            ("Labels", "Joint names, the TCP and the target written next to them in the view."),
            ("Trail", "Leaves a line behind the TCP so you can see the path a move takes."),
            ("Workspace", "A cloud of points the TCP can reach with your joint limits."),
            ("Red arm", "The arm turns red when a joint is outside its limits or part of it is below the floor."),
            ("E-STOP", "Stops every animation, the program and mirroring to the real arm (also Esc)."),
        ],
        "Click the 3D view, then use the arrow keys and PgUp/PgDn to jog the target; hold Shift to rotate.",
    ),
    "jog": (
        "Jog",
        "Move each joint by hand and read the result. This is forward kinematics: angles in, hand pose out.",
        [
            ("Joints", "One row per joint: drag the slider or type an angle. The range is the joint's limit. "
                       "The Torque column is the static gravity torque that joint's motor has to hold in this "
                       "pose (from the link and hand masses set in Robot setup)."),
            ("Home / Zero / Random", "Home goes to the saved home pose, Zero sets every joint to 0°, Random picks a "
                                     "random pose inside the limits. Set as home saves the current pose as home."),
            ("Hand / gripper", "Opens and closes the active hand (0 % open, 100 % closed). When the real arm is "
                               "connected and mirroring, the value is sent as a G command."),
            ("Tool centre point", "Live X, Y, Z (mm) and roll, pitch, yaw (°) of the TCP. Manipulability near 0 "
                                  "means a singularity: the arm has lost a direction of motion. Copy pose copies "
                                  "the angles and the 4×4 matrix; Use as IK target sends this pose to the IK tab."),
        ],
        "For builder arms, 0° on every joint is the home shape set by each joint's rest angle in Robot setup.",
    ),
    "ik": (
        "IK",
        "Inverse kinematics: give a hand pose, a solver finds the joint angles.",
        [
            ("Target pose", "Where the TCP should go: X, Y, Z in mm and roll, pitch, yaw in °. From current TCP "
                            "copies the arm's pose; Random reachable makes a target the arm can definitely reach."),
            ("Cartesian jog", "Moves the target by the chosen step (mm or °) and solves at once, so the arm "
                              "follows. Base frame moves along the world axes, Tool frame along the hand's own "
                              "axes - handy for approaching an object straight on."),
            ("Solver", "Pick an algorithm. DLS with restarts (the default) retries from random poses when it gets "
                       "stuck, so it reaches far targets but may pick a different arm configuration; plain "
                       "Damped least squares stays near the current pose. Your own files in the algorithms folder appear here; press Reload "
                       "(F5) after editing them, Folder opens that folder. Max iterations, tolerances and "
                       "damping are passed to every solver. Position only ignores the hand's orientation - "
                       "needed for arms with fewer than 6 joints. Seed sets where the search starts."),
            ("Solve ▶ Move", "Runs the solver and moves the arm. Animate motion moves smoothly within each "
                             "joint's speed; Live solves automatically whenever the target changes. Cycle "
                             "analytic solutions steps through every exact answer (elbow up/down, wrist flip) - "
                             "classic industrial style only."),
            ("Result", "Reached or not, the remaining position and angle error, iterations and time. The plot "
                       "shows the error per iteration on a log scale - the best way to see how your "
                       "algorithm converges."),
        ],
        "Fewer than 6 joints cannot reach every orientation - tick Position only for those arms.",
    ),
    "setup": (
        "Robot setup",
        "Everything about the arm except its parts: style, mount, classic segment lengths, hands, looks.",
        [
            ("Arm style", "Start from a ready-made design: industrial (classic or builder), humanoid 7- or "
                          "6-joint, desktop, or a simple 3-joint arm. Load style replaces the current arm; "
                          "everything can be edited afterwards."),
            ("Mount", "Where the first joint sits in the world and which way it faces. A humanoid shoulder "
                      "sits high and points down (roll 180°); an arm hung from a ceiling would be roll 180° "
                      "at a large Z."),
            ("Arm builder (old)", "Only for configs from an older version - they now open as parts in the Build tab. One row per joint, from the base outwards. Motion: twist turns around the link's "
                            "own length (like a forearm roll), bend is a hinge (like an elbow), swing is a hinge "
                            "at 90° to bend (like raising an arm sideways). Length is the link after the joint; "
                            "Side X / Side Y shift its end sideways. Rest angle sets the home shape, e.g. 90° "
                            "turns the next link at a right angle. Min/Max are the limits around that rest. "
                            "Thickness only changes the drawing (0 = automatic); mass feeds the torque numbers. "
                            "Add, duplicate, delete and reorder joints with the buttons."),
            ("Segment lengths & DH table", "Shown for the classic industrial styles instead of the builder: type "
                                           "the measured lengths, or edit the Denavit-Hartenberg table "
                                           "directly. Only these styles support the exact analytic solver."),
            ("Hands & tools", "Each hand's TCP offset from the flange (mm, °) and its mass. Kind sets how it is "
                              "drawn (claw, hand, custom or none). Active hand is the one fitted now."),
            ("Appearance", "Colours, link shape (round, tapered like a limb, or box like printed parts), joint "
                           "style (motor housings, ball joints or hidden) and overall thickness. Themes set "
                           "everything at once."),
            ("Motor torque check", "Samples thousands of poses and reports the worst static gravity torque per "
                                   "joint with the active hand. Add a 1.5-2× margin for acceleration."),
        ],
        "Changes apply instantly. Save the config (Ctrl+S) to keep them - calibration and appearance are saved too.",
    ),
    "program": (
        "Program",
        "Record a sequence of poses and play it back - the arm's 'animation' timeline.",
        [
            ("Waypoints", "+ Joint move records the current pose, reached with smooth joint interpolation. "
                          "+ Linear move records it as a straight-line move of the TCP (uses the selected IK "
                          "solver). Update overwrites the selected waypoint with the current pose; Go to moves "
                          "there; ↑ ↓ reorder; double-click also goes to a waypoint."),
            ("Selected waypoint", "Name, move type, duration of the move into this waypoint and the gripper "
                                  "closing. Fastest safe time sets the shortest duration that keeps every joint "
                                  "under its max speed; a warning shows if you set it faster."),
            ("Playback", "Play, Pause, Stop (Space toggles when the 3D view or the list has focus). Loop repeats "
                         "forever; Speed scales the whole program. If the real arm is mirroring, it follows."),
            ("File", "Save and open programs (.json). Export CSV writes the trajectory at 50 Hz with both "
                     "simulation angles and calibrated robot angles - stream it to the arm from your own code."),
        ],
        "Moves start with zero speed and acceleration (quintic profile), which is kind to gearboxes.",
    ),
    "lab": (
        "Lab",
        "Measure and train: compare IK algorithms fairly and export data for machine learning.",
        [
            ("Benchmark", "Tick solvers, choose the number of targets and where each solve starts: 'near' "
                          "(15° away, like live tracking), 'home' or 'random' (hardest). Every solver gets the "
                          "same reachable targets; the app measures the error itself, so results are fair. The "
                          "table shows success rate, median errors, iterations and time; the chart shows "
                          "success. Save trials CSV keeps every single result."),
            ("Training data", "Export FK dataset writes random joint angles and the TCP pose they produce - "
                              "training data for a neural-network IK. Inputs are the pose columns, outputs the "
                              "joint columns."),
            ("Reinforcement learning", "armsim.env.ArmReachEnv is a Gymnasium environment built from the same "
                                       "config. Copy the example code and run it with Stable-Baselines3. "
                                       "A trained model can be wrapped as an algorithm file to benchmark it and "
                                       "drive the arm with it."),
        ],
        "Use the same seed to rerun exactly the same targets after changing your algorithm.",
    ),
    "hardware": (
        "Hardware",
        "Connect the simulator to your real arm.",
        [
            ("Connection", "Dry run only logs what would be sent. Virtual arm (realistic) pretends to be a robot "
                           "with motor lag, backlash, gravity sag and sensor noise; (perfect) follows exactly - "
                           "test everything here first. USB serial talks to your controller; "
                           "pick the port and baud rate, then Connect."),
            ("Drive the arm", "Mirror sends every move you make in the simulator to the arm. Send rate is how "
                              "often; Speed limit caps each joint at a fraction of its max speed. Send pose once, "
                              "Home arm and Read position send single commands. The orange ghost shows where the "
                              "arm reports it is; Copy arm pose → sim moves the model to match."),
            ("Position feedback", "How the app gets the arm's real angles: ask with '?' at a set rate (works with "
                                  "any firmware that answers), or let the controller stream them with 'F hz'. "
                                  "Needed for the ghost and the Tracking tab."),
            ("Calibration", "Turns simulator angles into your firmware's angles: robot = direction × sim + "
                            "offset. Mirror at a low speed, move one joint, and flip its direction or set its "
                            "offset until model and arm agree. Saved with the robot config."),
            ("Console", "Every command and reply. Type a raw command (e.g. ? or G 50) and press Enter."),
            ("E-STOP", "Sends S, stops mirroring and all motion. It is not a safety device - wire a hardware "
                       "button that cuts motor power."),
        ],
        "The firmware folder has an Arduino sketch that speaks this protocol; set its steps per degree and limits.",
    ),
}

ORDER = ["view", "build", "setup", "jog", "ik", "program", "train", "lab", "hardware", "tracking"]


def section_html(key, title=True):
    name, intro, sections, tip = HELP[key]
    rows = "".join(f"<tr><td style='padding:3px 10px 3px 0; vertical-align:top; white-space:nowrap;'>"
                   f"<b style='color:{style.ACCENT}'>{s}</b></td><td style='padding:3px 0'>{d}</td></tr>"
                   for s, d in sections)
    head = f"<h3 style='margin:0'>{name}</h3>" if title else ""
    return (f"{head}<p style='margin:4px 0 8px 0'>{intro}</p><table>{rows}</table>"
            f"<p style='color:{style.MUTED}; margin-top:8px'>Tip: {tip}</p>")


class HelpBox(QtWidgets.QFrame):
    """Collapsible 'How to use this tab' box placed at the top of a tab."""

    def __init__(self, key, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("helpbox")
        self.setStyleSheet(f"#helpbox {{ background: #2b2620; border: 1px solid #5a4630; border-radius: 6px; }}")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        self.btn = QtWidgets.QToolButton()
        self.btn.setCheckable(True)
        self.btn.setStyleSheet(f"QToolButton {{ border: none; color: {style.ACCENT}; font-weight: 700; }}")
        self.btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.body = QtWidgets.QLabel(section_html(key, title=False))
        self.body.setWordWrap(True)
        self.body.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.btn)
        lay.addWidget(self.body)
        settings = QtCore.QSettings("ArmSim", "ArmSim")
        expanded = settings.value(f"help_open/{key}", True, type=bool)
        self.btn.toggled.connect(self._toggle)
        self.btn.setChecked(expanded)
        self._toggle(expanded)

    def _toggle(self, on):
        self.body.setVisible(on)
        self.btn.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
        self.btn.setText(f"How to use the {HELP[self.key][0]} tab" + ("" if on else "   (click to show)"))
        QtCore.QSettings("ArmSim", "ArmSim").setValue(f"help_open/{self.key}", on)


class GuideDialog(QtWidgets.QDialog):
    """Help > User guide: every tab's instructions in one window."""

    def __init__(self, parent=None, start="view"):
        super().__init__(parent)
        self.setWindowTitle("ArmSim user guide")
        self.resize(900, 620)
        lay = QtWidgets.QHBoxLayout(self)
        self.list = QtWidgets.QListWidget()
        self.list.setMaximumWidth(200)
        for k in ["start"] + ORDER:
            it = QtWidgets.QListWidgetItem("Getting started" if k == "start" else HELP[k][0])
            it.setData(QtCore.Qt.UserRole, k)
            self.list.addItem(it)
        self.text = QtWidgets.QTextBrowser()
        self.text.setOpenExternalLinks(True)
        lay.addWidget(self.list)
        lay.addWidget(self.text, 1)
        self.list.currentRowChanged.connect(self.show_page)
        keys = ["start"] + ORDER
        self.list.setCurrentRow(keys.index(start) if start in keys else 0)

    def show_page(self, row):
        k = self.list.item(row).data(QtCore.Qt.UserRole)
        if k == "start":
            self.text.setHtml(START_HTML)
        else:
            self.text.setHtml(section_html(k))


START_HTML = f"""
<h3>Getting started</h3>
<ol>
<li><b>Build</b> - start from a style or Blank, add joints and segments, set their lengths, diameters and
motors until it matches your design. The motor check tells you if a joint is too weak.</li>
<li><b>Setup</b> - mount position, hands (TCP and mass) and looks.</li>
<li><b>Jog</b> - move the joints and check the limits and motor torques look right.</li>
<li><b>IK</b> - set targets, try the solvers, and watch the convergence plot.</li>
<li><b>Your algorithm</b> - copy <code>algorithms/my_ik_template.py</code>, edit it, press <b>F5</b>.</li>
<li><b>Program</b> - record waypoints and play them back.</li>
<li><b>Lab</b> - benchmark algorithms and export training data.</li>
<li><b>Train</b> - let the arm learn to reach with reinforcement learning, and watch it in 3D.</li>
<li><b>Hardware</b> - test with the Virtual arm, then connect the real one and calibrate.</li>
<li><b>Tracking</b> - see how the real arm moves compared with the simulation.</li>
</ol>
<h3>Keyboard</h3>
<table>
<tr><td><b>Esc</b></td><td>E-STOP</td></tr>
<tr><td><b>F1</b></td><td>this guide</td></tr>
<tr><td><b>F5</b></td><td>reload algorithms</td></tr>
<tr><td><b>Arrows, PgUp/PgDn</b></td><td>jog the target (3D view focused); Shift rotates</td></tr>
<tr><td><b>Enter</b></td><td>solve IK and move (3D view focused)</td></tr>
<tr><td><b>Space</b></td><td>play / pause the program (3D view or waypoint list focused)</td></tr>
<tr><td><b>Ctrl+O / Ctrl+S</b></td><td>open / save the robot config</td></tr>
</table>
<h3>Units</h3>
<p>The interface uses millimetres and degrees. Your algorithms receive metres and radians.</p>
<p style='color:{style.MUTED}'>Each tab also has a "How to use this tab" box at the top - click its title to hide or show it.</p>
"""
