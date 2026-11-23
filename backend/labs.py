"""Guided, auto-graded labs, challenges (leaderboards) and classes (instructor dashboard).

Grading never trusts the client: every check reads a value MEASURED by the simulator or by a trainer's own
evaluation (fixed test seeds), and the result row stores the number that earned the pass.

Identity: a signed-in user (session token) or an anonymous learner id that the browser keeps in localStorage.
"""
import secrets
import sqlite3
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.database import get_db

# --------------------------------------------------------------------------- storage
def init_tables() -> None:
    with get_db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS lab_progress (
            learner_id TEXT NOT NULL, name TEXT, lab_id TEXT NOT NULL, passed INTEGER NOT NULL DEFAULT 0,
            value REAL, detail TEXT, attempts INTEGER NOT NULL DEFAULT 0, first_passed_at REAL, updated_at REAL,
            PRIMARY KEY (learner_id, lab_id));
        CREATE TABLE IF NOT EXISTS lab_classes (
            code TEXT PRIMARY KEY, name TEXT NOT NULL, owner_id TEXT NOT NULL, owner_name TEXT, created_at REAL);
        CREATE TABLE IF NOT EXISTS lab_class_members (
            code TEXT NOT NULL, learner_id TEXT NOT NULL, name TEXT, joined_at REAL, PRIMARY KEY (code, learner_id));
        CREATE TABLE IF NOT EXISTS challenge_entries (
            challenge_id TEXT NOT NULL, learner_id TEXT NOT NULL, name TEXT, value REAL NOT NULL, detail TEXT,
            submitted_at REAL, PRIMARY KEY (challenge_id, learner_id));
        """)


init_tables()


# --------------------------------------------------------------------------- measured facts
def _ctx(engine, rosbridge=None) -> Dict[str, Any]:
    from backend import balance, scene_task, scene_vision
    from backend.imitation import lab as imitation
    return {"engine": engine, "balance": balance.trainer.status, "task": scene_task.trainer.status,
            "imitation": imitation, "vision": scene_vision.CTX, "rosbridge": rosbridge}


def _kind(gr) -> Optional[str]:
    if gr is None:
        return None
    n = {l.name for l in gr.links}
    return "humanoid" if "pelvis" in n else ("dog" if "fl_thigh" in n else ("arm" if gr.is_fixed_base else "robot"))


Check = Tuple[bool, Optional[float], str]


def c_physics(x) -> Check:
    e = x["engine"]
    if not e.project.robot_active or e.project.robot is None:
        return False, None, "Spawn the rover first (Scene > New, or ask the chat 'spawn a rover')."
    p = e.get_state().robot.position
    d = float(np.hypot(p[0], p[1]))
    return d >= 1.0, round(d, 2), f"Rover is {d:.2f} m from the origin (need at least 1.00 m). Drive it with W/A/S/D."


def c_joints(x) -> Check:
    e = x["engine"]
    gr = e.project.generic_robot
    if _kind(gr) != "arm":
        return False, None, "Spawn or import an arm first (chat: 'spawn a robot arm', or Robot Studio > URDF)."
    jp = e.get_state().joint_positions or {}
    moved = sum(1 for v in jp.values() if abs(v) >= 0.3)
    return moved >= 2, float(moved), f"{moved} joint(s) moved at least 0.3 rad (need 2). Use the joint sliders."


def c_balance(kind: str, target: float, gain: bool = False):
    def f(x) -> Check:
        b = x["balance"]
        ev = b.get("eval")
        if b.get("kind") != kind or not ev:
            return False, None, f"Train the {kind} in the Balance lab first (Spawn untrained {kind}, then Train)."
        if gain:
            g = ev["trained"] - ev["untrained"]
            return g >= target, round(g, 3), (f"Survival rose by {g * 100:.0f} points ({ev['untrained'] * 100:.0f}% to "
                                              f"{ev['trained'] * 100:.0f}%); need +{target * 100:.0f}.")
        return ev["trained"] >= target, round(ev["trained"], 3), (
            f"Trained survival under a {ev['push_newtons']:.0f} N push: {ev['trained'] * 100:.0f}% "
            f"(untrained {ev['untrained'] * 100:.0f}%); need {target * 100:.0f}%.")
    return f


def c_walk(speed: float, max_fall: float):
    def f(x) -> Check:
        t = x["task"]
        ev = (t.get("eval") or {}).get("trained")
        if t.get("task") != "walk" or not ev:
            return False, None, "Train a walk first (Train a skill > Walk forward > Train)."
        s, fr = ev.get("mean_speed_mps", 0.0), ev.get("fell_rate", 1.0)
        return (s >= speed and fr <= max_fall), round(s, 3), (
            f"Mean speed {s:.2f} m/s (need {speed:.2f}); fell in {fr * 100:.0f}% of tests (max {max_fall * 100:.0f}%).")
    return f


def c_imitation(stage: str, target: Optional[float] = None, need_user_demo: bool = False):
    def f(x) -> Check:
        im = x["imitation"]
        r = (im.status or {}).get("results") or {}
        if need_user_demo and im.sources.get("user", 0) < 1:
            return False, None, "Record at least one demo yourself (Imitation > Record me), then train again."
        if stage not in r:
            return False, None, "Run Imitation > Expert demos, then Train from demos."
        v = r[stage]["success_rate"]
        if target is None:   # did copying teach it anything? the tip must end clearly closer than untrained
            d, base = r[stage]["final_distance_m"], r.get("untrained", {}).get("final_distance_m", 1.0)
            return d <= 0.75 * base, round(d, 3), (f"Mean final tip distance {d * 100:.0f} cm vs untrained {base * 100:.0f} cm "
                                                   f"(need at most {0.75 * base * 100:.0f} cm).")
        return v >= target, round(v, 3), f"{stage.replace('_', ' ')} success {v * 100:.0f}% (need {target * 100:.0f}%)."
    return f


def c_photo(x) -> Check:
    v, t = x["vision"], x["task"]
    if not v.get("active"):
        return False, None, "Upload a photo first (Train a skill > Upload photo)."
    ev = (t.get("eval") or {}).get("trained")
    if t.get("task") not in ("reach", "go_to") or not ev:
        return False, None, f"Scene built ({len(v.get('objects', []))} objects). Now train a task on one of its objects."
    s = ev["success_rate"]
    return s > 0, round(s, 3), f"Task '{t.get('task')}' on '{t.get('target')}': success {s * 100:.0f}% (need above 0%)."


def c_ros(x) -> Check:
    rb = x["rosbridge"]
    if rb is None:
        return False, None, "ROS bridge is not running."
    st = rb.status()
    n_in = int(rb.stats.get("messages_in", 0))
    ok = st.get("clients", 0) > 0 and n_in > 0
    return ok, float(n_in), (f"{st.get('clients', 0)} ROS client(s) connected, {n_in} message(s) received. Connect Foxglove "
                             f"or roslibpy to {st.get('url')} and publish (e.g. /cmd_vel).")


def c_manual(x) -> Check:
    return False, None, "Capstone: describe your task and pass test, then ask your instructor to approve it."


LABS: List[Dict[str, Any]] = [
    dict(id="L01", title="Hello physics", level="beginner", robot="rover", concept="Simulation, forces",
         goal="Drive the rover at least 1 m from the start.",
         steps=["Spawn the rover (chat: 'spawn a rover').", "Press Play, then drive with W/A/S/D.",
                "Try changing gravity in the right panel and drive again."],
         hint="A rover is pushed by its wheels' friction against the ground; less friction means more sliding.",
         check=c_physics),
    dict(id="L02", title="Joints and kinematics", level="beginner", robot="arm", concept="Degrees of freedom",
         goal="Move at least 2 arm joints by 0.3 rad or more.",
         steps=["Spawn an arm (chat: 'spawn a robot arm') or import examples/demo_arm.urdf.",
                "Move the joint sliders and watch the end-effector pose.", "Check your work."],
         hint="Each revolute joint adds one degree of freedom; the tip pose is the result of all joint angles together.",
         check=c_joints),
    dict(id="L03", title="Untrained vs trained", level="beginner", robot="dog", concept="Reinforcement learning",
         goal="Train the robot dog to survive a 220 N push at least 50% of the time.",
         steps=["Balance lab > Robot dog > Spawn untrained dog.", "Push it: it falls.", "Train (Standard 250k).",
                "Push again, then check your work."],
         hint="PPO tries many small variations of the policy and keeps the ones that earn more reward (staying upright).",
         check=c_balance("dog", 0.5)),
    dict(id="L04", title="Walking with a rhythm", level="intermediate", robot="dog", concept="Gait generators, residual learning",
         goal="Walk at 0.5 m/s or faster with falls in under 10% of tests.",
         steps=["Train a skill > Walk forward (no photo needed).", "Train (600,000 steps is enough).", "Check your work."],
         hint="A fixed trot rhythm does most of the walking; the policy learns small corrections that keep it stable.",
         check=c_walk(0.5, 0.1)),
    dict(id="L05", title="Learning by copying", level="beginner", robot="arm", concept="Behaviour cloning",
         goal="After behaviour cloning, the arm tip must end at least 25% closer to the goal than the untrained arm.",
         steps=["Imitation > Expert demos (200).", "Train from demos.", "Compare the 'Behaviour cloning' row with 'Untrained'."],
         hint="Behaviour cloning is supervised learning: predict the teacher's action from what the robot sees.",
         check=c_imitation("behaviour_cloning")),
    dict(id="L06", title="The teacher corrects", level="intermediate", robot="arm", concept="Distribution shift, DAgger",
         goal="Reach at least 50% success (tip within 3 cm) after DAgger.",
         steps=["Imitation > Expert demos (200).", "Train from demos (DAgger runs 8 rounds).", "Check your work."],
         hint="A cloned policy drifts into states the teacher never showed. DAgger lets the student drive and the teacher label those states.",
         check=c_imitation("dagger", 0.5)),
    dict(id="L07", title="Show, don't tell", level="intermediate", robot="arm", concept="Human demonstrations",
         goal="Include your own recorded demo and still reach 50% success.",
         steps=["Imitation > Record me, move the arm tip with the sliders, Stop and save.", "Add expert demos and Train.",
                "Check your work."],
         hint="Your demo is recorded at 50 Hz as (observation, action) pairs, exactly like the expert's.",
         check=c_imitation("dagger", 0.5, need_user_demo=True)),
    dict(id="L08", title="Balance the humanoid", level="advanced", robot="humanoid", concept="Harder bodies, sample efficiency",
         goal="Raise the humanoid's push survival by at least 30 percentage points.",
         steps=["Balance lab > Humanoid > Spawn untrained.", "Train (try 500k steps).", "Check your work."],
         hint="Two legs give a smaller support area than four, so the policy must react faster and use its ankles and hips.",
         check=c_balance("humanoid", 0.3, gain=True)),
    dict(id="L09", title="Photo to simulation", level="intermediate", robot="any", concept="Perception to simulation",
         goal="Build a scene from your own photo and train a task in it with success above 0%.",
         steps=["Train a skill > Upload a photo (add real measurements if you know them).",
                "Pick 'Arm reach' or 'Walk to' and a target object, then Train.", "Check your work."],
         hint="Sizes from one photo are estimates: a real measurement in the box overrides the model's guess.",
         check=c_photo),
    dict(id="L10", title="ROS 2 integration", level="intermediate", robot="any", concept="Robotics middleware",
         goal="Connect a ROS client to the bridge and send at least one message.",
         steps=["Open Foxglove Studio > Rosbridge > ws://localhost:9090 (or use roslibpy).",
                "Subscribe to /joint_states, publish a /cmd_vel message.", "Check your work."],
         hint="rosbridge speaks ROS messages as JSON over a WebSocket, so any ROS tool can talk to the simulator.",
         check=c_ros),
    dict(id="L11", title="Capstone", level="advanced", robot="choice", concept="Integration",
         goal="Your own task, end to end, approved by your instructor.",
         steps=["Choose a robot and a task.", "Write down the measured pass test.", "Train, measure, and show your instructor."],
         hint="A good pass test is a number the simulator measures, not a feeling.", check=c_manual),
]
LAB_BY_ID = {l["id"]: l for l in LABS}

CHALLENGES = [
    dict(id="C01", title="Toughest dog", unit="% survival at 220 N", higher_is_better=True,
         rule="Balance-train the robot dog; your score is the measured survival rate.", lab="L03"),
    dict(id="C02", title="Fastest safe walker", unit="m/s", higher_is_better=True,
         rule="Train the dog to walk; score = mean speed, only if falls are under 10%.", lab="L04"),
    dict(id="C03", title="Best imitator", unit="% success", higher_is_better=True,
         rule="Train the arm from demonstrations; score = DAgger success rate (tip within 3 cm).", lab="L06"),
]
CH_BY_ID = {c["id"]: c for c in CHALLENGES}


def public_labs() -> List[Dict[str, Any]]:
    return [{k: v for k, v in l.items() if k != "check"} for l in LABS]


# --------------------------------------------------------------------------- progress
def progress(learner_id: str) -> Dict[str, Any]:
    with get_db() as c:
        rows = c.execute("SELECT * FROM lab_progress WHERE learner_id=?", (learner_id,)).fetchall()
    return {r["lab_id"]: dict(passed=bool(r["passed"]), value=r["value"], detail=r["detail"], attempts=r["attempts"],
                              first_passed_at=r["first_passed_at"]) for r in rows}


def check(learner_id: str, name: str, lab_id: str, engine, rosbridge=None) -> Dict[str, Any]:
    lab = LAB_BY_ID.get(lab_id)
    if lab is None:
        raise KeyError(lab_id)
    try:
        passed, value, detail = lab["check"](_ctx(engine, rosbridge))
    except Exception as e:  # noqa: BLE001
        passed, value, detail = False, None, f"Could not grade: {e}"
    now = time.time()
    with get_db() as c:
        old = c.execute("SELECT passed, first_passed_at FROM lab_progress WHERE learner_id=? AND lab_id=?",
                        (learner_id, lab_id)).fetchone()
        was = bool(old and old["passed"])
        first = (old["first_passed_at"] if old else None) or (now if passed else None)
        if was and not passed:          # a later failed check never erases an earned pass
            c.execute("UPDATE lab_progress SET attempts=attempts+1, updated_at=?, name=? WHERE learner_id=? AND lab_id=?",
                      (now, name, learner_id, lab_id))
        else:
            c.execute("""INSERT INTO lab_progress (learner_id, name, lab_id, passed, value, detail, attempts, first_passed_at, updated_at)
                         VALUES (?,?,?,?,?,?,1,?,?)
                         ON CONFLICT(learner_id, lab_id) DO UPDATE SET passed=excluded.passed, value=excluded.value,
                         detail=excluded.detail, attempts=lab_progress.attempts+1, first_passed_at=excluded.first_passed_at,
                         updated_at=excluded.updated_at, name=excluded.name""",
                      (learner_id, name, lab_id, int(passed), value, detail, first, now))
    return {"lab_id": lab_id, "passed": passed or was, "just_passed": passed and not was, "value": value, "detail": detail}


# --------------------------------------------------------------------------- challenges
def challenge_score(ch_id: str, engine) -> Tuple[Optional[float], str]:
    x = _ctx(engine)
    if ch_id == "C01":
        b = x["balance"]
        if b.get("kind") != "dog" or not b.get("eval"):
            return None, "Train the dog in the Balance lab first."
        return round(b["eval"]["trained"] * 100, 1), f"{b['eval']['trained'] * 100:.0f}% survival"
    if ch_id == "C02":
        ev = (x["task"].get("eval") or {}).get("trained")
        if x["task"].get("task") != "walk" or not ev:
            return None, "Train a walk first."
        if ev.get("fell_rate", 1) > 0.1:
            return None, f"Falls in {ev['fell_rate'] * 100:.0f}% of tests; must be under 10% to enter."
        return round(ev["mean_speed_mps"], 3), f"{ev['mean_speed_mps']:.2f} m/s, {ev['fell_rate'] * 100:.0f}% falls"
    if ch_id == "C03":
        r = (x["imitation"].status or {}).get("results") or {}
        if "dagger" not in r:
            return None, "Train the arm from demos first."
        return round(r["dagger"]["success_rate"] * 100, 1), f"{r['dagger']['success_rate'] * 100:.0f}% success"
    raise KeyError(ch_id)


def submit(ch_id: str, learner_id: str, name: str, engine) -> Dict[str, Any]:
    if ch_id not in CH_BY_ID:
        raise KeyError(ch_id)
    value, detail = challenge_score(ch_id, engine)
    if value is None:
        return {"status": "error", "details": detail}
    with get_db() as c:
        old = c.execute("SELECT value FROM challenge_entries WHERE challenge_id=? AND learner_id=?", (ch_id, learner_id)).fetchone()
        best = old is None or value > old["value"]
        if best:
            c.execute("""INSERT INTO challenge_entries (challenge_id, learner_id, name, value, detail, submitted_at)
                         VALUES (?,?,?,?,?,?) ON CONFLICT(challenge_id, learner_id) DO UPDATE SET name=excluded.name,
                         value=excluded.value, detail=excluded.detail, submitted_at=excluded.submitted_at""",
                      (ch_id, learner_id, name, value, detail, time.time()))
    return {"status": "success", "value": value, "new_best": best,
            "details": f"Submitted {detail}." + ("" if best else f" Your best ({old['value']}) is still higher.")}


def leaderboard(ch_id: str, class_code: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    q = "SELECT e.learner_id, e.name, e.value, e.detail, e.submitted_at FROM challenge_entries e"
    args: list = [ch_id]
    if class_code:
        q += " JOIN lab_class_members m ON m.learner_id = e.learner_id AND m.code = ?"
        args = [class_code, ch_id]
    q += " WHERE e.challenge_id = ? ORDER BY e.value DESC, e.submitted_at ASC LIMIT ?"
    with get_db() as c:
        rows = c.execute(q, (*args, limit)).fetchall()
    return [dict(rank=i + 1, **{k: r[k] for k in r.keys()}) for i, r in enumerate(rows)]


# --------------------------------------------------------------------------- classes
def create_class(name: str, owner_id: str, owner_name: str) -> Dict[str, Any]:
    name = (name or "").strip()[:80] or "My class"
    for _ in range(10):
        code = secrets.token_hex(3).upper()
        try:
            with get_db() as c:
                c.execute("INSERT INTO lab_classes VALUES (?,?,?,?,?)", (code, name, owner_id, owner_name, time.time()))
            return {"code": code, "name": name}
        except sqlite3.IntegrityError:
            continue
    raise RuntimeError("Could not allocate a class code.")


def join_class(code: str, learner_id: str, name: str) -> Dict[str, Any]:
    code = (code or "").strip().upper()
    with get_db() as c:
        cl = c.execute("SELECT * FROM lab_classes WHERE code=?", (code,)).fetchone()
        if cl is None:
            raise KeyError(code)
        c.execute("INSERT OR REPLACE INTO lab_class_members VALUES (?,?,?,?)", (code, learner_id, name, time.time()))
    return {"code": code, "name": cl["name"]}


def my_classes(learner_id: str) -> Dict[str, Any]:
    with get_db() as c:
        owned = [dict(r) for r in c.execute("SELECT code, name FROM lab_classes WHERE owner_id=?", (learner_id,))]
        joined = [dict(r) for r in c.execute(
            "SELECT c.code, c.name FROM lab_class_members m JOIN lab_classes c ON c.code=m.code WHERE m.learner_id=?",
            (learner_id,))]
    return {"teaching": owned, "enrolled": joined}


def dashboard(code: str, requester_id: str) -> Dict[str, Any]:
    with get_db() as c:
        cl = c.execute("SELECT * FROM lab_classes WHERE code=?", (code.upper(),)).fetchone()
        if cl is None:
            raise KeyError(code)
        if cl["owner_id"] != requester_id:
            raise PermissionError("Only the class instructor can view the dashboard.")
        members = [dict(r) for r in c.execute("SELECT learner_id, name FROM lab_class_members WHERE code=?", (cl["code"],))]
        prog = c.execute("""SELECT p.* FROM lab_progress p JOIN lab_class_members m ON m.learner_id=p.learner_id
                            WHERE m.code=?""", (cl["code"],)).fetchall()
    by: Dict[str, Dict[str, Any]] = {}
    for r in prog:
        by.setdefault(r["learner_id"], {})[r["lab_id"]] = dict(passed=bool(r["passed"]), value=r["value"],
                                                               attempts=r["attempts"], updated_at=r["updated_at"])
    rows = []
    for m in members:
        p = by.get(m["learner_id"], {})
        rows.append(dict(learner_id=m["learner_id"], name=m["name"], labs=p,
                         passed=sum(1 for v in p.values() if v["passed"]),
                         stuck=[k for k, v in p.items() if not v["passed"] and v["attempts"] >= 3]))
    per_lab = {l["id"]: sum(1 for r in rows if r["labs"].get(l["id"], {}).get("passed")) for l in LABS}
    return {"code": cl["code"], "name": cl["name"], "students": len(rows), "rows": rows, "passed_per_lab": per_lab,
            "labs": [{"id": l["id"], "title": l["title"]} for l in LABS]}


def class_csv(code: str, requester_id: str) -> str:
    d = dashboard(code, requester_id)
    ids = [l["id"] for l in d["labs"]]
    lines = ["name,learner_id,passed," + ",".join(ids)]
    for r in d["rows"]:
        cells = ["PASS" if r["labs"].get(i, {}).get("passed") else ("tried" if i in r["labs"] else "") for i in ids]
        nm = str(r["name"] or "").replace(",", " ")
        lines.append(f"{nm},{r['learner_id']},{r['passed']}," + ",".join(cells))
    return "\n".join(lines) + "\n"
