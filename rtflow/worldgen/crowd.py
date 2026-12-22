"""Traffic proposals on the roads of the layout, accepted only after continuous clearance checks."""
import numpy as np

from . import STEP_MS, DT
from .generate import scripted


def speed(rng, law):
    for _ in range(10000):
        v = rng.normal(law["mean"], law["sd"])
        if 0 < v <= law.get("cap", np.inf):
            return v/(3.6 if law["unit"] == "km/h" else 1)
    raise ValueError("empty speed distribution")


def line(start, direction, v, duration):
    t = np.arange(duration//STEP_MS+1)*DT
    vx, vy = np.array(direction)*v
    p = np.column_stack([start[0]+vx*t, start[1]+vy*t, np.zeros_like(t)])
    return dict(position=p, velocity=np.broadcast_to([vx, vy, 0.], p.shape),
                yaw=np.full_like(t, np.arctan2(direction[1], direction[0])), yaw_rate=np.zeros_like(t))


def streets(layout):
    ua = layout["user_area"]
    for i, (x, y, w, h) in enumerate(ua["roads"]):
        axis = int(h > w)
        along, across = (y, x) if axis else (x, y)
        ends = ua["modelled_area"]["xy"[axis]]
        low, high = ua["modelled_area"]["yx"[axis]]
        if low <= across <= high:
            a, b = max(ends[0], along-max(w, h)/2), min(ends[1], along+max(w, h)/2)
            if a < b:
                yield i, axis, a, b, across, min(w, h)/2


def through(b, cfg, kind, v, ue):
    rng = b.rng
    roads = list(streets(b.clear.layout))
    i, axis, lo, hi, center, half = roads[rng.integers(len(roads))]
    sign = rng.choice([-1, 1])
    margin = {"car": 2.6, "pedestrian": .5, "cyclist": 1.0}[kind]
    if kind == "pedestrian":
        sw = b.clear.layout["user_area"]["sidewalk_width_m"]
        lane = rng.choice([-1, 1])*(half+rng.uniform(.8, sw-.5))
    else:
        offset = half/2 if kind == "car" else half-.65
        lane = (1 if axis else -1)*sign*offset
    available = hi-lo-2*margin
    if available < v*b.duration/1000 and (ue or kind == "pedestrian"):
        return None
    active = min(b.duration, int(.9*available/v/DT)*STEP_MS)
    if active < min(b.duration, cfg["min_active_ms"]):
        return None
    if available >= v*b.duration/1000:
        active = b.duration
    start = int(rng.integers((b.duration-active)//STEP_MS+1))*STEP_MS
    s = rng.uniform(lo+margin, hi-margin-active*v/1000)
    if sign < 0:
        s += active*v/1000
    origin = [s, center+lane][::1-2*axis]
    return start, line(origin, [sign, 0][::1-2*axis], v, active), dict(road=i)


def crossing(b, cfg, v, index):
    """Approach the main road from the east, wait at the curb, then cross."""
    rng = b.rng
    law = cfg["wait"]
    stop = int(rng.choice(law["seconds"], p=law["probability"]))*1000
    ramp = law["ramp_ms"]
    x0, x1 = cfg["cross_x_m"]
    y = cfg["cross_y_m"][index % len(cfg["cross_y_m"])]
    travel = int(np.ceil(((x0-x1)/v+ramp/2000)/DT))*STEP_MS
    turn = cfg["turn_ms"]
    room = b.duration-travel-stop-ramp-turn
    if room < STEP_MS:
        return None
    approach = min(cfg["approach_ms"], room)
    start = int(rng.integers((room-approach)//STEP_MS+1))*STEP_MS
    t = approach+ramp
    end = t+stop+travel
    dx = v*ramp/2000
    # Round distance up to the nearest tick, keeping the cruise velocity exact.
    wp = [[0, x0+dx+v*approach/1000, y, v, 180],
          [approach, x0+dx, y, v, 180], [t, x0, y, 0, 180], [t+stop, x0, y, 0, 180],
          [t+stop+ramp, x0-dx, y, v, 180], [end, x0+dx-v*travel/1000, y, v, 180]]
    tr = scripted(dict(waypoints=wp), end)
    # Turn onto the west sidewalk. Zero yaw rate at both ends joins straight motion.
    u = np.arange(0, turn+1, STEP_MS)/turn
    angle = -np.sign(y)*np.pi/2
    yaw = np.pi+angle*u**2*(3-2*u)
    vel = v*np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)])
    disp = np.cumsum(.5*DT*(vel[:-1]+vel[1:]), axis=0)
    tr["position"] = np.vstack([tr["position"], tr["position"][-1]+disp])
    tr["velocity"] = np.vstack([tr["velocity"], vel[1:]])
    tr["yaw"] = np.r_[tr["yaw"], yaw[1:]]
    tr["yaw_rate"] = np.r_[tr["yaw_rate"], (angle*6*u*(1-u)*1000/turn)[1:]]
    return start, tr, dict(wait_ms=stop, stop_ms=start+t)


def standing(b, cfg, index):
    rng = b.rng
    label = list(cfg["standing_sites"])[index % len(cfg["standing_sites"])]
    sites = cfg["standing_sites"][label]
    x, y, w, d = sites[rng.integers(len(sites))]
    p = rng.uniform([x, y], [x+w, y+d])
    theta = rng.uniform(-np.pi, np.pi)
    return 0, line(p, [np.cos(theta), np.sin(theta)], 0, b.duration), dict(site=label)


def populate(b, cfg):
    rng = b.rng
    xmin, ymin, width, length = cfg["section_xywh_m"]
    area = width*length
    space = cfg["space_m2"][cfg["level"]]
    nlocal = round(area/space)
    first_id = len(b.agents)
    first_ue = len(b.ues)
    road_km = sum(hi-lo for _, _, lo, hi, _, _ in streets(b.clear.layout))/1000
    counts = {kind: round(density*road_km) for kind, density in cfg["agents_per_road_km"].items()}
    if any(n < 0 for n in counts.values()):
        raise ValueError("negative population")
    nwalk = counts["pedestrian"]-nlocal-cfg["crossings"]
    if nwalk < 0:
        raise ValueError("insufficient pedestrians for the requested section and crossings")
    attempts = 0

    def insert(kind, route, index, proposal, ue=False):
        nonlocal attempts
        for attempt in range(2000):
            attempts += 1
            # Resample geometry first. Otherwise long trips lose more speed draws to collisions.
            if attempt % 50 == 0:
                v = 0 if kind == "standing" else speed(rng, cfg["speeds"][kind])
            trial = proposal(v)
            if trial is None:
                continue
            start, tr, extra = trial
            x, y = tr["position"][0, :2]
            if route != "section" and start == 0 and xmin <= x <= xmin+width and ymin <= y <= ymin+length:
                continue
            spec = {"class": kind, "asset_id": cfg["assets"][kind], "carries_ue": ue, "start_ms": start,
                    "info": dict(route=route, cruise_mps=v, **extra)}
            if b.add(spec, tr) is None:
                return
        raise ValueError(f"could not place {kind} {route} {index} after 2000 proposals")

    # Put faster walkers in front within each stream so the section starts at its requested density.
    lanes = cfg["streams"]
    for lane in range(lanes):
        n = len(range(lane, nlocal, lanes))
        if not n:
            continue
        vs = sorted([speed(rng, cfg["speeds"]["pedestrian"]) for _ in range(n)], reverse=True)
        x = xmin+(lane+.5)*width/lanes
        for j, v in enumerate(vs):
            y = ymin+(j+rng.uniform(.25, .75))*length/n
            spec = {"class": "pedestrian", "asset_id": cfg["assets"]["pedestrian"],
                    "carries_ue": len(b.agents)-first_id < cfg["ue_counts"]["section"],
                    "info": dict(route="section", cruise_mps=v, road=0)}
            attempts += 1
            reason = b.add(spec, line([x, y], [0, -1], v, b.duration))
            if reason:
                raise ValueError(f"section blocked by {reason}")

    for j in range(cfg["crossings"]):
        insert("pedestrian", "crossing", j, lambda v: crossing(b, cfg, v, j))
    for j in range(counts["standing"]):
        insert("standing", "standing", j, lambda v: standing(b, cfg, j), j < cfg["ue_counts"]["standing"])
    for kind, n in [("car", counts["car"]), ("cyclist", counts["cyclist"]), ("pedestrian", nwalk)]:
        for j in range(n):
            ue = j < cfg["ue_counts"].get(kind, 0)
            insert(kind, "through", j, lambda v: through(b, cfg, kind, v, ue), ue)
    if len(b.ues)-first_ue != sum(cfg["ue_counts"].values()):
        raise ValueError("UE quotas exceed available agents")
    return dict(section=dict(level=cfg["level"], area_m2=area, pedestrians=nlocal), proposals=attempts)
