"""Frozen formula and validated online edits, generalized to square grids."""
import json
from pathlib import Path
import numpy as np
from scipy.special import logit,expit
from scipy.ndimage import label,binary_dilation,uniform_filter,maximum_filter,gaussian_filter,distance_transform_edt,convolve
from skimage.morphology import skeletonize
from common import keys,number

def physical_density(model,x):
    return model.physical(x)

def calibrate(model, field, alpha=1.):
    field = np.asarray(field, dtype=float)
    if field.shape != (len(model.cells),) or not np.isfinite(field).all():
        raise ValueError('Invalid decoded field')
    if not np.isfinite(alpha) or not 0 <= alpha <= 2:
        raise ValueError('alpha must be in [0,2]')
    lo, hi = -float(np.max(np.abs(alpha*field)))-50, float(np.max(np.abs(alpha*field)))+50
    xmin = model.config.xmin
    for _ in range(120):
        mid = (lo+hi)/2
        x = xmin+(1-xmin)*expit(alpha*field+mid)
        volume = model.physical(x).mean()
        if abs(volume-model.target) < 1e-11:
            return x
        if volume > model.target:
            hi = mid
        else:
            lo = mid
    raise ValueError('Physical volume cannot be calibrated')


OPS = ("probability", "smooth", "backbone", "branches", "gap", "uniform", "contrast")
LIMITS = {"b": (-6, 6), "k": (-6, 6), "contrast": (-0.5, 1), "uniform": (0, 0.5)}


def formula(f):
    keys(f, ("a", "b", "k", "ops"))
    if (
        not isinstance(f["a"], list)
        or len(f["a"]) != 3
        or not isinstance(f["ops"], list)
        or len(f["ops"]) > 7
    ):
        raise ValueError("Design schema")
    for x in f["a"]:
        number(x, 0.001, 1)
    for key in ("b", "k"):
        number(f[key], *LIMITS[key])
    used = set()
    for op in f["ops"]:
        keys(op, ("name", "amount"))
        name = op["name"]
        if name not in OPS or name in used:
            raise ValueError("Invalid operator")
        used.add(name)
        number(op["amount"], *LIMITS.get(name, (0, 1)))
        if not op["amount"]:
            raise ValueError("Zero operator")
    if len(set(f["a"])) == 1 and not f["b"] and not f["k"] and not used:
        raise ValueError("Trivial initializer")
    return f


def canonical(f):
    from fractions import Fraction

    w = [Fraction(str(x)) for x in f["a"]]
    return dict(
        a=[str(x / sum(w)) for x in w],
        b=float(f["b"]),
        k=float(f["k"]),
        ops=[[q["name"], float(q["amount"])] for q in f["ops"]],
    )


SOURCES=('island','fringe')
TARGETS=('gap','thin')
CAP=.25
ACTIONS=('global','structure','transfer')
SIDE=64

def grid(a):
    return a.reshape(SIDE, SIDE, order="F")[::-1]

def adjacent(xy):
    x, y = np.rint(np.asarray(xy) * SIDE).astype(int).tolist()
    return [
        (i, j) for i in (y - 1, y) for j in (x - 1, x) if 0 <= i < SIDE and 0 <= j < SIDE
    ]

def connected(p, rho):
    regions, _ = label(grid(rho) >= 0.5)

    def ids(xy):
        return {regions[i, j] for i, j in adjacent(xy)} - {0}

    anchors = set().union(*(ids(xy) for xy in p["support_xy"]))
    return {k for k, xy in enumerate(p["load_xy"]) if ids(xy) & anchors}

def regions(p, rho, refs=()):
    a = grid(rho)
    solid = a >= 0.5
    components, n = label(solid)
    sizes = np.bincount(components.ravel(), minlength=n + 1)
    anchor = np.zeros_like(solid)
    for point in p["load_xy"] + p["support_xy"]:
        for z in adjacent(point):
            anchor[z] = True
    protected = binary_dilation(anchor, iterations=2)
    fixed = np.unique(components[protected])
    island = solid & (sizes[components] <= 96) & ~np.isin(components, fixed)
    if n:
        island &= components != 1 + sizes[1:].argmax()
    # A gap has opposing solid ends along the same line, within three cells.
    pad = np.pad(solid, 3)
    gap = np.zeros_like(solid)
    for i, j in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        left, right = [
            np.logical_or.reduce(
                [
                    pad[3 + s * d * i : (SIDE+3) + s * d * i, 3 + s * d * j : (SIDE+3) + s * d * j]
                    for d in (1, 2, 3)
                ]
            )
            for s in (-1, 1)
        ]
        gap |= left & right
    gap &= ~solid & (a >= 0.08)
    width = uniform_filter(solid.astype(float), 5, mode="constant")
    ratio = width / np.maximum(maximum_filter(width, 9), 0.01)
    thin = (
        binary_dilation(solid)
        & (ratio < 0.72)
        & (a >= 0.25)
        & (a < 0.8)
        & ~gap
        & ~island
    )
    fringe = (
        (a >= 0.08) & (a < 0.38) & ~binary_dilation(solid, iterations=2) & ~gap & ~thin
    )
    rows = []
    masks = {}

    def add(kind, mask, role):
        idx = grid(np.arange((SIDE*SIDE)))[mask]
        key = f"R{len(rows) + 1}"
        masks[key] = idx
        rows.append(
            dict(
                id=key,
                kind=kind,
                role=role,
                area=len(idx),
                density=round(float(a[mask].mean()), 4),
                width_ratio=round(float(ratio[mask].mean()), 3),
                solid_votes=sum(int(r[idx].mean() >= 0.5) for r in refs)
                if len(refs)
                else None,
            )
        )

    add("anchor", protected, "protect")
    for kind, mask in zip(SOURCES + TARGETS, (island, fringe, gap, thin)):
        groups, num = label(mask & ~protected)
        areas = np.bincount(groups.ravel())
        for i in sorted(range(1, num + 1), key=lambda i: -areas[i])[:4]:
            if areas[i] >= 3:
                add(kind, groups == i, "source" if kind in SOURCES else "target")
    return rows, masks

def validate(item, rows, rules):
    if item == {"action": "keep", "moves": []}:
        return item
    fields = {"action", "moves"} | ({"rule_id"} if rules is not None else set())
    if (
        not isinstance(item, dict)
        or set(item) != fields
        or item["action"] != "transfer"
        or not isinstance(item["moves"], list)
        or not 1 <= len(item["moves"]) <= 3
    ):
        raise ValueError("Invalid action")
    rule = None
    if rules is not None:
        rule = next((r for r in rules if r["id"] == item["rule_id"]), None)
        if not rule:
            raise ValueError("Unknown rule")
    by_id = {r["id"]: r for r in rows}
    used = set()
    for move in item["moves"]:
        if not isinstance(move, dict) or set(move) != {"source", "target", "fraction"}:
            raise ValueError("Invalid move")
        for role in ("source", "target"):
            k = move[role]
            if (
                k in used
                or k not in by_id
                or by_id[k]["role"] != role
                or (rule and by_id[k]["kind"] != rule[role])
            ):
                raise ValueError("Region mismatch")
            used.add(k)
        f = move["fraction"]
        if type(f) not in (int, float) or not 0 < f <= (rule["cap"] if rule else CAP):
            raise ValueError("Fraction out of range")
    return item

def transfer(m, p, x, masks, item):
    y = x.copy()
    for move in item["moves"]:
        s, t = masks[move["source"]], masks[move["target"]]
        available = x[s] - m.config.xmin
        space = 1 - x[t]
        mass = min(available.sum() * move["fraction"], space.sum())
        if mass <= 1e-10:
            raise ValueError("Empty move")
        y[s] -= mass * available / available.sum()
        y[t] += mass * space / space.sum()
    if abs(y.sum() - x.sum()) > 1e-8:
        raise ValueError("Mass balance")
    # Recalibrate on edited cells only. The density filter is linear.
    before = physical_density(m, x)
    error = m.target - physical_density(m, y).mean()
    room = np.where(y != x, 1 - y if error > 0 else y - m.config.xmin, 0.0)
    if abs(error) > 1e-12:
        scale = physical_density(m, room).mean()
        if scale <= abs(error):
            raise ValueError("Volume capacity")
        y += error / scale * room
    y = np.clip(y, m.config.xmin, 1.0)
    after = physical_density(m, y)
    moved = float(np.abs(after - before).sum() / (2 * before.sum()))
    if (
        not np.all(np.isfinite(after))
        or after.min() < -1e-10
        or after.max() > 1 + 1e-10
        or abs(after.mean() - m.target) > 1e-8
        or not 1e-10 < moved <= 0.03
    ):
        raise ValueError("Volume, bounds or movement")
    if not connected(p, before) <= connected(p, after) or np.any(
        after[masks["R1"]] < before[masks["R1"]] - 1e-9
    ):
        raise ValueError("Connectivity or protected density")
    return y, moved

def payload(p, rows, rules):
    force = np.sum(p["forces"], axis=0)
    size = np.linalg.norm(force)
    data = dict(
        volume_fraction=p["volume_fraction"],
        load_count=len(p["load_xy"]),
        support_count=len(p["support_xy"]),
        resultant_direction=(force / size).round(5).tolist() if size > 1e-10 else None,
        regions=rows,
    )
    if rules is not None:
        data["rules"] = rules
    return data

def directions(p, rho, rows, masks):
    """Aggregate geometric evidence locally. No coordinates leave the host."""


    xy = np.column_stack((np.arange((SIDE*SIDE)) // SIDE, (SIDE-1) - np.arange((SIDE*SIDE)) % SIDE)) + 0.5
    corridor = np.zeros((SIDE*SIDE), bool)
    axes = []
    for start in p["load_xy"]:
        for end in p["support_xy"]:
            v = SIDE * (np.asarray(end) - start)
            if v @ v < 1e-10:
                continue
            axes.append(v / np.linalg.norm(v))
            rel = xy - SIDE * np.asarray(start)
            gap = rel - np.clip(rel @ v / (v @ v), 0, 1)[:, None] * v
            corridor |= np.linalg.norm(gap, axis=1) <= 3
    force = np.sum(p["forces"], axis=0)
    size = np.linalg.norm(force)
    force_bridge = np.zeros((SIDE*SIDE), bool)
    path_bridge = np.zeros((SIDE*SIDE), bool)
    padded = np.pad(grid(rho), 4)
    for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        unit = np.array([dx, dy]) / np.hypot(dx, dy)
        sides = [
            np.maximum.reduce(
                [
                    padded[
                        4 + s * d * dy : (SIDE+4) + s * d * dy,
                        4 + s * d * dx : (SIDE+4) + s * d * dx,
                    ]
                    for d in range(1, 5)
                ]
            )
            for s in [-1, 1]
        ]
        both = np.minimum(*sides)[::-1].ravel(order="F")
        if size > 1e-10 and abs(unit @ force / size) >= np.cos(np.pi / 6):
            force_bridge |= both >= 0.5
        if any(abs(unit @ v) >= np.cos(np.pi / 6) for v in axes):
            path_bridge |= both >= np.maximum(0.5, rho + 0.03)
    for q in rows:
        idx = masks[q["id"]]
        for name, mask in [
            ("corridor_share", corridor),
            ("force_bridge_share", force_bridge),
            ("path_bridge_share", path_bridge),
        ]:
            q[name] = round(float(mask[idx].mean()), 3)

def shield(m, rows, masks):
    protected = np.zeros((SIDE*SIDE))
    protected[masks["R1"]] = 1.0
    influence = np.asarray(m.H.T @ protected).ravel()
    for q in rows:
        if q["role"] == "source" and np.any(influence[masks[q["id"]]] > 0):
            q["role"] = "protect"

def flat(a):
    return a[::-1].ravel(order="F")

def skeleton(rho):
    solid = grid(rho) >= 0.5
    bones = skeletonize(np.ascontiguousarray(solid))
    branches = bones & (
        convolve(bones.astype(int), np.ones((3, 3)), mode="constant") >= 4
    )
    return flat(bones), flat(branches), flat(distance_transform_edt(solid) * 2)

def bins(refs):
    votes = (refs >= 0.5).sum(0)
    level = np.digitize(refs.mean(0), [0.2, 0.5, 0.8])
    return votes * 4 + level

def shape_fields(p, refs):
    med = np.median(refs, axis=0)
    bones, branches, width = skeleton(med)
    rows, masks = regions(p, med, refs)
    gap = np.zeros((SIDE*SIDE))
    for q in rows:
        if q["kind"] == "gap":
            gap[masks[q["id"]]] = 1
    return dict(
        bins=bins(refs),
        backbone=flat(binary_dilation(grid(bones))).astype(float),
        branches=flat(binary_dilation(grid(branches), iterations=2)).astype(float),
        gap=gap,
        width=width,
    )

def design(m, x, refs, shape, table, f):
    med = np.median(refs, axis=0)
    w = np.array(f["a"])[:, None] * np.exp(f["k"] * refs - f["b"] * abs(refs - med))
    y = (w * x).sum(0) / w.sum(0)

    def logits(a):
        return logit(np.clip(a, m.config.xmin, 1 - m.config.xmin))

    for op in f["ops"]:
        name, t = op["name"], op["amount"]
        if name == "contrast":
            y = calibrate(m, logits(y), 1 + t)
            continue
        if name == "uniform":
            z = m.target
        elif name == "smooth":
            z = flat(gaussian_filter(grid(y), 1.0))
        elif name == "probability":
            z = np.asarray(table)[shape["bins"]]
        else:
            z = y + (1 - y) * shape[name]
        y = (1 - t) * y + t * z
    return calibrate(m, logits(y))

def augment(data, masks, m, p, x, refs):
    shape = shape_fields(p, refs)
    active = [
        op["name"]
        for op in data["formula"]["ops"]
        if op["name"] in ("backbone", "branches", "gap")
    ]
    for row in data["regions"]:
        cells = masks[row["id"]]
        row["enhanced_share"] = round(
            sum(any(shape[k][i] > 0 for k in active) for i in cells) / len(cells), 5
        )
        row["enhanced_by"] = [k for k in active if shape[k][cells].any()]
        row["capacity"] = round(
            float(
                (
                    (x[cells] - m.config.xmin)
                    if row["role"] == "source"
                    else (1 - x[cells])
                ).sum()
            ),
            7,
        )

def options(data):
    candidates = []
    audit = []
    rows = data["regions"]
    for allow in data["rules"]:
        if allow["mode"] != "allow":
            continue

        def choices(side):
            if not allow[side]:
                return [None]
            return [
                r
                for r in rows
                if r["role"] == side
                and r["kind"] == allow[side]
                and r["capacity"] > 1e-10
            ]

        related = [
            r
            for r in data["rules"]
            if r["mode"] != "allow"
            and all(r[k] == allow[k] for k in ("action", "source", "target"))
        ]
        for src in choices("source"):
            for tgt in choices("target"):
                env = {k: data.get(k) for k in COMMON}
                for side, row in [("source", src), ("target", tgt)]:
                    if row:
                        env.update({side + "_" + k: row.get(k) for k in LOCAL})

                def hit(q):
                    return all(
                        env[k] is not None and OPS[op](env[k], v)
                        for k, op, v in q["conditions"]
                    )

                if not hit(allow):
                    continue
                matches = [q for q in related if hit(q)]
                missing = any(
                    env[k] is None for q in related for k, _, _ in q["conditions"]
                )
                veto = [q["id"] for q in matches if q["mode"] == "veto"]
                limits = [q for q in matches if q["mode"] == "limit"]
                option = dict(
                    rule_id=allow["id"],
                    action=allow["action"],
                    source=src and src["id"],
                    target=tgt and tgt["id"],
                    cap=min([allow["cap"]] + [q["cap"] for q in limits]),
                )
                audit.append(
                    dict(
                        **option,
                        veto=veto,
                        limits=[q["id"] for q in limits],
                        missing=missing,
                    )
                )
                if not veto and not missing:
                    candidates.append(option)
    return candidates, audit

def bound(item, data):
    if "rules" not in data or item["action"] == "keep":
        return
    paths = (
        [(q["source"], q["target"], q["fraction"]) for q in item["moves"]]
        if item["action"] == "transfer"
        else [(None, item["target"], 0)]
    )
    for s, t, amount in paths:
        match = next(
            (
                q
                for q in data["eligible"]
                if (q["rule_id"], q["action"], q["source"], q["target"])
                == (item["rule_id"], item["action"], s, t)
            ),
            None,
        )
        if match is None or max(abs(item["shift"]), amount) > match["cap"]:
            raise ValueError(
                "Vetoed, out of scope or above effective cap. Choose keep if uncertain."
            )
        if item["action"] == "structure":
            return match["cap"]

def describe(m, p, x, refs, f, rules):
    rho = physical_density(m, x)
    rows, masks = regions(p, rho, refs)
    shield(m, rows, masks)
    directions(p, rho, rows, masks)
    data = payload(p, rows, rules)
    data.update(
        spread=float(np.ptp(refs, axis=0).mean()),
        gray=float(((rho > 0.1) & (rho < 0.9)).mean()),
        gap_count=sum(q["kind"] == "gap" for q in rows),
        thin_count=sum(q["kind"] == "thin" for q in rows),
        formula=f,
    )
    augment(data, masks, m, p, x, refs)
    return data, masks

def validate_edit(item, data):
    if item == {"action": "keep"}:
        return item
    rules = data.get("rules")
    keys(
        item,
        ["action", "shift", "target", "moves"]
        + (["rule_id"] if rules is not None else []),
    )
    a = item["action"]
    if a not in ACTIONS:
        raise ValueError("Edit type")
    rule = None
    if rules is not None:
        rule = next((q for q in rules if q["id"] == item["rule_id"]), None)
        if not rule or rule["action"] != a or rule["mode"] != "allow":
            raise ValueError(
                "Unknown rule ID, mismatched action or trigger outside interval. Use keep if unavailable"
            )
    cap = min(0.1, rule["cap"]) if rule else 0.1
    number(item["shift"], -cap, cap)
    if a != "global" and item["shift"] and rules is not None:
        caps = [q["cap"] for q in data["eligible"] if q["action"] == "global"]
        if not caps or abs(item["shift"]) > min(caps):
            raise ValueError("No matching global allowance. Set shift to zero.")
    if a == "transfer":
        obj = {k: v for k, v in item.items() if k not in ("shift", "target")}
        validate(obj, data["regions"], rules)
    elif item["moves"] != []:
        raise ValueError("Unexpected moves")
    if a == "structure":
        if not any(
            q["id"] == item["target"]
            and q["role"] == "target"
            and (not rule or rule["target"] == q["kind"])
            for q in data["regions"]
        ):
            raise ValueError("Invalid structural target")
    elif item["target"] is not None:
        raise ValueError("Unexpected target")
    if a == "global" and not item["shift"]:
        raise ValueError("Empty adjustment")
    bound(item, data)
    return item

def remap(ids, old, old_masks, new, new_masks):
    result = {}
    for k in ids:
        row = next(q for q in old if q["id"] == k)
        matches = []
        for q in new:
            if (q["role"], q["kind"]) != (row["role"], row["kind"]):
                continue
            a, b = old_masks[k], new_masks[q["id"]]
            overlap = np.intersect1d(a, b).size
            if overlap / (len(a) + len(b) - overlap) >= 0.6:
                matches.append(q["id"])
        if len(matches) != 1 or matches[0] in result.values():
            raise ValueError("Ambiguous region after global edit")
        result[k] = matches[0]
    return result

def safe_cells(m, masks):
    halo = np.zeros((SIDE*SIDE))
    halo[masks["R1"]] = 1
    return np.asarray(m.H.T @ halo).ravel() == 0

def balance(m, x, delta, mutable):
    y = x + delta
    err = m.target - physical_density(m, y).mean()
    room = np.where(mutable, 1 - y if err > 0 else y - m.config.xmin, 0.0)
    if abs(err) > 1e-12:
        capacity = physical_density(m, room).mean()
        if capacity < abs(err):
            raise ValueError("Insufficient capacity")
        y += err * room / capacity
    return y

def apply(m, p, x, refs, data, masks, item):
    from scipy.special import expit, logit

    validate_edit(item, data)
    if item["action"] == "keep":
        return x, 0.0, {}
    before = physical_density(m, x)
    y = x.copy()
    if item["shift"]:
        safe = safe_cells(m, masks)
        z = expit(
            logit(np.clip(x, m.config.xmin, 1 - m.config.xmin)) * (1 + item["shift"])
        )
        y = balance(m, x, np.where(safe, z - x, 0.0), safe)
    mapping = {}
    if item["action"] != "global":
        updated, new_masks = describe(m, p, y, refs, data["formula"], None)
        ids = (
            [item["target"]]
            if item["action"] == "structure"
            else [v[k] for v in item["moves"] for k in ("source", "target")]
        )
        mapping = remap(ids, data["regions"], masks, updated["regions"], new_masks)
        cap = bound(item, data)
        if item["shift"] and "rules" in data:
            updated["rules"] = data["rules"]
            updated["eligible"], _ = options(updated)
            revised = dict(
                item,
                shift=0,
                target=mapping.get(item["target"]),
                moves=[
                    dict(v, source=mapping[v["source"]], target=mapping[v["target"]])
                    for v in item["moves"]
                ],
            )
            validate_edit(revised, updated)
            if cap is not None:
                cap = min(cap, bound(revised, updated))
        if item["action"] == "transfer":
            moves = [
                dict(v, source=mapping[v["source"]], target=mapping[v["target"]])
                for v in item["moves"]
            ]
            y, _ = transfer(m, p, y, new_masks, dict(moves=moves))
        else:
            idx = new_masks[mapping[item["target"]]]
            amount = min(0.08, cap if cap is not None else 0.08)
            delta = np.zeros_like(y)
            delta[idx] = (1 - y[idx]) * amount
            safe = safe_cells(m, new_masks)
            safe[idx] = False
            y = balance(m, y, delta, safe)
    after = physical_density(m, y)
    moved = float(abs(after - before).sum() / (2 * before.sum()))
    anchor = masks["R1"]
    if not (
        np.isfinite(y).all()
        and y.min() >= m.config.xmin - 1e-12
        and y.max() <= 1 + 1e-12
        and abs(after.mean() - m.target) <= 1e-8
        and 1e-10 < moved <= 0.03
        and np.all(after[anchor] >= before[anchor] - 1e-9)
        and connected(p, before) <= connected(p, after)
    ):
        raise ValueError("Safety check")
    return y, moved, mapping

def guarded(m, p, x, target, safe, anchor):
    before = physical_density(m, x)
    links = connected(p, before)
    if np.max(np.abs(target - x)) < 1e-12:
        return x, 0.0, 0.0
    for i in range(9):
        scale = 0.5**i
        try:
            y = balance(m, x, np.where(safe, (target - x) * scale, 0.0), safe)
        except ValueError:
            continue
        after = physical_density(m, y)
        moved = float(np.abs(after - before).sum() / (2 * before.sum()))
        if (
            1e-10 < moved <= 0.03
            and np.isfinite(y).all()
            and y.min() >= m.config.xmin - 1e-12
            and y.max() <= 1 + 1e-12
            and abs(after.mean() - m.target) <= 1e-8
            and np.all(after[anchor] >= before[anchor] - 1e-9)
            and links <= connected(p, after)
        ):
            return y, scale, moved
    return x, 0.0, 0.0

def reinforce(m,p,x,masks,target,beta):
    """Variable target fill; volume is balanced outside the target and protected halo."""
    idx=masks[target]
    delta=np.zeros_like(x)
    delta[idx]=(1-x[idx])*beta
    safe=safe_cells(m,masks)
    safe[idx]=False
    y=balance(m,x,delta,safe)
    before,after=physical_density(m,x),physical_density(m,y)
    moved=float(abs(after-before).sum()/(2*before.sum()))
    anchor=masks['R1']
    if not (np.isfinite(y).all() and y.min()>=m.config.xmin-1e-12 and y.max()<=1+1e-12
        and abs(after.mean()-m.target)<=1e-8 and 1e-10<moved<=0.03
        and np.all(after[anchor]>=before[anchor]-1e-9)
        and connected(p,before)<=connected(p,after)):
        raise ValueError('Safety check')
    return y,moved

def validate_choice(o,data):
    a=o.get('action')
    fields={'keep':[], 'global':['alpha'],'structure':['target','beta'],'transfer':['target','source','fraction']}
    if not isinstance(a,str) or a not in fields or set(o)!=set(fields[a]+['action']):
        raise ValueError('Use precisely one specified action shape, with no extra keys.')
    for key,allowed in [('alpha',[0.98,1.02]),('beta',[0.04,0.08,0.12]),('fraction',[0.02,0.05,0.1])]:
        if key in o and o[key] not in allowed:raise ValueError(f'{key} must be one of {allowed}')
    for key,kinds in [('target',('gap','thin')),('source',('fringe','island'))]:
        if key in o and not any(q['id']==o[key] and q['kind'] in kinds and q['role']==key and q['capacity']>0 for q in data['regions']):
            raise ValueError('Use eligible '+key+' ID with positive capacity, or keep.')
    return o

def edit(m,p,x,refs,d,masks,o):
    a=validate_choice(o,d)['action']
    if a=='global':
        target=expit(logit(np.clip(x,m.config.xmin,1-m.config.xmin))*o['alpha'])
        y,scale,mv=guarded(m,p,x,target,safe_cells(m,masks),masks['R1'])
        return y,mv,scale
    if a=='structure':
        y,mv=reinforce(m,p,x,masks,o['target'],o['beta'])
    else:
        item=dict(action='transfer',shift=0,target=None,moves=[{t:o[t] for t in ['source','target','fraction']}])
        y,mv,_=apply(m,p,x,refs,d,masks,item)
    return y,mv,1

