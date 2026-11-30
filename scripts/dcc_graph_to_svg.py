#!/usr/bin/env python3
"""Render DCC posterior graph JSON or JSON.GZ as deterministic, standalone SVG."""

import argparse
from collections import Counter, defaultdict, deque
from math import hypot
from statistics import median
import gzip
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def tag(parent, name, label=None, **attrs):
    element = ET.SubElement(parent, name, {key.replace("_", "-"): str(value) for key, value in attrs.items()})
    element.text = label
    return element


def render(graph, title):
    """Draw the archived directed multigraph. Node order is only a coordinate."""
    if graph.get("schema") != 14:
        raise ValueError("Recompute DCC graph from raw rollout traces")
    members = defaultdict(list)
    for row in graph["occurrences"]:
        members[row["node"]].append(row)
    nodes = graph["nodes"]
    edges = graph["edges"]
    trajectories = {t["id"]: t for t in graph["trajectories"]}
    branches = defaultdict(list)
    for occurrence in graph["occurrences"]:
        branches[occurrence["rollout"]].append((occurrence["step"], occurrence["node"]))
    decisions = {(e["episode_id"], e["decision_id"]): e for e in edges}
    parents = Counter((t["episode_id"], t.get("parent_decision_id"), t.get("parent_tool_call_id"))
                      for t in trajectories.values())
    overlays = []
    for branch, t in trajectories.items():
        key = t["episode_id"], t.get("parent_decision_id")
        parent = decisions.get(key)
        if not parent or not branches[branch]:
            continue
        path = sorted(branches[branch])
        call = t.get("parent_tool_call_id")
        overlays.append(("delegate", parent["source"], path[0][1], key, branch))
        if call and parents[(*key, call)] == 1:
            recipients = [decisions[t["episode_id"], r["visible_at_decision_id"]]
                          for r in parent.get("deliveries", []) if r["tool_call_id"] == call
                          and (t["episode_id"], r["visible_at_decision_id"]) in decisions]
            if recipients:
                first = min(recipients, key=lambda e: e["decision_order"])
                overlays.append(("receipt", path[-1][1], first["source"], None, branch))

    outgoing = defaultdict(set)
    for edge in edges:
        outgoing[edge["source"]].add(edge["target"])
    for kind, source, target, _, _ in overlays:
        if kind == "delegate":
            outgoing[source].add(target)
    starts = sorted({min(path)[1] for branch, path in branches.items()
                     if trajectories[branch]["role"] == "central"})
    depth = dict.fromkeys(starts, 0)
    queue = deque(starts)
    for n in nodes:
        if not queue and n["id"] not in depth:
            depth[n["id"]] = 0
            queue.append(n["id"])
        while queue:
            source = queue.popleft()
            for target in sorted(outgoing[source]):
                if target not in depth:
                    depth[target] = depth[source] + 1
                    queue.append(target)
    layers = defaultdict(list)
    for n in nodes:
        layers[depth[n["id"]]].append(n["id"])
    incoming = defaultdict(set)
    for source, targets in outgoing.items():
        for target in targets:
            incoming[target].add(source)
    for forward in (True, False, True, False):
        neighbors = incoming if forward else outgoing
        order = {n: i for layer in layers.values() for i, n in enumerate(layer)}
        for level in sorted(layers, reverse=not forward):
            def sort_key(n):
                adjacent = [order[v] for v in neighbors[n] if depth[v] != level]
                return median(adjacent) if adjacent else order[n], order[n]
            layers[level].sort(key=sort_key)
            order.update({n: i for i, n in enumerate(layers[level])})
    span = 100 + 86 * (max(map(len, layers.values()), default=1) - 1)
    width = max(960, span + 100)
    positions = {n: (48 + span/2 + (i-(len(layer)-1)/2)*86, 158 + level*68)
                 for level, layer in layers.items() for i, n in enumerate(layer)}
    height = max(280, 220 + max(layers, default=0)*68)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 {width} {height}",
                     width=str(width), height=str(height), **{"font-family":"system-ui, sans-serif"})
    tag(svg, "title", title)
    tag(svg, "rect", width="100%", height="100%", fill="white")
    tag(svg, "text", title, x=30, y=35, font_size=21, font_weight=700)
    tag(svg, "text", f"{graph['merge'].capitalize()} · {len(nodes)} team nodes · {len(edges)} decisions",
        x=30, y=59, font_size=13)
    colors = dict(reference="#64748b", rollout="#2366ad", delegate="#7945aa", receipt="#148478")
    tag(svg, "style", ".count {font:600 11px system-ui; text-anchor:middle; paint-order:stroke; "
        "stroke:white; stroke-width:4px; stroke-linejoin:round} .edge-group:hover path {stroke-width:3}")
    defs = tag(svg, "defs")
    for i, (kind, label) in enumerate(zip(colors, ("Reference", "Rollout", "Delegation", "First receipt"))):
        color = colors[kind]
        arrow = tag(defs, "marker", id=kind, viewBox="0 0 8 8", refX=8, refY=4,
                    markerWidth=7, markerHeight=7, orient="auto")
        tag(arrow, "path", d="M0 0 L8 4 L0 8 Z", fill=color)
        tag(svg, "path", d=f"M {30+i*130} 84 h25", stroke=color, stroke_dasharray={"delegate":"5 4","receipt":"2 4"}.get(kind,"none"))
        tag(svg, "text", label, x=62+i*130, y=88, font_size=12)
    tag(svg, "circle", cx=563, cy=83, r=6, fill="#d7f5e8", stroke="#538773")
    tag(svg, "text", "Terminal delivery", x=575, y=87, font_size=12)
    tag(svg, "circle", cx=710, cy=83, r=6, fill="white", stroke="#55348c", stroke_width=2.4)
    tag(svg, "text", "Reference/rollout shared state", x=722, y=87, font_size=12)
    stats = graph["statistics"]
    tag(svg, "text", f"Shared intermediate nodes: {stats['intermediate_shared_nodes']}/{stats['intermediate_nodes']}"
        f" · {stats['observations']} observations · compression within/across episodes: "
        f"{stats['within_episode_compression']}/{stats['cross_episode_compression']}", x=30, y=109, font_size=11)
    bundles = defaultdict(list)
    for edge_index, edge in enumerate(edges):
        kind = "reference" if edge["posterior_reference"] else "rollout"
        bundles[edge["source"], edge["target"], kind].append((edge_index, edge))
    counts = Counter((a, b) for a, b, kind in bundles)
    seen = Counter()
    anchors = {}
    terminal = {e["target"] for e in edges if e.get("terminal_delivery")}
    def draw(group, kind, shape):
        tag(group, "path", d=shape, fill="none", stroke=colors[kind], stroke_width=1.5,
            stroke_dasharray={"delegate":"5 4","receipt":"2 4"}.get(kind,"none"), marker_end=f"url(#{kind})")

    for (a, b, kind), records in bundles.items():
        x, y = positions[a]
        u, v = positions[b]
        count = counts[a,b]
        i = seen[a,b]
        seen[a,b] += 1
        if a == b:
            reach = 44 + (i-(count-1)/2)*11.5
            rise = 36
            p, q = (x+10, y-8), (x+10, y+8)
            c, d = (x+reach, y-rise), (x+reach, y+rise)
            shape = f"M {p[0]} {p[1]} C {c[0]} {c[1]} {d[0]} {d[1]} {q[0]} {q[1]}"
            center = tuple((p[j]+3*c[j]+3*d[j]+q[j])/8 for j in (0,1))
        else:
            dx, dy = u-x, v-y
            length = hypot(dx,dy)
            bend = (i-(count-1)/2)*min(14, 92/count) + (50 if (b,a) in counts else 0)
            cx, cy = (x+u)/2-dy/length*bend, (y+v)/2+dx/length*bend
            def boundary(px, py):
                scale = 13/hypot(cx-px,cy-py)
                return px+(cx-px)*scale, py+(cy-py)*scale
            p, q = boundary(x,y), boundary(u,v)
            shape = f"M {p[0]} {p[1]} Q {cx} {cy} {q[0]} {q[1]}"
            center = ((p[0]+2*cx+q[0])/4,(p[1]+2*cy+q[1])/4)
        group = tag(svg, "g", **{"class":"edge-group"}, data_source=a, data_target=b,
                    data_kind=kind, data_count=len(records),
                    data_edge_indices=json.dumps([i for i, _ in records]))
        details = []
        for _, edge in records:
            key = edge["episode_id"], edge["decision_id"]
            anchors[key] = center
            details.append(f"{key[0]} / {key[1]}")
        tag(group, "title", "\n".join(details))
        draw(group, kind, shape)
        if len(records) > 1:
            tag(group, "text", str(len(records)), x=center[0]+7, y=center[1]-6, **{"class":"count"})
    relations = defaultdict(list)
    for kind, a, b, parent, branch in overlays:
        start = anchors[parent] if parent else positions[a]
        relations[kind, a, b, start].append(branch)
    for (kind, a, b, (x,y)), branches_in_bundle in relations.items():
        u,v = positions[b]
        if (x,y) == (u,v):
            shape = f"M {x+9} {y-9} C {x+26} {y-36} {x+26} {y+36} {x+9} {y+9}"
            center = x+22, y
        else:
            dx, dy = u-x, v-y
            bend = 18 if kind == "delegate" else -44
            cx, cy = (x+u)/2-dy/hypot(dx,dy)*bend, (y+v)/2+dx/hypot(dx,dy)*bend
            scale = 13/hypot(cx-u,cy-v)
            end = u+(cx-u)*scale, v+(cy-v)*scale
            shape = f"M {x} {y} Q {cx} {cy} {end[0]} {end[1]}"
            center = (x+2*cx+end[0])/4, (y+2*cy+end[1])/4
        group = tag(svg, "g", **{"class":"edge-group"}, data_kind=kind, data_source=a, data_target=b,
                    data_count=len(branches_in_bundle), data_branches=json.dumps(branches_in_bundle))
        tag(group, "title", "\n".join(branches_in_bundle))
        draw(group, kind, shape)
        if len(branches_in_bundle) > 1:
            tag(group, "text", str(len(branches_in_bundle)), x=center[0]+7, y=center[1]-6, **{"class":"count"})
    for n, (x,y) in positions.items():
        observations = members[n]
        group = tag(svg, "g", data_node=n,
                    data_occurrences=json.dumps([o["occurrence"] for o in observations]))
        sources = {trajectories[o["rollout"]]["posterior_reference"] for o in observations}
        color = "#55348c" if len(sources)>1 else colors["reference" if True in sources else "rollout"]
        tag(group, "title", json.dumps([dict(episode=o["episode_id"], step=o["step"], state={
            field:o["state"][field] for field in ("phase","facts","verification","unknown")})
            for o in observations], ensure_ascii=False))
        tag(group, "circle", cx=x, cy=y, r=13, fill="#d7f5e8" if n in terminal else "white",
            stroke=color, stroke_width=2, stroke_dasharray="3 2" if any(o["state"]["unknown"] for o in observations) else "none")
        tag(group, "text", str(n), x=x, y=y+4, text_anchor="middle", font_size=11)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", type=Path, help="posterior graph .json or .json.gz files")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--label", help="model label appended to each title")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = set()
    for path in sorted(args.graphs):
        name = path.name.removesuffix(".gz").removesuffix(".json")
        if name in names:
            parser.error(f"Duplicate output name: {name}")
        names.add(name)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            graph = json.load(stream)
        if graph.get("schema") != 14:
            parser.error(f"Recompute {path} from raw rollout traces")
        title = name.rsplit(".", 1)[0]
        if args.label:
            title += f" · {args.label}"
        (args.output_dir / f"{name}.svg").write_text(render(graph, title), encoding="utf-8")


if __name__ == "__main__":
    main()
