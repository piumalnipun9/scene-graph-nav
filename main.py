"""Full pipeline: posed RGB-D sequence -> perception (masks, features) -> 3D tracking -> outputs.

  python main.py --source living_room_s0_ep005 --stride 3 --out outputs/run
  python main.py --source replica:office_4 --stride 10 --segmentation panoptic --out outputs/run_panoptic
  python main.py --source video:<dir> --segmentation yoloe_sam2 --out outputs/video_run
  python main.py --cache <cache.npz> --out outputs/replay          (tracking only, from a detection cache)

Outputs (--out): tracks.npz (id per detection), memory_events.json (confirmed / dormant / revived / merged /
deleted), summary.json (counts, timing; identity metrics when the sequence has ground truth), relations.json
(on / in / near / mounted_on edges between tracks, when the relations stage runs), names.json (a phrase per track, when
the naming stage runs), scene_graph.json, .txt and .png (scene graph stage: objects, relations that hold at the end, log of changes), structure.json,
.npz, .ply and .png (structure stage: floor, ceiling and walls as flat surfaces with openings, and their mesh),
room_map.npz and .png (mapping stage: the 2D floor map for planning, and what stands on it).
Real time (tracking, walls, floor and map; names and relations in the background): --config configs/realtime.yaml
Stages and settings: configs/pipeline.yaml, configs/perception.yaml, configs/tracking.yaml.
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np
import yaml


def perceive(seq, stride: int, pcfg, device: str, writer=None, info: dict | None = None, mode: str = "threads",
             rate: float | None = None, ready=None):
    """Frames through perception -> (Frame, [Detection], rows) for the tracker; fills info with per-detection data
    (info["records"]: perception records not yet used by the stages after tracking, oldest first).
    mode (sgn/perception/worker.py): one_by_one | threads | process. rate: frames arrive
    at this many per second, as from a camera; None = as fast as they are used. ready(frame, detections): called where perception runs, ahead of tracking."""
    from sgn.perception.worker import records
    gt, det_frame, frames, labels, starts, per_ms = [], [], [], [], [], []
    for r in records(seq, stride, pcfg, device, mode, rate, ready):
        rec, fi = r.record, r.record.frame.index
        per_ms.append(r.ms)
        starts.append(r.start)
        if info is not None:
            info["records"].append((rec, r.labels))
        rows = list(range(len(gt), len(gt) + len(rec.detections)))
        gt += [d.gt_id for d in rec.detections]
        det_frame += [fi] * len(rec.detections)
        labels += r.labels
        frames.append(r.source_frame)
        if writer is not None:
            writer.add(r.source_frame, rec.frame, rec.detections, rec.parts, r.labels)
        yield rec.frame, rec.detections, rows
    if info is not None:
        info.update(gt=np.array(gt, np.int64), det_frame=np.array(det_frame, np.int64), frames=np.array(frames),
                    labels=labels, starts=starts, perception_ms=per_ms)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="sequence name (sgn/data/base.py): <ROOM>_epNNN, replica:<scene>, "
                                      "3rscan:<ref>[+<rescan>], det:<episode>@<masks>, video:<dir>[@<masks>]")
    src.add_argument("--cache", help="detection cache (sgn/data/cache.py): skip perception")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--stride", type=int, default=1, help="use every stride-th frame")
    ap.add_argument("--segmentation", help="override perception.yaml segmentation.backend")
    ap.add_argument("--save_cache", help="also write the perception output as a detection cache")
    ap.add_argument("--one_by_one", action="store_true", help="no overlap between frames (to time stages, or to debug)")
    ap.add_argument("--rate", type=float, help="give out frames at this many per second, like a camera (default: as fast as possible)")
    ap.add_argument("--background_device", help="GPU for names and relations, e.g. cuda:1 (default: the config's background.device)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from sgn.data.base import open_sequence, set_roots
    from sgn.data.cache import CachedSequence, CacheWriter
    from sgn.perception.config import load_config as load_perception
    from sgn.tracking import load_config as load_tracking, prepare, suit_masks, track_sequence
    from sgn.utils.io import save_json, save_tracks

    cfg = yaml.safe_load(open(a.config))
    set_roots(**(cfg.get("paths") or {}))
    device = cfg.get("device", "cuda")
    stages = cfg.get("stages", ["perception", "tracking"])
    if "tracking" not in stages:
        raise SystemExit("configs/pipeline.yaml: the tracking stage is required for now")
    tcfg = load_tracking(cfg.get("tracking_config"), device=device)
    relations = None
    if "relations" in stages:
        if a.cache:
            print("relations stage skipped: a detection cache has no images / feature maps", flush=True)
        else:
            relations = True                # made below, once the sequence is open
    background = None if a.one_by_one or a.cache else cfg.get("background")     # names and relations beside tracking
    naming = None
    if "naming" in stages and not background:
        if a.cache:
            print("naming stage skipped: a detection cache has no images", flush=True)
        else:
            from sgn.naming.stage import NamingStage
            from sgn.naming.config import load_config as load_naming
            naming = NamingStage(load_naming(cfg.get("naming_config"), device=device))
    mapping = None
    graph = None
    structure = None
    if "scene_graph" in stages:
        from sgn.scene_graph import SceneGraphStage, load_config as load_graph
        graph = SceneGraphStage(load_graph(cfg.get("scene_graph_config")))
    if "mapping" in stages and a.cache:
        print("mapping stage skipped: a detection cache has no full depth", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if a.cache:
        seq = CachedSequence(a.cache)
        after = (lambda ids, trk: graph.step(max(n.last_seen for n in trk.mem.nodes), trk.mem)) if graph is not None else None
        pred, trk = track_sequence(iter(seq), tcfg, len(seq.gt_id), after_step=after)
        gt, det_frame, frames, labels, events = seq.gt_id, seq.det_frame, seq.frames, seq.cls, seq.events
        name = Path(a.cache).name
        if events is None:              # caches made before events were stored in them
            stem = name.split("_dinov3")[0].replace("__", ":").replace("--", "+")
            events = open_sequence(stem).events
    else:
        pcfg = load_perception(cfg.get("perception_config"))
        segmentation = a.segmentation or cfg.get("segmentation")
        if segmentation:
            pcfg.segmentation.backend = segmentation
            pcfg.segmentation.params = dict((yaml.safe_load(open(cfg["perception_config"]))["segmentation"]
                                             .get(segmentation)) or {})
        suit_masks(tcfg, pcfg.segmentation.backend)
        seq = open_sequence(a.source)
        info, writer = {"records": deque(), "done": []}, CacheWriter() if a.save_cache else None
        # perception in its own process, unless the relations stage needs the feature map that stays on the GPU
        mode = "one_by_one" if a.one_by_one else "threads" if relations is not None and not background else "process"
        if "structure" in stages or "mapping" in stages:        # the map is made of the structure stage's surfaces
            from sgn.structure import Structure, load_config as load_structure
            structure = Structure(load_structure(cfg.get("structure_config")), getattr(seq, "up", (0, 0, 1)))
        if "mapping" in stages:
            from sgn.mapping import SceneMapper, load_config as load_mapping
            mapping = SceneMapper(load_mapping(cfg.get("mapping_config")), structure)
        bg = None
        if background:
            from sgn.scene_graph.background import Background
            ncfg = rcfg = None
            if "naming" in stages:
                from sgn.naming.config import load_config as load_naming
                ncfg = load_naming(cfg.get("naming_config"), device=device)
            if relations is not None:
                if structure is None:
                    raise SystemExit("relations in the background need the structure stage")
                from sgn.relations.stage import load_config as load_relations
                rcfg = load_relations(cfg.get("relations_config"), device=device)
            background = {**background, **({"device": a.background_device} if a.background_device else {})}
            if ncfg is not None or rcfg is not None:
                bg = Background(ncfg, rcfg, dino=pcfg.features.dino, **background)
                relations = bg.relations
        elif relations is not None:
            from sgn.relations.stage import RelationStage, load_config as load_relations
            relations = RelationStage(load_relations(cfg.get("relations_config"), device=device), structure)
        room = None
        if structure is not None and mode == "process":
            from sgn.mapping.room_process import RoomProcess
            room = RoomProcess(structure, mapping, None if bg is None else bg.surfaces)

        ready = partial(prepare, cfg=tcfg)

        def frames_in():
            """Perception ahead of tracking; the walls of a frame are worked on while it is tracked."""
            for item in perceive(seq, a.stride, pcfg, device, writer, info, mode, a.rate, ready):
                if room is not None:
                    room.frame(info["records"][0][0])
                yield item

        def after(ids, trk):
            rec, lab = info["records"].popleft()
            share = bg.step(rec, ids, trk.mem, lab) if bg is not None else False
            if room is not None:
                room.tracks(ids, trk.mem, share)
            elif structure is not None:
                structure.step(rec)
            if mapping is not None and room is None:
                mapping.step(rec.frame.K, rec.frame.c2w, rec.masks, ids, trk.mem)
            if relations is not None and bg is None:
                relations.step(rec, ids, trk.mem, rec.depth)
            if naming is not None:
                naming.step(rec, ids, trk.mem, lab)
            if graph is not None:
                graph.step(rec.frame.index, trk.mem)
            info["done"].append(time.perf_counter())

        pred, trk = track_sequence(frames_in(), tcfg, after_step=after)
        if room is not None:
            structure, mapping = room.finish()
        if bg is not None:
            bg.finish(trk.mem, structure)
        gt, det_frame, frames, labels, events = info["gt"], info["det_frame"], info["frames"], info["labels"], seq.events
        name = a.source
        if writer is not None:
            writer.save(a.save_cache, seq.K, seq.H, seq.W, pcfg.features.quarter, a.stride, events)
    sec = time.perf_counter() - t0

    mem = trk.mem
    save_tracks(out, frames, det_frame, pred, gt, labels)
    save_json(out / "memory_events.json", [{"frame": int(f), "track": int(t), "event": e} for f, t, e in mem.events])
    summary = {"sequence": name, "frames": int(len(frames)), "detections": int(len(pred)),
               "tracks": int(len(np.unique(pred))), "dormant_at_end": int(sum(n.state == 2 for n in mem.nodes)),
               "merges": int(sum(e == "merged" for _, _, e in mem.events)), "seconds": round(sec, 1)}
    if not a.cache and len(info["done"]) > 10:           # all stages and reading the images included, start-up left out
        done, starts = np.array(info["done"][5:]), np.array(info["starts"][5:])
        summary.update(fps=round(float(len(done) - 1) / float(done[-1] - done[0]), 2),
                       frame_ms_median=round(1000 * float(np.median(np.diff(done))), 1),
                       frame_ms_p90=round(1000 * float(np.percentile(np.diff(done), 90)), 1),
                       delay_ms_median=round(1000 * float(np.median(done - starts)), 1),
                       delay_ms_p90=round(1000 * float(np.percentile(done - starts, 90)), 1),
                       perception_ms_median=round(float(np.median(info["perception_ms"])), 1))
        save_json(out / "frame_times.json", {"start": (np.array(info["starts"]) - info["starts"][0]).round(4).tolist(),
                                             "done": (np.array(info["done"]) - info["starts"][0]).round(4).tolist()})
    has_gt = len(gt) and (np.asarray(gt) >= 0).all() and not name.startswith("video")   # videos: running indices
    if has_gt:
        from eval.metrics.tracking import decisions, evaluate
        summary.update(evaluate(gt, det_frame, np.asarray(frames), pred, mem.nodes, mem.events, events or []))
        summary.update(decisions(gt, det_frame, pred, mem.events))
    from collections import Counter
    votes = {}
    for t, lab in zip(pred, labels):
        votes.setdefault(int(t), Counter())[lab] += 1
    names = {t: c.most_common(1)[0][0] for t, c in votes.items()}   # the detector's class names
    classes = dict(names)
    hits = {t: sum(c.values()) for t, c in votes.items()}
    if background and bg is not None:
        summary.update(bg.timing())
    if naming is not None or (background and bg is not None and bg.ncfg is not None):
        given = naming.finish(mem.resolve) if naming is not None else bg.names
        save_json(out / "names.json", {"names": {str(t): v for t, v in given.items()}, **(naming or bg).timing()})
        names.update({t: v["name"] for t, v in given.items() if v["name"]})
        summary.update((naming or bg).timing())
    if mapping is not None:
        summary.update(mapping.save(out))
    if structure is not None:
        summary.update(structure.save(out))
    if relations is not None:
        edges = relations.edges(mem.resolve, names, hits)
        save_json(out / "relations.json", {"edges": edges, **relations.timing()})
        summary.update(relations=len(edges), **relations.timing())
    if graph is not None:
        from sgn.scene_graph.draw import draw
        g = graph.graph(mem, relations, names, classes, hits, frames)
        g.save(out / "scene_graph.json")
        (out / "scene_graph.txt").write_text(g.text() + "\n")
        draw(g, out / "room_map.npz" if mapping is not None else None).save(out / "scene_graph.png")
        summary.update(graph_nodes=len(g.nodes), graph_edges=len(g.edges), graph_gone=sum(n.state == "gone" for n in g.nodes.values()),
                       graph_moved=sum(x["event"] == "moved" for x in g.log), **graph.timing())
    save_json(out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
