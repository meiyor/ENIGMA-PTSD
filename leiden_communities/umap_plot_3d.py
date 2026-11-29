"""Regenerate 3D community-colored UMAPs from saved high-dimensional embeddings.

Fit UMAP on TRAIN once per epoch and transform TEST. Reuse saved primary
Leiden partitions, subject ID alignment, and the original categorical palette.
No training, Leiden computation, raw MRI loading, or GPU is required.
Outputs are written beside the existing 2D files, with a _3d suffix.

Example
-------
python umap_plot_3d.py --input-dir /path/fold_01/projections \
    --output-dir /path/existing_sweep --sweep-dir /path/existing_sweep

Dependencies: numpy, scikit-learn, umap-learn, matplotlib, plotly, threadpoolctl.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from pathlib import Path


def parse_args():
    """Parse paths, epoch filters, optional UMAP overrides, and output options.

    Unspecified UMAP settings are inherited from each existing 2D metadata
    signature when available, otherwise from the original script defaults.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--sweep-dir', type=Path)
    p.add_argument('--epoch-min', type=int, default=0)
    p.add_argument('--epoch-max', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--fold', type=int)
    p.add_argument('--cpu-threads', type=int, default=3)
    p.add_argument('--umap-space', choices=('modalities', 'community'))
    p.add_argument('--umap-neighbors', type=int)
    p.add_argument('--umap-min-dist', type=float)
    p.add_argument('--umap-spread', type=float)
    p.add_argument('--umap-metric')
    p.add_argument('--umap-refit', action='store_true')
    p.add_argument('--umap-no-png', action='store_true')
    p.add_argument('--umap-write-tables', action='store_true')
    p.add_argument('--umap-dpi', type=int, default=150)
    p.add_argument('--umap-only', action='store_true', help='Compatibility flag; always plotting only')
    a = p.parse_args()
    if a.cpu_threads < 1 or a.umap_dpi < 1 or (a.epoch_max is not None and a.epoch_max < a.epoch_min):
        p.error('Invalid CPU threads, DPI, or epoch bounds')
    return a


def epoch_settings(args, output):
    """Resolve per-epoch settings from original metadata and explicit overrides."""
    import math
    from copy import copy

    a = copy(args)
    path = output / 'umap_metadata.json'
    sig = json.loads(path.read_text()).get('signature', {}) if path.is_file() else {}
    for attr, key, default in (
        ('umap_space', 'space', 'modalities'),
        ('umap_neighbors', 'n_neighbors', 5),
        ('umap_min_dist', 'min_dist', 0.1),
        ('umap_spread', 'spread', 3.0),
        ('umap_metric', 'metric', 'euclidean'),
    ):
        if getattr(a, attr) is None:
            setattr(a, attr, sig.get(key, default))
    if a.seed is None and a.fold is None:
        a.seed, a.fold = int(sig.get('seed', 43)) - 1, 1
    else:
        a.seed = 42 if a.seed is None else a.seed
        a.fold = 1 if a.fold is None else a.fold
    if (a.seed < 0 or a.fold < 1 or a.umap_neighbors < 2
            or not math.isfinite(a.umap_min_dist) or not math.isfinite(a.umap_spread)
            or not 0 <= a.umap_min_dist <= a.umap_spread or a.umap_spread <= 0
            or a.umap_space not in ('modalities', 'community')):
        raise ValueError('Invalid UMAP settings')
    logging.info('Epoch UMAP settings: space=%s seed=%d neighbors=%d', a.umap_space, a.seed+a.fold, a.umap_neighbors)
    return a



def load_snapshot(path):
    """Read aligned modality embeddings and construct the community space.

    Parameters
    ----------
    path : pathlib.Path
        NPZ file containing ``rs``, ``thick``, and unique ``subject_id`` values.

    Returns
    -------
    z : numpy.ndarray of shape (n_subjects, n_features)
        Float32, row-normalized sum of the original modality embeddings.
    ids : numpy.ndarray of shape (n_subjects,)
        Subject identifiers in their original saved row order.

    Raises
    ------
    ValueError
        If required keys, dimensions, finite values, or unique IDs are missing.

    Notes
    -----
    Original row order is preserved to match the supplied neighbor-search code.
    No encoder inference, model checkpoint loading, or UMAP is performed.
    """
    import numpy as np

    with np.load(path, allow_pickle=False) as d:
        for key in ("rs", "thick", "subject_id"):
            if key not in d:
                raise ValueError(f"{path}: missing {key}")
        rs, thick, ids = d["rs"], d["thick"], d["subject_id"].astype(str)
        if (
            rs.ndim != 2
            or rs.shape != thick.shape
            or ids.ndim != 1
            or len(ids) != len(rs)
        ):
            raise ValueError(f"{path}: incompatible modality or ID shapes")
        if (
            len(ids) < 4
            or len(set(ids)) != len(ids)
            or not np.isfinite(rs).all()
            or not np.isfinite(thick).all()
        ):
            raise ValueError(f"{path}: need >=4 finite embeddings and unique IDs")
        # Preserve original row order, including kNN tie behavior.
        z = rs + thick
        z = (z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)).astype(
            np.float32
        )
    return z, ids


def read_umap_data(folder):
    """Load and validate both raw modality arrays for one saved checkpoint.

    Returns a split-indexed dictionary. No encoder or MRI image is loaded.
    Input row order is retained; all later joins use explicit subject IDs.
    """
    import numpy as np

    result = {}
    for split in ("train", "test"):
        path = folder / f"{split}_embeddings.npz"
        load_snapshot(path)
        with np.load(path, allow_pickle=False) as saved:
            result[split] = {
                key: saved[key].copy() for key in ("rs", "thick", "subject_id")
            }
            result[split]["subject_id"] = result[split]["subject_id"].astype(str)
            result[split]["site"] = (
                saved["site"].astype(str)
                if "site" in saved
                else np.full(len(saved["rs"]), "unknown")
            )
    if set(result["train"]["subject_id"]) & set(result["test"]["subject_id"]):
        raise ValueError(f"{folder}: overlapping train/test subject IDs")
    return result


def umap_vectors(data, space):
    """Return original stacked modality vectors or the Leiden community space.

    ``modalities`` exactly follows the training helper's interleaved order:
    thickness subject 0, BOLD subject 0, thickness subject 1, BOLD subject 1.
    ``community`` instead plots one normalized rs+thick vector per subject.
    """
    import numpy as np

    if space == "modalities":
        return np.stack([data["thick"], data["rs"]], axis=1).reshape(
            -1, data["rs"].shape[1]
        )
    z = data["rs"] + data["thick"]
    return (z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)).astype(
        np.float32
    )


def read_coordinates(path, data, space):
    """Validate a coordinate TSV and align its rows to the saved subject arrays.

    Duplicate, missing, extra, or nonfinite coordinate records are rejected.
    Existing TSVs must contain split, subject_id, modality, x, y, and z columns.
    Original training TSVs lack input fingerprints: reusing those confirms ID
    compatibility but cannot establish the original input or software provenance.
    """
    import numpy as np

    modalities = ("thick", "rs") if space == "modalities" else ("community",)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"split", "subject_id", "modality", "x", "y", "z"}.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(f"{path}: incompatible UMAP coordinate columns")
        lookup = {}
        for row in reader:
            key = (row["split"], row["subject_id"], row["modality"])
            if key in lookup:
                raise ValueError(f"{path}: duplicate coordinate key {key}")
            lookup[key] = [float(row["x"]), float(row["y"]), float(row["z"])]
    expected = {
        (s, subject, m)
        for s, d in data.items()
        for subject in d["subject_id"]
        for m in modalities
    }
    if set(lookup) != expected:
        raise ValueError(
            f"{path}: coordinates do not match current subject/split/modality keys"
        )
    xy = {
        s: np.asarray(
            [lookup[(s, subject, m)] for subject in d["subject_id"] for m in modalities]
        )
        for s, d in data.items()
    }
    if any(not np.isfinite(v).all() for v in xy.values()):
        raise ValueError(f"{path}: nonfinite coordinates")
    return xy


def write_coordinates(path, data, xy, space):
    """Save one reusable coordinate table per epoch, independent of Leiden settings."""
    modalities = ("thick", "rs") if space == "modalities" else ("community",)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["subject_id", "site", "split", "modality", "x", "y", "z"])
        for split, d in data.items():
            for i, subject in enumerate(d["subject_id"]):
                for j, modality in enumerate(modalities):
                    x, y, z = xy[split][len(modalities) * i + j]
                    writer.writerow([subject, d["site"][i], split, modality, x, y, z])


def obtain_umap_coordinates(folder, output, data, args):
    """Fit a genuine 3D train-only UMAP or reuse a fingerprinted 3D cache.

    Existing 2D coordinates are never used as inputs. The test split is
    transformed using the training reducer, with no independent test fit.
    """
    import hashlib
    import importlib.metadata
    import pickle

    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    seed = args.seed + args.fold
    signature = dict(
        n_components=3,
        space=args.umap_space,
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        spread=args.umap_spread,
        metric=args.umap_metric,
        seed=seed,
        input_hashes={s: digest(folder / f"{s}_embeddings.npz") for s in data},
    )
    coordinate_path = output / "umap_coordinates_3d.tsv"
    metadata_path = output / "umap_metadata_3d.json"
    if not args.umap_refit and coordinate_path.is_file() and metadata_path.is_file():
        meta = json.loads(metadata_path.read_text())
        if meta.get("signature") == signature:
            logging.info("UMAP cache hit: %s", coordinate_path)
            return read_coordinates(coordinate_path, data, args.umap_space)
    import umap

    train = umap_vectors(data["train"], args.umap_space)
    test = umap_vectors(data["test"], args.umap_space)
    neighbors = min(args.umap_neighbors, len(train) - 1)
    logging.info(
        "UMAP FIT TRAIN ONLY: shape=%s neighbors=%d space=%s seed=%d; n_jobs=1",
        train.shape,
        neighbors,
        args.umap_space,
        seed,
    )
    reducer = umap.UMAP(
        n_neighbors=neighbors,
        min_dist=args.umap_min_dist,
        spread=args.umap_spread,
        n_components=3,
        metric=args.umap_metric,
        init="random",
        random_state=seed,
        transform_seed=seed,
        n_jobs=1,
    )
    xy = {"train": reducer.fit_transform(train)}
    logging.info("UMAP TRANSFORM TEST ONLY (no fit): shape=%s", test.shape)
    xy["test"] = reducer.transform(test)
    write_coordinates(coordinate_path, data, xy, args.umap_space)
    with (output / "umap_train_fitted_3d.pkl").open("wb") as handle:
        pickle.dump(reducer, handle)
    metadata_path.write_text(
        json.dumps(
            dict(
                signature=signature,
                source="new train-only UMAP fit",
                effective_neighbors=neighbors,
                versions={
                    m: importlib.metadata.version(m)
                    for m in ("numpy", "scikit-learn", "umap-learn")
                },
            ),
            indent=2,
        )
    )
    return xy


def load_epoch_partitions(labels_dir, epoch, data, args):
    """Read primary Leiden labels, validating and joining them by subject ID.

    Each train/test partition is independent. k, resolution, and seed are read
    from each label archive, not guessed from its filename or command defaults.
    --umap-only never runs Leiden or computes replacement partitions.
    """
    import numpy as np

    result = {}
    for split in ("train", "test"):
        folder = labels_dir / split / f"simclr_epoch_{epoch:04d}"
        files = sorted(folder.glob("*.npz"))
        if not files:
            raise FileNotFoundError(
                f"No saved partitions in {folder}; supply the existing sweep directory"
            )
        result[split] = {}
        for path in files:
            with np.load(path, allow_pickle=False) as d:
                k, res = int(d["k"]), float(d["resolution"])
                ids, labels = d["subject_id"].astype(str), d["labels"]
                if (
                    ids.ndim != 1
                    or labels.shape != ids.shape
                    or len(set(ids)) != len(ids)
                ):
                    raise ValueError(f"{path}: malformed labels or IDs")
                if set(ids) != set(data[split]["subject_id"]):
                    raise ValueError(
                        f"{path}: saved labels belong to different subjects"
                    )
                if int(d["epoch"]) != epoch:
                    raise ValueError(f"{path}: wrong epoch metadata")
                if (k, res) in result[split]:
                    raise ValueError(
                        f"Duplicate saved k/resolution combination in {folder}"
                    )
                lookup = dict(zip(ids, labels))
                aligned = np.array(
                    [lookup[s] for s in data[split]["subject_id"]], dtype=int
                )
                result[split][(k, res)] = dict(
                    labels=aligned, seed=int(d["primary_seed"]), source=str(path)
                )
        logging.info(
            "Loaded %d %s partitions at epoch %d", len(result[split]), split, epoch
        )
    if result["train"].keys() != result["test"].keys():
        raise ValueError(f"Epoch {epoch}: train/test parameter combinations differ")
    return result


def community_palette(labels, split):
    """Return categorical colors; IDs and colors do not match communities across splits."""
    import colorsys

    values = sorted(set(map(int, labels)))
    offset = 0.08 if split == "train" else 0.48
    return {
        v: "#%02x%02x%02x"
        % tuple(
            int(c * 255)
            for c in colorsys.hsv_to_rgb((offset + i * 0.61803398875) % 1.0, 0.68, 0.82)
        )
        for i, v in enumerate(values)
    }


def render_community_umaps(output, epoch, data, xy, partitions, args):
    """Write a compact offline HTML selector and optional PNG for every combination.

    Coordinates are stored once, not duplicated for every configuration. Each
    subject's two modality markers share its community color. Train/test panels
    have shared axis limits and independent community IDs. Optional long TSVs
    join coordinates and primary labels explicitly for each combination.
    """
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from plotly.offline import get_plotlyjs

    modalities = ("thick", "rs") if args.umap_space == "modalities" else ("community",)
    combos = sorted(partitions["train"])
    payload = dict(
        epoch=epoch,
        space=args.umap_space,
        coords={},
        combinations=[],
        note="Interactive markers: diamond = anatomy, circle = BOLD (modality space). Independent train/test communities. Community numbers/colors do not imply correspondence across splits, checkpoints, or parameter combinations.",
    )
    all_xy = np.concatenate(list(xy.values()))
    bounds = []
    for dim in (0, 1, 2):
        lo, hi = float(all_xy[:, dim].min()), float(all_xy[:, dim].max())
        padding = max((hi - lo) * 0.05, 0.01)
        bounds.append([lo - padding, hi + padding])
    payload["bounds"] = bounds
    for split, d in data.items():
        payload["coords"][split] = dict(
            x=xy[split][:, 0].tolist(),
            y=xy[split][:, 1].tolist(),
            z=xy[split][:, 2].tolist(),
            subject_id=np.repeat(d["subject_id"], len(modalities)).tolist(),
            site=np.repeat(d["site"], len(modalities)).tolist(),
            modalities=list(modalities),
        )
    for index, (k, res) in enumerate(combos):
        logging.info(
            "UMAP COLORS %d/%d epoch=%d k=%d resolution=%g (no new UMAP fit)",
            index + 1,
            len(combos),
            epoch,
            k,
            res,
        )
        entry = dict(k=k, resolution=res, splits={})
        for split in ("train", "test"):
            part = partitions[split][(k, res)]
            palette = community_palette(part["labels"], split)
            entry["splits"][split] = dict(
                labels=part["labels"].tolist(),
                seed=part["seed"],
                palette=palette,
                n_communities=len(palette),
            )
        payload["combinations"].append(entry)
        stem = f"communities_epoch_{epoch:04d}_k_{k}_resolution_{res!r}_3d"
        if args.umap_write_tables:
            with (output / f"{stem}.tsv").open("w", newline="") as handle:
                writer = csv.writer(handle, delimiter="\t")
                writer.writerow(
                    [
                        "epoch",
                        "split",
                        "subject_id",
                        "site",
                        "modality",
                        "x",
                        "y",
                        "z",
                        "k",
                        "resolution",
                        "seed",
                        "community",
                    ]
                )
                for split, d in data.items():
                    part = partitions[split][(k, res)]
                    for i, subject in enumerate(d["subject_id"]):
                        for j, modality in enumerate(modalities):
                            x, y, z = xy[split][len(modalities) * i + j]
                            writer.writerow(
                                [
                                    epoch,
                                    split,
                                    subject,
                                    d["site"][i],
                                    modality,
                                    x,
                                    y,
                                    z,
                                    k,
                                    res,
                                    part["seed"],
                                    part["labels"][i],
                                ]
                            )
        if not args.umap_no_png:
            fig, axes = plt.subplots(1, 2, figsize=(16, 8), subplot_kw={"projection": "3d"})
            for ax, split in zip(axes, ("train", "test")):
                part = partitions[split][(k, res)]
                palette = community_palette(part["labels"], split)
                colors = [palette[int(v)] for v in part["labels"]]
                for j, modality in enumerate(modalities):
                    coords = xy[split][j :: len(modalities)]
                    ax.scatter(
                        coords[:, 0],
                        coords[:, 1],
                        coords[:, 2],
                        c=colors,
                        s=30,
                        alpha=0.65,
                        marker="^" if modality == "thick" else "o",
                        linewidths=0,
                        depthshade=False,
                    )
                counts = {v: int((part["labels"] == v).sum()) for v in palette}
                handles = [
                    Line2D(
                        [],
                        [],
                        marker="o",
                        linestyle="",
                        color=palette[v],
                        label=f"{split.upper()} C{v}: n={counts[v]}",
                    )
                    for v in palette
                ]
                #ax.legend(
                #    handles=handles,
                #    fontsize=10,
                #    ncol=max(1, (len(handles) + 19) // 20),
                #    loc="best",
                #)
                ax.set(
                    title=f'{split}: {len(palette)} communities; Leiden seed={part["seed"]}',
                    xlabel="UMAP 1",
                    ylabel="UMAP 2",
                    xlim=bounds[0],
                    ylim=bounds[1],
                    zlim=bounds[2],
                    zlabel="UMAP 3",
                )
                ax.set_box_aspect([b[1]-b[0] for b in bounds])
                ax.view_init(elev=25, azim=-60)
                # Grid-free 3D rendering, retaining the three labeled axes.
                ax.grid(False)
                ax.set_facecolor("white")
                for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                    axis.pane.fill = False
                    axis.pane.set_facecolor((1, 1, 1, 0))
                    axis.pane.set_edgecolor((1, 1, 1, 0))
                    axis.pane.set_visible(False)
                    # Explicitly suppress mplot3d grid artists across versions.
                    axis._axinfo["grid"]["linewidth"] = 0.0
                    axis._axinfo["grid"]["color"] = (1, 1, 1, 0)
                    axis.gridlines.set_visible(False)
                ax.title.set_fontsize(16)
                ax.xaxis.label.set_fontsize(14)
                ax.yaxis.label.set_fontsize(14)
                ax.zaxis.label.set_fontsize(14)
                for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                    axis.set_tick_params(labelsize=12)
                    assert axis.label.get_fontsize() == 14
                assert not ax._draw_grid

            fig.suptitle(
                f"Epoch {epoch} | Leiden k={k}, resolution={res:g} | {args.umap_space}"
            )
            fig.text(
                0.5,
                0.015,
                (
                    "UMAP fit on train; test transformed. Community IDs are independent. Triangle: anatomy; circle: BOLD."
                    if args.umap_space == "modalities"
                    else "UMAP fit on train; test transformed. Independent communities; one point per subject."
                ),
                ha="center",
                fontsize=18,
            )
            fig.tight_layout(rect=[0, 0.04, 1, 0.95])
            fig.savefig(output / f"{stem}.png", dpi=args.umap_dpi)
            logging.info("GRIDLESS V3 wrote %s", output / f"{stem}.png")
            plt.close(fig)

    # generates the json object with from the leiden communities
    # Static JSON payload: safe embedding; selectors update coordinates/colors locally.
    encoded = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    html = """<!doctype html><html><head><meta charset="utf-8"><title>Leiden communities on UMAP</title>
<style>body{font:15px sans-serif;margin:24px;color:#162536}select{padding:7px;margin:8px}#plot{height:78vh;min-height:600px}</style>
<script>__PLOTLY__</script></head><body><h2>Leiden communities on fixed 3D UMAP coordinates</h2>
<label>Combination <select id="combo"></select></label><div id="note"></div><div id="plot"></div>
<script>const D=__DATA__;const selector=document.getElementById('combo');
D.combinations.forEach((c,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`k=${c.k}, resolution=${c.resolution}`;selector.appendChild(o)});
document.getElementById('note').textContent=D.note;
function draw(){const c=D.combinations[Number(selector.value)];let traces=[];
['train','test'].forEach((split,panel)=>{let q=D.coords[split],part=c.splits[split],M=q.modalities.length;
Object.keys(part.palette).forEach(label=>{q.modalities.forEach((mod,j)=>{let x=[],y=[],z=[],text=[];
part.labels.forEach((v,i)=>{if(v===Number(label)){let n=i*M+j;x.push(q.x[n]);y.push(q.y[n]);z.push(q.z[n]);text.push(`${split}: ${q.subject_id[n]}<br>site=${q.site[n]}<br>${mod}<br>community=${label}`)}});
traces.push({type:'scatter3d',mode:'markers',x,y,z,text,hoverinfo:'text',name:`${split} C${label} ${mod}`,scene:panel?'scene2':'scene',marker:{size:5,opacity:.7,color:part.palette[label],symbol:mod==='thick'?'diamond':'circle'}})})})});
Plotly.react('plot',traces,{title:`Epoch ${D.epoch} | k=${c.k}, resolution=${c.resolution} | Leiden seeds train=${c.splits.train.seed}, test=${c.splits.test.seed}`,scene:{domain:{x:[0,.49],y:[0,1]},xaxis:{title:{text:'Train UMAP 1',font:{size:14}},range:D.bounds[0],showgrid:false,showbackground:false,zeroline:false,tickfont:{size:12}},yaxis:{title:{text:'UMAP 2',font:{size:14}},range:D.bounds[1],showgrid:false,showbackground:false,zeroline:false,tickfont:{size:12}},zaxis:{title:{text:'UMAP 3',font:{size:14}},range:D.bounds[2],showgrid:false,showbackground:false,zeroline:false,tickfont:{size:12}},aspectmode:'data'},scene2:{domain:{x:[.51,1],y:[0,1]},xaxis:{title:{text:'Test UMAP 1',font:{size:14}},range:D.bounds[0],showgrid:false,showbackground:false,zeroline:false,tickfont:{size:12}},yaxis:{title:{text:'UMAP 2',font:{size:14}},range:D.bounds[1],showgrid:false,showbackground:false,zeroline:false,tickfont:{size:12}},zaxis:{title:{text:'UMAP 3',font:{size:14}},range:D.bounds[2],showgrid:false,showbackground:false,zeroline:false,tickfont:{size:12}},aspectmode:'data'},legend:{font:{size:10}},uirevision:`epoch-${D.epoch}`},{responsive:true});}
selector.onchange=draw;draw();</script></body></html>"""
    html = html.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", encoded)
    (output / "umap_communities_3d.html").write_text(html, encoding="utf-8")
    (output / "community_plot_manifest_3d.json").write_text(
        json.dumps(
            dict(
                epoch=epoch,
                space=args.umap_space,
                note=payload["note"],
                combinations=[
                    dict(
                        k=c["k"],
                        resolution=c["resolution"],
                        train_seed=c["splits"]["train"]["seed"],
                        test_seed=c["splits"]["test"]["seed"],
                    )
                    for c in payload["combinations"]
                ],
            ),
            indent=2,
        )
    )
    logging.info(
        "Saved epoch %d UMAP selector and %d PNGs",
        epoch,
        0 if args.umap_no_png else len(combos),
    )


def export_umap_communities(args):
    """Export checkpoint-wise UMAP plots using existing primary Leiden labels.

    The sweep directory contains ``labels/{split}/simclr_epoch_XXXX/*.npz``.
    Process every matching snapshot within epoch bounds, one at a time on CPU.
    --umap-only leaves stability.tsv, saved labels, and mesh plots untouched.
    """
    from threadpoolctl import threadpool_limits

    projections = args.input_dir.expanduser().resolve()
    sweep = (args.sweep_dir or args.output_dir).expanduser().resolve()
    output = args.output_dir.expanduser().resolve() / "umap_communities"
    output.mkdir(parents=True, exist_ok=True)
    snapshots = []
    for folder in projections.glob("simclr_epoch_*"):
        match = re.fullmatch(r"simclr_epoch_(\d+)", folder.name)
        if match and folder.is_dir():
            epoch = int(match.group(1))
            if epoch >= args.epoch_min and (
                args.epoch_max is None or epoch <= args.epoch_max
            ):
                snapshots.append((epoch, folder))
    snapshots.sort()
    if not snapshots or len({e for e, _ in snapshots}) != len(snapshots):
        raise ValueError("No matching snapshots or duplicate numeric epochs")
    with threadpool_limits(limits=args.cpu_threads):
        for number, (epoch, folder) in enumerate(snapshots, 1):
            logging.info(
                "UMAP checkpoint %d/%d epoch=%d", number, len(snapshots), epoch
            )
            destination = output / f"simclr_epoch_{epoch:04d}"
            destination.mkdir(parents=True, exist_ok=True)
            current = epoch_settings(args, destination)
            data = read_umap_data(folder)
            partitions = load_epoch_partitions(sweep / "labels", epoch, data, current)
            xy = obtain_umap_coordinates(folder, destination, data, current)
            render_community_umaps(destination, epoch, data, xy, partitions, current)
    logging.info("UMAP export complete: %s", output)




def main():
    """Run only the 3D export, retaining all original sweep and 2D files."""
    args = parse_args()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.output_dir / 'umap_3d.log')])
    logging.info("GRIDLESS V3: %s | XYZ labels=14 pt; ticks=12 pt; grids disabled", Path(__file__).resolve())
    export_umap_communities(args)


if __name__ == '__main__':
    main()
