"""
Kipling's "If-" -> clauses -> embeddings -> loss-kernel proxy -> graph -> 5 clusters.

Reproduces steps 2-5 of the walkthrough. Run:  python pipeline.py            (build everything)
                                               python pipeline.py --verify   (build, then compare to reference/)
Each function below is one step; walkthrough.ipynb calls them one at a time and explains them.

The method follows the original analysis package exactly (same model, temperature, 85th-percentile
edge cut, Louvain seed 42), so the clusters can be compared with the originals in reference/.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).parent
DATA, FIG, REF = ROOT / "data", ROOT / "figures", ROOT / "reference"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TAU = 0.5            # temperature
EDGE_PERCENTILE = 85  # keep the strongest 15% of links
SEED = 42            # Louvain seed

# Louvain gives anonymous community numbers (0..4). The song-unit names below are a human reading
# of what each group is about; the code only finds the groups, it does not name them.
UNITS = {
    4: ("RED",    "#d9453a", "community of others; owned by none"),
    1: ("BLUE",   "#3b78c9", "keep going when you're running on empty"),
    0: ("YELLOW", "#e8b923", "don't become what hurts you"),
    2: ("GREEN",  "#4f9a4f", "build with what's left"),
    3: ("ORANGE", "#ee7f26", "the crowd's verdict doesn't name you"),
}

# ---------------------------------------------------------------- step 2: clauses
def load_clauses(path=DATA / "poem.txt"):
    """One 'clause' per printed line of the poem (32 lines). Honest label: these are lines, not grammatical clauses."""
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [{"id": i + 1, "text": t, "line": i + 1} for i, t in enumerate(lines)]

# ---------------------------------------------------------------- step 3: embeddings + kernel proxy
def embed(texts, model_name=MODEL_NAME):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name).encode(texts, show_progress_bar=False)

def temperature_scale(sim, temperature=TAU):
    """Shift similarities so the smallest is 0, exponentiate at the given temperature, normalise each row to sum to 1.
    Low temperature = sharp (only the closest neighbours count); high = flat (everything counts a bit).
    Note: row-normalising makes the matrix slightly asymmetric (A's view of B != B's view of A)."""
    shifted = sim - sim.min()
    e = np.exp(shifted / temperature)
    return e / e.sum(axis=1, keepdims=True)

def kernel_proxy(embeddings, temperature=TAU):
    sim = cosine_similarity(embeddings)
    return sim, temperature_scale(sim, temperature)

# ---------------------------------------------------------------- step 4: graph
def build_graph(soft, clauses, percentile=EDGE_PERCENTILE):
    threshold = np.percentile(soft, percentile)
    G = nx.Graph()
    for i, c in enumerate(clauses):
        G.add_node(i, label=f"L{c['line']}", text=c["text"])
    n = len(clauses)
    for i in range(n):
        for j in range(i + 1, n):          # upper triangle only, as in the original analysis
            if soft[i, j] > threshold:
                G.add_edge(i, j, weight=float(soft[i, j]))
    return G, float(threshold)

# ---------------------------------------------------------------- step 5: Louvain
def cluster(G, seed=SEED):
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    cmap = {n: cid for cid, comm in enumerate(comms) for n in comm}
    return comms, cmap

def partition_signature(comms):
    """Order-independent form of a clustering (set of frozensets of 0-based node ids)."""
    return {frozenset(int(n) for n in c) for c in comms}

# ---------------------------------------------------------------- figures
def save(fig, path, **kw):
    """Write both PNG (local) and SVG (what the README shows) next to each other."""
    path = Path(path)
    fig.savefig(path.with_suffix(".png"), dpi=150, **kw); fig.savefig(path.with_suffix(".svg"), **kw); plt.close(fig)

def grouped_layout(G, cmap):
    """Put each Louvain group on its own spot of a big circle, then relax nodes inside it (so the groups are easy to see)."""
    ids = sorted(UNITS, key=lambda c: ["RED", "BLUE", "YELLOW", "GREEN", "ORANGE"].index(UNITS[c][0]))
    centres = {c: 2.2 * np.array([np.cos(2 * np.pi * k / 5 + np.pi / 2), np.sin(2 * np.pi * k / 5 + np.pi / 2)]) for k, c in enumerate(ids)}
    pos = {}
    for c in ids:
        nodes = [n for n in G.nodes() if cmap[n] == c]
        sub = nx.circular_layout(G.subgraph(nodes), scale=0.75)
        for n in nodes: pos[n] = centres[c] + sub[n]
    return pos

def draw_graph(G, cmap, path):
    pos = grouped_layout(G, cmap)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    within = [(u, v) for u, v in G.edges() if cmap[u] == cmap[v]]
    across = [(u, v) for u, v in G.edges() if cmap[u] != cmap[v]]
    nx.draw_networkx_edges(G, pos, edgelist=across, alpha=0.30, width=1.0, edge_color="#777", ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=within, alpha=0.9, width=2.4, edge_color="#222", ax=ax)
    nx.draw_networkx_nodes(G, pos, node_color=[UNITS[cmap[n]][1] for n in G.nodes()],
                           node_size=640, edgecolors="#333", linewidths=0.8, ax=ax)
    nx.draw_networkx_labels(G, pos, {n: str(n + 1) for n in G.nodes()}, font_size=9, font_weight="bold", ax=ax)
    for cid, (name, col, idea) in UNITS.items():
        ax.scatter([], [], c=col, s=140, edgecolors="#333", label=f"{name}: {idea}")
    ax.plot([], [], c="#222", lw=2.4, label=f"link inside a group ({len(within)})"); ax.plot([], [], c="#777", lw=1, alpha=.5, label=f"link between groups ({len(across)})")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=9)
    ax.set_title("Kipling's \"If-\": 32 lines linked by similarity (strongest 15% of links)\nnumber = line in the poem; colour = Louvain group", fontsize=11)
    ax.axis("off"); ax.set_aspect("equal")
    fig.tight_layout(); save(fig, path, bbox_inches="tight")

def draw_clusters(comms, cmap, clauses, path):
    order = sorted(UNITS, key=lambda c: ["RED", "BLUE", "YELLOW", "GREEN", "ORANGE"].index(UNITS[c][0]))
    members = {cid: sorted(int(n) for n in comm) for cid, comm in enumerate(comms)}
    fig, axes = plt.subplots(5, 1, figsize=(11, 13), gridspec_kw={"height_ratios": [max(2, len(members[c]) + 1) for c in order]})
    for ax, cid in zip(axes, order):
        name, col, idea = UNITS[cid]
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, fc=col, alpha=0.13, ec=col, lw=2))
        ax.text(0.01, 0.97, f"{name}  (Louvain group {cid}, {len(members[cid])} lines): {idea}", va="top", fontsize=11, fontweight="bold", color="#222")
        k = len(members[cid])
        for r, n in enumerate(members[cid]):
            ax.text(0.02, 0.84 - r * (0.78 / max(k, 1)), f"{n + 1:>2}  {clauses[n]['text']}", va="top", fontsize=9.5, family="monospace")
    fig.suptitle("The five groups, by song unit (RED, BLUE, YELLOW, GREEN, ORANGE)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); save(fig, path)

def draw_heatmap(soft, comms, cmap, path):
    n = soft.shape[0]
    order = [n_ for cid in sorted(UNITS, key=lambda c: ["RED", "BLUE", "YELLOW", "GREEN", "ORANGE"].index(UNITS[c][0]))
             for n_ in sorted(int(x) for x in comms[cid])]
    sym = (soft + soft.T) / 2
    sym = sym.copy(); np.fill_diagonal(sym, np.nan)   # a line is always most like itself; hide that so the rest is visible
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, idx, title in [(axes[0], list(range(n)), "Poem order (line 1 to 32)"), (axes[1], order, "Regrouped by cluster: blocks appear")]:
        ax.imshow(sym[np.ix_(idx, idx)], cmap="viridis", vmin=np.nanpercentile(sym, 2), vmax=np.nanpercentile(sym, 99))
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels([i + 1 for i in idx], fontsize=6, rotation=90); ax.set_yticklabels([i + 1 for i in idx], fontsize=6)
        ax.set_title(title)
    pos = 0
    for cid in sorted(UNITS, key=lambda c: ["RED", "BLUE", "YELLOW", "GREEN", "ORANGE"].index(UNITS[c][0])):
        k = len(comms[cid]); axes[1].add_patch(plt.Rectangle((pos - .5, pos - .5), k, k, fill=False, ec=UNITS[cid][1], lw=2.5)); pos += k
    fig.suptitle("Soft similarity (temperature-scaled cosine, tau=0.5), a line with itself left blank: brighter = more alike", fontsize=12)
    fig.tight_layout(); save(fig, path)

# ---------------------------------------------------------------- how stable is the clustering?
def stability(G, ref_comms, seeds=range(50)):
    ref_labels = np.zeros(G.number_of_nodes(), int)
    for cid, c in enumerate(ref_comms):
        for n in c: ref_labels[n] = cid
    exact, aris, ncs = 0, [], []
    for s in seeds:
        comms, cmap = cluster(G, seed=s)
        lab = np.array([cmap[i] for i in range(G.number_of_nodes())])
        aris.append(adjusted_rand_score(ref_labels, lab)); ncs.append(len(comms))
        exact += partition_signature(comms) == partition_signature(ref_comms)
    return {"seeds": len(list(seeds)), "identical_to_seed42": int(exact),
            "mean_adjusted_rand": float(np.mean(aris)), "min_adjusted_rand": float(np.min(aris)),
            "n_communities_range": [int(min(ncs)), int(max(ncs))]}

# ---------------------------------------------------------------- verify against the originals
def verify(emb, soft, comms, clauses, out):
    ref_summary = json.loads((REF / "summary.json").read_text())
    ref_clauses = json.loads((REF / "clauses.json").read_text())
    ref_emb = np.loadtxt(REF / "embeddings.csv", delimiter=","); ref_soft = np.loadtxt(REF / "soft_sim_tau0.5.csv", delimiter=",")
    ref_sig = {frozenset(v) for v in ref_summary["communities"].values()}
    ref_ids = {frozenset(v): int(k) for k, v in ref_summary["communities"].items()}
    new_ids = {frozenset(int(n) for n in c): cid for cid, c in enumerate(comms)}
    res = {
        "clauses_identical": clauses == ref_clauses,
        "embeddings_max_abs_diff": float(np.abs(emb - ref_emb).max()),
        "soft_sim_max_abs_diff": float(np.abs(soft - ref_soft).max()),
        "same_five_groups_of_lines": partition_signature(comms) == ref_sig,
        "same_community_ids_as_original": all(new_ids.get(k) == v for k, v in ref_ids.items()),
        "n_communities": len(comms),
    }
    res["PASS"] = bool(res["clauses_identical"] and res["same_five_groups_of_lines"] and res["same_community_ids_as_original"]
                       and res["embeddings_max_abs_diff"] < 1e-4 and res["soft_sim_max_abs_diff"] < 1e-6)
    Path(out).write_text(json.dumps(res, indent=2)); return res

# ---------------------------------------------------------------- cluster table (markdown)
def cluster_table(comms, clauses):
    rows = []
    for cid in sorted(UNITS, key=lambda c: ["RED", "BLUE", "YELLOW", "GREEN", "ORANGE"].index(UNITS[c][0])):
        name, _, idea = UNITS[cid]
        for n in sorted(int(x) for x in comms[cid]):
            rows.append(f"| {name} | {cid} | {n + 1} | {clauses[n]['text']} |")
    return "| Unit | Louvain group | Line | Kipling's words |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--verify", action="store_true"); ap.add_argument("--stability", action="store_true")
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    clauses = load_clauses(); (DATA / "clauses.json").write_text(json.dumps(clauses, indent=2, ensure_ascii=False))
    print(f"step 2: {len(clauses)} clauses")
    emb = embed([c["text"] for c in clauses]); np.save(DATA / "embeddings.npy", emb)
    sim, soft = kernel_proxy(emb); np.save(DATA / "soft_sim_tau0.5.npy", soft)
    print(f"step 3: embeddings {emb.shape}, soft similarity {soft.shape}")
    G, thr = build_graph(soft, clauses)
    print(f"step 4: graph with {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, threshold {thr:.6f}")
    comms, cmap = cluster(G)
    print("step 5: groups:", {UNITS[c][0]: sorted(n + 1 for n in comm) for c, comm in enumerate(comms)})
    summary = {"n_clauses": len(clauses), "n_communities": len(comms),
               "communities": {str(c): [int(n) for n in comm] for c, comm in enumerate(comms)},
               "threshold": thr, "model": "all-MiniLM-L6-v2", "temperature": TAU, "louvain_seed": SEED,
               "unit_of_community": {str(c): UNITS[c][0] for c in UNITS}}
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2))
    draw_graph(G, cmap, FIG / "clause_graph.png"); draw_clusters(comms, cmap, clauses, FIG / "clusters.png"); draw_heatmap(soft, comms, cmap, FIG / "kernel_heatmap.png")
    (DATA / "cluster_table.md").write_text(cluster_table(comms, clauses))
    print("figures + data written")
    if a.stability:
        s = stability(G, comms); (DATA / "stability.json").write_text(json.dumps(s, indent=2)); print("stability:", s)
    if a.verify:
        r = verify(emb, soft, comms, clauses, DATA / "verify_report.json"); print("verify:", json.dumps(r, indent=2))
        sys.exit(0 if r["PASS"] else 1)

if __name__ == "__main__":
    main()
