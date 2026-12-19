"""Evaluation (v2 protocol): compare several conditions (base model, LoRA checkpoints, LoRA strengths)
with standard subject-fidelity metrics, face-cropped mood accuracy, confidence intervals,
confusion matrices, memorization and diversity checks.

Each condition is a folder made by make_eval_grid.py (it contains eval_log.json).

  python src/evaluate.py --out outputs/results/v3 \
      --cond base=eval10/base step500=eval10/step500 step1000=eval10/step1000 \
             s07=eval10/step1000_s07 s04=eval10/step1000_s04 \
      --refs dataset/reference --train dataset/train \
      --face 0.45 0.45 0.7 0.4

Metrics (per condition, mean with 95% bootstrap CI):
  DINO        similarity to your held-out reference images (DINOv2) -> is it YOUR pet?
  CLIP-I      same, with CLIP image features (your old "consistency")
  CLIP-T      image vs. its mood text (whole image)
  mood_acc    zero-shot mood accuracy on the WHOLE image (chance = 1/#moods)
  face_acc    zero-shot mood accuracy on the FACE CROP only
  memorize    highest DINO similarity to any TRAINING image (near 1.0 = copying)
  diversity   1 - mean pairwise DINO similarity within each mood (higher = more varied)
DINO / CLIP-I / CLIP-T follow the DreamBooth paper (Ruiz et al., 2023).

Outputs in --out: results.json, summary.csv, per_mood.csv, summary.md and figures
(fig_metrics.png, fig_confusion.png, fig_tradeoff.png, fig_nearest_neighbors.png).
"""
import argparse
import csv
import json
import os

import numpy as np

import config

CLIP_ID = "openai/clip-vit-large-patch14"
DINO_ID = "facebook/dinov2-base"

# Words CLIP uses to recognise each mood. Unknown moods fall back to the mood name.
# Neutral, affect-only descriptions (no eyes, mouths or sparkles) for the judge sensitivity check.
NEUTRAL_DESCRIPTIONS = {
    "happy": ["happy", "cheerful", "content"],
    "excited": ["excited", "thrilled", "very excited"],
    "sulky": ["sulky", "grumpy", "annoyed"],
    "sleepy": ["sleepy", "drowsy", "tired"],
    "sad": ["sad", "gloomy", "unhappy"],
}
MOOD_DESCRIPTIONS = {
    "happy": ["happy", "smiling", "cheerful"],
    "excited": ["excited", "thrilled", "overjoyed with sparkling eyes"],
    "sulky": ["sulky", "annoyed", "pouting"],
    "sleepy": ["sleepy", "asleep", "drowsy"],
    "sad": ["sad", "crying", "unhappy"],
}
TEMPLATES = ["a cartoon character with a {} face",
             "a cute cartoon creature that looks {}",
             "a drawing of a {} cartoon face"]


# ----------------------------------------------------------------------------- embedding models
class Embedder:
    """Wraps CLIP and DINOv2. All outputs are L2-normalised numpy arrays."""

    def __init__(self, device):
        import torch
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
        self.torch, self.device = torch, device
        self.clip = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.dino = AutoModel.from_pretrained(DINO_ID).to(device).eval()
        self.dino_proc = AutoImageProcessor.from_pretrained(DINO_ID)

    def _norm(self, e):
        e = e.float().cpu().numpy()
        return e / np.linalg.norm(e, axis=-1, keepdims=True)

    def clip_images(self, imgs):
        with self.torch.no_grad():
            x = self.clip_proc(images=imgs, return_tensors="pt").to(self.device)
            pooled = self.clip.vision_model(pixel_values=x["pixel_values"]).pooler_output
            return self._norm(self.clip.visual_projection(pooled))

    def clip_texts(self, texts):
        with self.torch.no_grad():
            x = self.clip_proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            pooled = self.clip.text_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).pooler_output
            return self._norm(self.clip.text_projection(pooled))

    def dino_images(self, imgs):
        with self.torch.no_grad():
            x = self.dino_proc(images=imgs, return_tensors="pt").to(self.device)
            return self._norm(self.dino(**x).pooler_output)


def batched(fn, items, bs=16):
    return np.concatenate([fn(items[i:i + bs]) for i in range(0, len(items), bs)], axis=0)


# ----------------------------------------------------------------------------- helpers
def load_images(paths):
    from PIL import Image
    return [Image.open(p).convert("RGB") for p in paths]


def face_crop(img, box):
    cx, cy, w, h = box
    W, H = img.size
    return img.crop((int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)))


def list_images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith((".png", ".jpg", ".jpeg")))


def bootstrap_ci(values, n=2000, seed=0):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mood_text_bank(emb, moods):
    """One averaged text embedding per mood (prompt ensembling = more stable zero-shot)."""
    bank = []
    for m in moods:
        words = MOOD_DESCRIPTIONS.get(m, [m])
        t = emb.clip_texts([tpl.format(w) for tpl in TEMPLATES for w in words]).mean(axis=0)
        bank.append(t / np.linalg.norm(t))
    return np.stack(bank)


# ----------------------------------------------------------------------------- core analysis
def evaluate_condition(name, folder, emb, moods, refs, train, mood_bank, box):
    log = json.load(open(os.path.join(folder, "eval_log.json")))["images"]
    log = [i for i in log if i["mood"] in moods]
    paths = [os.path.join(folder, i["file"]) for i in log]
    labels = np.array([moods.index(i["mood"]) for i in log])
    imgs = load_images(paths)
    faces = [face_crop(im, box) for im in imgs]

    dino = batched(emb.dino_images, imgs)
    clip_i = batched(emb.clip_images, imgs)
    clip_f = batched(emb.clip_images, faces)

    per_img = {
        "DINO": (dino @ refs["dino"].T).mean(axis=1),
        "CLIP-I": (clip_i @ refs["clip"].T).mean(axis=1),
        "CLIP-T": (clip_i * mood_bank[labels]).sum(axis=1),
        "mood_acc": ((clip_i @ mood_bank.T).argmax(axis=1) == labels).astype(float),
        "face_acc": ((clip_f @ mood_bank.T).argmax(axis=1) == labels).astype(float),
    }
    nn_sim = dino @ train["dino"].T                    # [n_gen, n_train]
    per_img["memorize"] = nn_sim.max(axis=1)

    # diversity: 1 - mean pairwise DINO similarity, computed within each mood
    div_vals = []
    for k in range(len(moods)):
        e = dino[labels == k]
        if len(e) > 1:
            s = e @ e.T
            div_vals.append(1 - s[np.triu_indices(len(e), 1)].mean())
    preds_face = (clip_f @ mood_bank.T).argmax(axis=1)
    conf = np.zeros((len(moods), len(moods)), dtype=int)
    for t, p in zip(labels, preds_face):
        conf[t, p] += 1

    summary = {m: bootstrap_ci(v) for m, v in per_img.items()}
    summary["diversity"] = (float(np.mean(div_vals)), float(np.min(div_vals)), float(np.max(div_vals)))
    per_mood = {moods[k]: {m: float(v[labels == k].mean()) for m, v in per_img.items()} for k in range(len(moods))}
    nn_pairs = [(paths[i], train["paths"][int(nn_sim[i].argmax())], float(nn_sim[i].max())) for i in range(len(paths))]
    return {"name": name, "n_images": len(paths), "summary": summary, "per_mood": per_mood,
            "confusion": conf.tolist(), "nn_pairs": nn_pairs}


# ----------------------------------------------------------------------------- outputs
METRICS = ["DINO", "CLIP-I", "CLIP-T", "mood_acc", "face_acc", "memorize", "diversity"]


def write_tables(results, moods, out):
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "n"] + [f"{m}{s}" for m in METRICS for s in ("", "_lo", "_hi")])
        for r in results:
            w.writerow([r["name"], r["n_images"]] + [round(x, 4) for m in METRICS for x in r["summary"][m]])
    with open(os.path.join(out, "per_mood.csv"), "w", newline="") as f:
        w = csv.writer(f)
        cols = ["DINO", "CLIP-I", "CLIP-T", "mood_acc", "face_acc", "memorize"]
        w.writerow(["condition", "mood"] + cols)
        for r in results:
            for m in moods:
                w.writerow([r["name"], m] + [round(r["per_mood"][m][c], 4) for c in cols])
    lines = [f"Chance mood accuracy = {1 / len(moods):.2f}. Values are means with 95% bootstrap CIs "
             "(diversity: mean, min-max over moods).", "",
             "| Condition | n | " + " | ".join(METRICS) + " |",
             "|---|---|" + "---|" * len(METRICS)]
    for r in results:
        cells = [f"{r['summary'][m][0]:.3f} ({r['summary'][m][1]:.3f}-{r['summary'][m][2]:.3f})" for m in METRICS]
        lines.append(f"| {r['name']} | {r['n_images']} | " + " | ".join(cells) + " |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot_all(results, moods, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["name"] for r in results]

    # 1) metric bars with CIs
    show = ["DINO", "CLIP-I", "CLIP-T", "face_acc", "mood_acc"]
    fig, axes = plt.subplots(1, len(show), figsize=(3.2 * len(show), 3.4))
    for ax, m in zip(axes, show):
        mean = [r["summary"][m][0] for r in results]
        err = [[mu - r["summary"][m][1] for mu, r in zip(mean, results)],
               [r["summary"][m][2] - mu for mu, r in zip(mean, results)]]
        ax.bar(names, mean, yerr=err, capsize=4, color="#7aa6d6")
        if m.endswith("acc"):
            ax.axhline(1 / len(moods), ls="--", c="gray", lw=1, label="chance")
            ax.set_ylim(0, 1)
            ax.legend(fontsize=7, loc="upper left")
        else:
            lo = min(r["summary"][m][1] for r in results)
            hi = max(r["summary"][m][2] for r in results)
            pad = 0.25 * (hi - lo) + 0.01
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(m)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_metrics.png"), dpi=150)
    plt.close(fig)

    # 2) confusion matrices (face crop)
    fig, axes = plt.subplots(1, len(results), figsize=(3.2 * len(results), 3.2), squeeze=False)
    for ax, r in zip(axes[0], results):
        c = np.array(r["confusion"])
        ax.imshow(c, cmap="Blues", vmin=0, vmax=max(1, c.sum(axis=1).max()))
        for i in range(len(moods)):
            for j in range(len(moods)):
                ax.text(j, i, c[i, j], ha="center", va="center", fontsize=9)
        ax.set_xticks(range(len(moods)), moods, rotation=45, fontsize=8)
        ax.set_yticks(range(len(moods)), moods, fontsize=8)
        ax.set_title(r["name"], fontsize=10)
        ax.set_xlabel("predicted (face crop)", fontsize=8)
    axes[0][0].set_ylabel("intended mood", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_confusion.png"), dpi=150)
    plt.close(fig)

    # 3) consistency vs diversity tradeoff
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for r in results:
        x, y = r["summary"]["diversity"][0], r["summary"]["DINO"][0]
        ax.scatter(x, y, s=50)
        ax.annotate(r["name"], (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("diversity within mood (1 - mean pairwise DINO)")
    ax.set_ylabel("consistency with reference pet (DINO)")
    ax.set_title("Consistency vs. diversity")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_tradeoff.png"), dpi=150)
    plt.close(fig)

    # 4) nearest training neighbours for the most "copied" images of the last condition
    from PIL import Image
    r = max(results, key=lambda x: x["summary"]["memorize"][0])
    pairs = sorted(r["nn_pairs"], key=lambda p: -p[2])[:4]
    fig, axes = plt.subplots(2, len(pairs), figsize=(2.6 * len(pairs), 5.4), squeeze=False)
    for j, (g, t, s) in enumerate(pairs):
        axes[0][j].imshow(Image.open(g))
        axes[0][j].set_title(f"generated\n{os.path.basename(g)}", fontsize=7)
        axes[1][j].imshow(Image.open(t))
        axes[1][j].set_title(f"closest training image\nDINO sim {s:.3f}", fontsize=7)
        for ax in (axes[0][j], axes[1][j]):
            ax.axis("off")
    fig.suptitle(f"Memorization check ({r['name']}): most similar generated/training pairs", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_nearest_neighbors.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cond", nargs="+", required=True, help="name=folder pairs, in display order")
    p.add_argument("--refs", default="dataset/reference")
    p.add_argument("--train", default="dataset/train")
    p.add_argument("--face", nargs=4, type=float, default=list(config.FACE_BOX),
                   metavar=("CX", "CY", "W", "H"), help="face box as fractions (same numbers as the inpaint oval)")
    p.add_argument("--out", default="outputs/results")
    p.add_argument("--descriptions", choices=["original", "neutral"], default="original",
                   help="mood text used by the CLIP judge; 'neutral' = sensitivity check")
    a = p.parse_args()
    global MOOD_DESCRIPTIONS
    if a.descriptions == "neutral":
        MOOD_DESCRIPTIONS = NEUTRAL_DESCRIPTIONS
    os.makedirs(a.out, exist_ok=True)

    moods = list(config.MOODS)
    device, _ = config.get_device()
    emb = Embedder(device)
    return run(a, moods, emb)


def run(a, moods, emb):
    ref_paths, train_paths = list_images(a.refs), list_images(a.train)
    ref_imgs, train_imgs = load_images(ref_paths), load_images(train_paths)
    refs = {"dino": batched(emb.dino_images, ref_imgs), "clip": batched(emb.clip_images, ref_imgs)}
    train = {"dino": batched(emb.dino_images, train_imgs), "paths": train_paths}
    mood_bank = mood_text_bank(emb, moods)

    results = []
    for spec in a.cond:
        name, folder = spec.split("=", 1)
        print(f"evaluating {name} ({folder}) ...")
        results.append(evaluate_condition(name, folder, emb, moods, refs, train, mood_bank, a.face))

    json.dump({"moods": moods, "face_box": a.face, "descriptions": getattr(a, "descriptions", "original"), "results": results},
              open(os.path.join(a.out, "results.json"), "w"), indent=1)
    write_tables(results, moods, a.out)
    plot_all(results, moods, a.out)
    print(f"\nSaved tables and figures to {a.out}/")
    return results


if __name__ == "__main__":
    main()
