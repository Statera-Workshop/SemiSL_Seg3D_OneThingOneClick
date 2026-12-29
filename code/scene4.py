"""scene4.py - LiDAR point segmentation: supervised, semi-supervised and weakly supervised methods, first-pass check (S-train).

    python p4/scene4.py --model rangenetpp      # rangenetpp cylinder3d lasermix less otoc
Data: data/p4_scene.npz (KITTI object scans, 16384 points; classes background, vehicle, pedestrian, cyclist from the 3D boxes, not the
SemanticKITTI classes). Metric: point mIoU on the val list.
References: rangenetpp, cylinder3d - the predictions scored against another scan (position prior), + 0.05 needed;
lasermix - the same network and steps on the labelled 10 % of the scans; less, otoc - the same network and steps on the clicks only.
Pass: loss decreased and mIoU above the reference. Compact re-implementations of the main idea of each paper, not the authors' code.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed
from ptssl_scene import UNet, augment, sample, voxelize

NOTES = {
    "rangenetpp": "RangeNet++ (Milioto et al. 2019): 2D encoder-decoder on the spherical range image, predictions returned to all points "
                  "with a k-nearest-neighbour vote in range. Workshop: 64 x 512 image of the front view, small residual encoder",
    "cylinder3d": "Cylinder3D (Zhu et al. 2021): cylindrical partition, asymmetrical residual blocks (1x3x3 + 3x1x3 kernels), "
                  "dimension-decomposed context and a point-wise refinement. Workshop: dense 128 x 128 x 16 cylinder grid",
    "lasermix": "LaserMix (Kong et al. 2023): labelled and unlabelled scans interlaced by laser inclination bands, EMA teacher pseudo "
                "labels (0.9), consistency of the mixed scans; 10 % of the scans labelled",
    "less": "LESS (Liu et al. 2022): clicks spread inside geometric components, component votes as propagated labels, negative "
            "labels, class prototypes. Workshop: components are connected cells above the ground grid",
    "otoc": "One Thing One Click (Liu et al. 2021): one labelled point per object, label propagation over super-voxels with a learned "
            "feature affinity, three self-training rounds",
}
N = 4


def rb(i, o, s=(1, 1)):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1, True),
                         nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1, True))


class RangeNet(nn.Module):
    H, W = 64, 512

    def __init__(self):
        super().__init__()
        ch = (32, 64, 128, 256)
        self.i = rb(5, ch[0])
        self.d = nn.ModuleList([rb(a, b, (1, 2) if n == 0 else (2, 2)) for n, (a, b) in enumerate(zip(ch, ch[1:]))])
        self.u = nn.ModuleList([rb(b + a, a) for a, b in zip(ch, ch[1:])])
        self.o = nn.Conv2d(ch[0], N, 1)

    def cells(self, p):
        r = p.norm(dim=-1)
        el, az = torch.asin((p[..., 2] / r.clamp_min(0.5)).clamp(-1, 1)), torch.atan2(p[..., 1], p[..., 0].clamp_min(0.01))
        i = ((0.05 - el) / 0.49 * self.H).long().clamp(0, self.H - 1)
        j = ((az + np.pi / 2) / np.pi * self.W).long().clamp(0, self.W - 1)
        return i, j, r

    def forward(self, p, knn=False):
        B, H, W = len(p), self.H, self.W
        i, j, r = self.cells(p)
        k = torch.arange(B, device=p.device)[:, None] * H * W + i * W + j
        o = torch.argsort(r.flatten(), descending=True)                                             # the nearest point wins its pixel
        f = torch.cat([p / 25, (r / 25)[..., None], torch.ones_like(r)[..., None]], -1).reshape(-1, 5)
        g = torch.zeros(B * H * W, 5, device=p.device)
        kf = k.flatten()[o]
        if p.is_cuda:                                                                              # duplicate writes have no fixed order on the GPU
            m = torch.full((B * H * W,), 1e9, device=p.device).scatter_reduce(0, k.flatten(), r.flatten(), "amin")
            w = r.flatten() <= m[k.flatten()] + 1e-6
            g[k.flatten()[w]] = f[w]
        else:
            g[kf] = f[o]
        hs = [self.i(g.view(B, H, W, 5).permute(0, 3, 1, 2))]
        for d in self.d:
            hs.append(d(hs[-1]))
        h = hs[-1]
        for n in range(len(self.u) - 1, -1, -1):
            h = self.u[n](torch.cat([F.interpolate(h, size=hs[n].shape[2:], mode="nearest"), hs[n]], 1))
        lo = self.o(h).float()
        out = lo.permute(0, 2, 3, 1).reshape(-1, N)[k]
        if not knn:
            return out
        rg = g.view(B, 1, H, W, 5)[..., 3] * 25                                                     # 5 x 5 window, 5 nearest in range
        rr = torch.where(g.view(B, 1, H, W, 5)[..., 4] > 0, rg, torch.full_like(rg, 1e3))
        nr = F.unfold(rr, 5, padding=2).view(B, 25, H * W)
        nl = F.unfold(lo.argmax(1, keepdim=True).float(), 5, padding=2).view(B, 25, H * W).long()
        c = (i * W + j)[:, None].expand(-1, 25, -1)
        dr = (nr.gather(2, c) - r[:, None]).abs()
        d5, t = dr.topk(5, dim=1, largest=False)
        v = F.one_hot(nl.gather(2, c).gather(1, t), N).float() * (d5 < 1.0)[..., None]
        v = v.sum(1)
        return torch.where(v.sum(-1, keepdim=True) > 0, v, out.softmax(-1))


class Cyl(nn.Module):
    """cylindrical grid: rho 0..58 m, azimuth -90..90 deg, z -3..1 m"""
    def __init__(self):
        super().__init__()
        def ab(i, o, s=1):                                                                          # asymmetrical residual block
            f = lambda a, b, k, st: nn.Sequential(nn.Conv3d(a, b, k, st, tuple(x // 2 for x in k), bias=False),  # noqa: E731
                                                  nn.BatchNorm3d(b), nn.ReLU(True))
            return nn.ModuleList([f(i, o, (3, 1, 3), s), f(o, o, (1, 3, 3), 1), f(i, o, (1, 3, 3), s), f(o, o, (3, 1, 3), 1)])
        ch = (32, 64, 128, 192)
        self.pt = nn.Sequential(nn.Linear(8, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, ch[0]))
        self.i, self.d = ab(ch[0], ch[0]), nn.ModuleList([ab(a, b, 2) for a, b in zip(ch, ch[1:])])
        self.u = nn.ModuleList([ab(b + a, a) for a, b in zip(ch, ch[1:])])
        self.dd = nn.ModuleList([nn.Conv3d(ch[0], ch[0], k, 1, tuple(x // 2 for x in k)) for k in ((3, 1, 1), (1, 3, 1), (1, 1, 3))])
        self.ref = nn.Sequential(nn.Linear(2 * ch[0], 64), nn.ReLU(), nn.Linear(64, N))

    @staticmethod
    def run(b, x):
        return b[1](b[0](x)) + b[3](b[2](x))

    def forward(self, p, knn=False):
        B, G = len(p), torch.tensor([128, 128, 16], device=p.device)
        rho, az = p[..., :2].norm(dim=-1), torch.atan2(p[..., 1], p[..., 0].clamp_min(0.01))
        q = torch.stack([rho / 58, az / np.pi + 0.5, (p[..., 2] + 3) / 4], -1).clamp(0, 0.9999) * G
        i = q.long()
        k = (torch.arange(B, device=p.device)[:, None] * 128 * 128 * 16 + i[..., 0] * 2048 + i[..., 1] * 16 + i[..., 2]).flatten()
        f = self.pt(torch.cat([p / 25, rho[..., None] / 58, az[..., None], q - i - 0.5], -1).flatten(0, 1)).float()
        n = B * 128 * 128 * 16
        g = torch.zeros(n, f.shape[1], device=p.device).scatter_reduce(0, k[:, None].expand_as(f), f, "amax", include_self=True)
        hs = [self.run(self.i, g.view(B, 128, 128, 16, -1).permute(0, 4, 1, 2, 3))]
        for d in self.d:
            hs.append(self.run(d, hs[-1]))
        h = hs[-1]
        for m in range(len(self.u) - 1, -1, -1):
            h = self.run(self.u[m], torch.cat([F.interpolate(h, size=hs[m].shape[2:], mode="nearest"), hs[m]], 1))
        h = h * torch.sigmoid(sum(c(h) for c in self.dd))
        v = h.permute(0, 2, 3, 4, 1).reshape(n, -1)[k]
        return self.ref(torch.cat([v, f.to(v.dtype)], 1)).float().view(B, -1, N)


class Vox(nn.Module):
    def __init__(self):
        super().__init__()
        self.u = UNet()
        self.head = nn.Sequential(nn.Linear(self.u.dim, 128), nn.ReLU(), nn.Linear(128, N))
        self.emb = nn.Linear(self.u.dim, 32)

    def forward(self, p, knn=False, feat=False):
        f = sample(self.u(voxelize(p)), p)
        o = self.head(f).float()
        return (o, F.normalize(self.emb(f).float(), dim=-1)) if feat else o


def score(net, d, dev, amp, shift=False):
    net.eval()
    C = torch.zeros(N, N, device=dev)
    y = d["y_val"].roll(len(d["y_val"]) // 2, 0) if shift else d["y_val"]
    x = d["x_val"]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        for i in range(0, len(x), 8):
            p = x[i:i + 8].float() / 100
            o = net(p, True).argmax(-1)
            t = y[i:i + 8]
            if shift:                                                                              # label of the nearest point of another scan
                q = d["x_val"].roll(len(y) // 2, 0)[i:i + 8].float() / 100
                t = torch.stack([b[torch.cat([torch.cdist(c, e).argmin(1) for c in a.split(4096)])] for a, e, b in zip(p, q, t)])
            C += torch.bincount(t.flatten().long() * N + o.flatten(), minlength=N * N).view(N, N).float()
    net.train()
    iou = C.diag() / (C.sum(0) + C.sum(1) - C.diag()).clamp_min(1)
    return iou[C.sum(1) > 0].mean().item(), [round(v, 3) for v in iou.tolist()]


# ---------------------------------------------------------------------- weak labels
def components(p):
    """component id per point (CPU): points higher than 0.25 m above the lowest point of their 1.6 m block, joined over 0.4 m cells;
    ground points are grouped by 3.2 m blocks. Negative ids = ground groups"""
    from scipy import ndimage
    b = (np.floor((p[:, :2] - [0, -25.6]) / 1.6).astype(int)).clip(0, 31)
    k = b[:, 0] * 32 + b[:, 1]
    lo = np.full(1024, 9.0)
    np.minimum.at(lo, k, p[:, 2])
    up = p[:, 2] > lo[k] + 0.25
    c = (np.floor((p[:, :2] - [0, -25.6]) / 0.4).astype(int)).clip(0, 127)
    g = np.zeros((128, 128), bool)
    g[c[up, 0], c[up, 1]] = True
    lab, _ = ndimage.label(g)
    return np.where(up, lab[c[:, 0], c[:, 1]], -1 - (b[:, 0] // 2 * 16 + b[:, 1] // 2))


def clicks(x, y, m):
    """weak labels [n, 16384], -1 = none. less: 2 clicks per foreground component class + 8 ground clicks, spread to pure components
    (component whose clicked classes agree); otoc: one click per component that holds an object class, 8 background clicks"""
    g, L, C = np.random.default_rng(777), np.full(y.shape, -1, np.int64), np.zeros(y.shape, np.int32)
    nc = 0
    for i in range(len(x)):
        c = components(x[i].astype(np.float32) / 100)
        C[i] = np.unique(c, return_inverse=True)[1]
        pick = list(g.choice(np.where(y[i] == 0)[0], 8, replace=False))
        for u in np.unique(C[i][y[i] > 0]):
            j = np.where((C[i] == u) & (y[i] > 0))[0]
            pick += list(g.choice(j, min(len(j), 2 if m == "less" else 1), replace=False))
        pick = np.array(pick)
        L[i, pick] = y[i][pick]
        nc += len(pick)
    return L, C, nc


def spread(lab, comp, conf=None):
    """majority label of the labelled points of every component -> all its points"""
    n = int(comp.max()) + 1
    out = torch.full_like(lab, -1)
    for i in range(len(lab)):
        k = lab[i] >= 0
        v = torch.zeros(n, N, device=lab.device).index_put_((comp[i][k].long(), lab[i][k]), torch.ones(int(k.sum()), device=lab.device),
                                                            accumulate=True)
        t = v.sum(1)
        pure = (t > 0) & (v.amax(1) == t)
        out[i] = torch.where(pure, v.argmax(1), torch.full((n,), -1, device=lab.device))[comp[i].long()]
    return torch.where(lab >= 0, lab, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=240)
    a = ap.parse_args()
    run, m = make_run(f"scn4_{a.model}", "P4_SCENE", "S-train", a.max_min), a.model

    def go():
        s = seed()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, z = dev.type == "cuda", np.load(DATA / "p4_scene.npz")
        d = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
        n, info = len(d["x_train"]), ""
        lab = np.random.default_rng(777).choice(n, max(2, n // 10), replace=False) if m == "lasermix" else np.arange(n)
        unl = np.setdiff1d(np.arange(n), lab)
        Y, comp = d["y_train"].long(), None
        if m in ("less", "otoc"):
            L, C, nc = clicks(z["x_train"], z["y_train"], m)
            Y, comp = torch.from_numpy(L).to(dev), torch.from_numpy(C).to(dev)
            info = f"; {nc} clicks, {nc / Y.numel() * 100:.3f} % of the points"
        cnt = torch.bincount(Y[torch.from_numpy(lab).to(dev)][Y[torch.from_numpy(lab).to(dev)] >= 0], minlength=N).float().clamp_min(1)
        w = (cnt.sum() / cnt) ** 0.5
        w = w / w.mean()

        def ce(o, y):
            k = y >= 0
            return F.cross_entropy(o[k], y[k], weight=w) if k.any() else o.sum() * 0

        def fit(kind, key):
            torch.manual_seed(s)
            rng = np.random.default_rng(s)
            net = {"rangenetpp": RangeNet, "cylinder3d": Cyl}.get(m, Vox)().to(dev)
            tea, extra = None, m == kind
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps + 1, pct_start=0.05)
            y_use = spread(Y, comp) if extra and m == "less" else Y
            proto = F.normalize(torch.randn(N, 32, device=dev), dim=1)
            for step in range(a.steps):
                j = torch.from_numpy(rng.choice(lab, a.bs)).to(dev)
                p, y, ex = augment(d["x_train"][j].float() / 100), y_use[j], 0.0
                if extra and m == "otoc" and step in (a.steps // 4, a.steps // 2, 3 * a.steps // 4):
                    y_use = propagate(net, d, Y, comp, amp)
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    if extra and m in ("less", "otoc"):
                        o, f = net(p, feat=True)
                        k = Y[j] >= 0
                        loss = ce(o, y)
                        ex = F.cross_entropy(f[k] @ proto.clone().T / 0.1, Y[j][k], weight=w)                          # prototype / relation loss
                        with torch.no_grad():
                            for c in range(N):
                                q = k & (Y[j] == c)
                                if q.any():
                                    proto[c] = F.normalize(0.99 * proto[c] + 0.01 * f[q].mean(0).float(), dim=0)
                        if m == "less":                                                            # negative labels: classes never clicked in a component
                            un = (y < 0) & (comp[j] >= 0)
                            seen = torch.zeros(len(j), int(comp.max()) + 1, N, device=dev)
                            b, q = torch.where(k)
                            seen[b, comp[j][b, q].long(), Y[j][b, q]] = 1
                            al = seen.gather(1, comp[j].long()[..., None].expand(-1, -1, N))
                            has = al.sum(-1) > 0
                            u = un & has
                            if u.any():
                                ex = ex - ((o.softmax(-1) * al).sum(-1)[u].clamp_min(1e-4)).log().mean()
                        ex = 0.2 * ex
                    else:
                        loss = ce(net(p), y)
                    if extra and m == "lasermix" and step >= a.steps // 4:
                        if tea is None:
                            tea = copy.deepcopy(net).eval().requires_grad_(False)
                        x1 = d["x_train"][j].float() / 100
                        x2 = d["x_train"][torch.from_numpy(rng.choice(unl, a.bs)).to(dev)].float() / 100
                        with torch.no_grad():
                            c, pl = tea(x2).softmax(-1).max(-1)
                            pl = torch.where(c > 0.9, pl, torch.full_like(pl, -1))
                        nb = int(rng.integers(3, 7))
                        band = lambda t: ((torch.atan2(t[..., 2], t[..., :2].norm(dim=-1)) + 0.44) / 0.5 * nb).floor().long() % 2  # noqa: E731,E501
                        k1, k2 = band(x1) == 0, band(x2) == 0
                        far = torch.full_like(x1, -99.0)
                        for u, v in ((k1, ~k2), (~k1, k2)):                                          # both interlaced scans; hidden points moved out of range
                            q = torch.cat([torch.where(u[..., None], x1, far), torch.where(v[..., None], x2, far)], 1)
                            t = torch.cat([torch.where(u, y, torch.full_like(y, -1)), torch.where(v, pl, torch.full_like(pl, -1))], 1)
                            ex = ex + ce(net(q), t) / 2
                opt.zero_grad()
                (loss + ex).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10)
                opt.step()
                sch.step()
                if tea is not None:
                    with torch.no_grad():
                        for t, q in zip(tea.state_dict().values(), net.state_dict().values()):
                            t.mul_(0.99).add_(q, alpha=0.01) if t.is_floating_point() else t.copy_(q)
                if step % 25 == 0:
                    run.log(step, **{key: loss.item(), key + "_method": float(ex)})
                if run.out_of_time():
                    break
            return net, step + 1
        need = 0.0
        if m in ("rangenetpp", "cylinder3d"):
            net, k = fit(m, "loss")
            (val, vi), (ref, ri) = score(net, d, dev, amp), score(net, d, dev, amp, shift=True)
            need, rn = 0.05, "position prior (labels of another scan)"
        else:
            net, _ = fit("ref", "loss_ref")
            ref, ri = score(net, d, dev, amp)
            if run.out_of_time():
                return finish(run, "blocked", "time cap reached in the reference", notes=NOTES[m])
            net, k = fit(m, "loss")
            val, vi = score(net, d, dev, amp)
            rn = "10 % supervised" if m == "lasermix" else "clicks only"
        conv = loss_decreased(run)
        ok = conv and val > ref + need
        return finish(run, "pass" if ok else "fail", f"converged, above the reference: {rn}" if ok else
                      ("no loss decrease" if not conv else f"not above the reference: {rn}"), "val point mIoU (4 classes)", round(val, 4),
                      round(ref, 4), f"{NOTES[m]}; class IoU {vi}, reference {ri}; {k} steps, batch {a.bs}{info}{gpu_note()}")
    guarded(run, NOTES[m], go)


def propagate(net, d, Y, comp, amp):
    """One Thing One Click: component label = class whose clicks are most similar in feature space, kept when the network agrees (> 0.9)"""
    net.eval()
    out = Y.clone()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        for i in range(0, len(Y), 8):
            o, f = net(d["x_train"][i:i + 8].float() / 100, feat=True)
            for b in range(len(o)):
                n, c = int(comp[i + b].max()) + 1, comp[i + b].long()
                cn = torch.zeros(n, device=o.device).index_add_(0, c, torch.ones_like(c, dtype=torch.float)).clamp_min(1)
                pr = torch.zeros(n, N, device=o.device).index_add_(0, c, o[b].float().softmax(-1)) / cn[:, None]
                fe = F.normalize(torch.zeros(n, 32, device=o.device).index_add_(0, c, f[b].float()), dim=1)
                k = Y[i + b] >= 0
                sim = fe @ F.normalize(f[b][k].float(), dim=1).T
                aff = torch.stack([(sim[:, Y[i + b][k] == q].amax(1) if (Y[i + b][k] == q).any() else sim.new_full((n,), -1.0))
                                   for q in range(N)], 1)
                e = pr * aff.clamp_min(0)
                l_ = torch.where((pr.amax(1) > 0.9) & (e.argmax(1) == pr.argmax(1)), pr.argmax(1), torch.full((n,), -1, device=o.device))
                out[i + b] = torch.where(k, Y[i + b], l_[c])
    net.train()
    return out


if __name__ == "__main__":
    main()
