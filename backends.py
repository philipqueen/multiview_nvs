"""Rendering backends with one interface:

  set_frame(frames, fg)            per-frame camera samples for the arena surfaces (toy updated by caller)
  render(O, Rc, view)              -> img (H*W,) float32 numpy, state (for flow)
  geo_flow(prev_state, O, Rc, view)-> (H, W, 2) float32 numpy, exact flow prev -> current on prev's pixel grid

NumpyBackend: reference implementation (CPU).  TorchBackend: same maths in PyTorch (cuda / mps / cpu).
"""
import numpy as np

SKY = 0.0


class NumpyBackend:
    def __init__(self, arena, toy, cams):
        self.arena, self.toy, self.cams = arena, toy, cams

    def set_frame(self, frames, fg):
        self.arena.update(frames, fg)

    def render(self, O, Rc, view):
        D = view.dirs @ Rc
        self.arena.view(O)
        img, t = self.arena.trace(O, D, return_t=True)
        idx = self.toy.render(O, D, img, t)
        fin = np.isfinite(t)
        X = np.where(fin[:, None], O + D * np.where(fin, t, 0)[:, None], D)
        istoy = np.zeros(len(D), bool)
        if idx is not None:
            istoy[idx] = True
        st = dict(X=X, fin=fin, toy=istoy, toyc=None if self.toy.center is None else self.toy.center.copy())
        return img, st

    def geo_flow(self, prev, O, Rc, view):
        Xp = prev["X"].copy()
        if prev["toyc"] is not None and self.toy.center is not None:
            Xp[prev["toy"]] += self.toy.center - prev["toyc"]
        cc = np.where(prev["fin"][:, None], Xp - O, Xp) @ Rc.T
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.stack([view.f * cc[:, 0] / cc[:, 2] + view.cx, view.f * cc[:, 1] / cc[:, 2] + view.cy], 1)
        geo = q - view.pix
        geo[(cc[:, 2] <= 1e-6) | ~view.inside] = np.nan
        return geo.reshape(view.H, view.W, 2).astype(np.float32)


class TorchBackend:
    def __init__(self, arena, toy, cams, device):
        import torch
        import torch.nn.functional as F
        self.torch, self.F, self.dev = torch, F, torch.device(device)
        self.toy, self.cams = toy, cams
        self.vp = arena.view_power
        self.surf = arena.surf
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=self.dev)
        self.T = T
        self.S = {}
        for name, per in arena.maps.items():
            H, W = arena.static[name].shape
            grids, rws, cds = [], [], []
            for (serial, mx, my, rw, cd), c in zip(per, cams):
                Wc, Hc = c.size
                grids.append(T(np.stack([(2 * mx + 1) / Wc - 1, (2 * my + 1) / Hc - 1], -1)[None]))
                rws.append(T(rw)); cds.append(T(cd))
            s = arena.surf[name]
            self.S[name] = dict(grid=grids, rw=torch.stack(rws), cd=torch.stack(cds), Plo=T(arena.P_lo[name]),
                                static=T(arena.static[name]), H=H, W=W, origin=T(s["origin"]), u=T(s["u"]),
                                v=T(s["v"]), normal=T(s["normal"]), res=s["res"], top=s.get("top"))
        self.cam_t = [dict(R=T(c.R), t=T(c.t), K=T(c.K), dist=T(np.pad(c.dist, (0, 5))[:5]), center=T(c.center),
                           W=c.size[0], H=c.size[1], serial=c.serial) for c in cams]
        self._views = {}

    # ---- helpers
    def _view(self, view):
        k = id(view)
        if k not in self._views:
            self._views[k] = dict(dirs=self.T(view.dirs), pix=self.T(view.pix),
                                  inside=self.torch.as_tensor(view.inside, device=self.dev))
        return self._views[k]

    def _project(self, cam, X):
        """OpenCV pinhole + (k1,k2,p1,p2,k3) distortion; X (N,3) world -> uv (N,2), depth (N,)."""
        Xc = X @ cam["R"].T + cam["t"]
        z = Xc[:, 2]
        x, y = Xc[:, 0] / z, Xc[:, 1] / z
        k1, k2, p1, p2, k3 = cam["dist"]
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        K = cam["K"]
        return self.torch.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], 1), z

    def _sample(self, img, u, v):
        """bilinear sample img (H,W) at pixel coords (u, v) (cv2 convention: integer = pixel centre)."""
        H, W = img.shape
        g = self.torch.stack([(2 * u + 1) / W - 1, (2 * v + 1) / H - 1], -1).view(1, 1, -1, 2)
        return self.F.grid_sample(img[None, None], g, mode="bilinear", padding_mode="border", align_corners=False).view(-1)

    # ---- interface
    def set_frame(self, frames, fg):
        torch, F = self.torch, self.F
        self.frames = {s: self.T(frames[s]) for s in frames}
        self.fg = {s: self.T(fg[s].astype(np.float32)) for s in fg}
        a = 2 if self.vp > 0 else 4
        for name, S in self.S.items():
            vals, avs = [], []
            for i, cam in enumerate(self.cam_t):
                g = S["grid"][i]
                val = F.grid_sample(self.frames[cam["serial"]][None, None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
                m = F.grid_sample(self.fg[cam["serial"]][None, None], g, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
                vals.append(val); avs.append(S["rw"][i] ** a * (m < 0.5))
            S["val"], S["avail"] = torch.stack(vals), torch.stack(avs)
        self._O = None

    def _blend(self, O):
        torch, F = self.torch, self.F
        for name, S in self.S.items():
            if self.vp > 0:
                V = S["Plo"] - self.T(O)
                V = V / V.norm(dim=-1, keepdim=True)
                sim = ((1 + (V[None] * S["cd"]).sum(-1)) / 2).clamp(1e-6, 1)
                dw = F.interpolate(torch.exp(self.vp * torch.log(sim))[None], size=(S["H"], S["W"]), mode="bilinear", align_corners=False)[0]
                w = S["avail"] * dw
            else:
                w = S["avail"]
            ws = w.sum(0)
            S["tex"] = torch.where(ws > 1e-20, (w * S["val"]).sum(0) / ws.clamp_min(1e-20), S["static"])

    def _trace(self, O, D):
        torch = self.torch
        Ot = self.T(O)
        N = D.shape[0]
        best_t = torch.full((N,), float("inf"), device=self.dev)
        best_s = torch.full((N,), -1, device=self.dev, dtype=torch.long)
        names = list(self.S)
        for i, k in enumerate(names):
            S = self.S[k]
            den = D @ S["normal"]
            t = ((S["origin"] - Ot) @ S["normal"]) / den
            hit = (den < 0) & (t > 1e-6) & (t < best_t)
            best_t = torch.where(hit, t, best_t); best_s = torch.where(hit, torch.full_like(best_s, i), best_s)
        out = torch.full((N,), SKY, device=self.dev)
        P = Ot + D * torch.where(torch.isfinite(best_t), best_t, torch.zeros_like(best_t))[:, None]
        for i, k in enumerate(names):
            S = self.S[k]
            idx = torch.nonzero(best_s == i).view(-1)
            if idx.numel() == 0:
                continue
            rel = P[idx] - S["origin"]
            a = rel @ S["u"] / S["res"]; b = rel @ S["v"] / S["res"]
            H, W = S["H"], S["W"]
            col = (a - 0.5).clamp(0, W - 1.001); row = ((H - 1) - (b - 0.5)).clamp(0, H - 1.001)
            val = self._sample(S["tex"], col, row)
            if S["top"] is not None:
                val = torch.where(b * S["res"] > S["top"], torch.full_like(val, SKY), val)
            out[idx] = val
        return out, best_t

    def _toy(self, O, D, img, t_scene):
        torch = self.torch
        toy = self.toy
        if toy.center is None:
            return None
        Ot = self.T(O)
        C, R = toy._spheres()
        Ct, Rt = self.T(C), self.T(R)
        bc = Ct.mean(0); br = float(np.max(np.linalg.norm(C - C.mean(0), axis=1) + R))
        oc = Ot - bc
        b = D @ oc; disc = b * b - (oc @ oc - br * br)
        cand = torch.nonzero(disc > 0).view(-1)
        if cand.numel() == 0:
            return None
        Dc = D[cand]
        best = torch.full((cand.numel(),), float("inf"), device=self.dev)
        nrm = torch.zeros((cand.numel(), 3), device=self.dev)
        for j in range(len(C)):
            oc = Ot - Ct[j]
            b = Dc @ oc; disc = b * b - (oc @ oc - Rt[j] ** 2)
            tt = -b - torch.sqrt(disc.clamp_min(0))
            m = (disc > 0) & (tt > 1e-3) & (tt < best)
            best = torch.where(m, tt, best)
            nrm = torch.where(m[:, None], (Ot + Dc * tt[:, None] - Ct[j]) / Rt[j], nrm)
        hit = torch.isfinite(best) & (best < t_scene[cand])
        if not bool(hit.any()):
            return None
        idx = cand[hit]
        t_scene[idx] = best[hit]
        Ph = Ot + Dc[hit] * best[hit][:, None]; Nh = nrm[hit]; Vd = Dc[hit]
        acc = torch.zeros(idx.numel(), device=self.dev); ws = torch.zeros_like(acc)
        for cam in self.cam_t:
            toc = cam["center"] - Ph
            toc = toc / toc.norm(dim=1, keepdim=True)
            facing = (Nh * toc).sum(1)
            sim = (1 - (Vd * toc).sum(1)) / 2
            uv, d = self._project(cam, Ph)
            ok = (facing > 0.1) & (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam["W"] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < cam["H"] - 1)
            ui = uv[:, 0].clamp(0, cam["W"] - 1).long(); vi = uv[:, 1].clamp(0, cam["H"] - 1).long()
            ok = ok & (self.fg[cam["serial"]][vi, ui] < 0.5)
            w = torch.where(ok, facing ** 2 * sim ** 2, torch.zeros_like(facing))
            val = self._sample(self.frames[cam["serial"]], uv[:, 0].clamp(0, cam["W"] - 1), uv[:, 1].clamp(0, cam["H"] - 1))
            acc = acc + w * val; ws = ws + w
        seen = ws > 0
        vals = torch.where(seen, acc / ws.clamp_min(1e-12), torch.zeros_like(acc))
        fill = 0.8 * vals[seen].median() if bool(seen.any()) else torch.tensor(150.0, device=self.dev)
        img[idx] = torch.where(seen, vals, fill)
        return idx

    def render(self, O, Rc, view):
        torch = self.torch
        vw = self._view(view)
        D = vw["dirs"] @ self.T(Rc)
        self._blend(O)
        img, t = self._trace(O, D)
        idx = self._toy(O, D, img, t)
        fin = torch.isfinite(t)
        X = torch.where(fin[:, None], self.T(O) + D * torch.where(fin, t, torch.zeros_like(t))[:, None], D)
        istoy = torch.zeros(D.shape[0], dtype=torch.bool, device=self.dev)
        if idx is not None:
            istoy[idx] = True
        st = dict(X=X, fin=fin, toy=istoy, toyc=None if self.toy.center is None else self.toy.center.copy())
        return img.cpu().numpy(), st

    def geo_flow(self, prev, O, Rc, view):
        torch = self.torch
        vw = self._view(view)
        Xp = prev["X"]
        if prev["toyc"] is not None and self.toy.center is not None:
            Xp = torch.where(prev["toy"][:, None], Xp + self.T(self.toy.center - prev["toyc"]), Xp)
        cc = torch.where(prev["fin"][:, None], Xp - self.T(O), Xp) @ self.T(Rc).T
        q = torch.stack([view.f * cc[:, 0] / cc[:, 2] + view.cx, view.f * cc[:, 1] / cc[:, 2] + view.cy], 1)
        geo = q - vw["pix"]
        geo[(cc[:, 2] <= 1e-6) | ~vw["inside"]] = float("nan")
        return geo.view(view.H, view.W, 2).cpu().numpy()


class RaftFlow:
    """torchvision RAFT on uint8 gray frames; returns (H,W,2) px/frame flows (prev -> cur)."""

    def __init__(self, device, model="large", iters=12):
        import torch
        from torchvision.models.optical_flow import raft_large, raft_small, Raft_Large_Weights, Raft_Small_Weights
        self.torch, self.dev, self.iters = torch, torch.device(device), iters
        ctor, w = (raft_large, Raft_Large_Weights.DEFAULT) if model == "large" else (raft_small, Raft_Small_Weights.DEFAULT)
        self.net = ctor(weights=w, progress=False).eval().to(self.dev)

    def __call__(self, prevs, curs):
        torch = self.torch
        def prep(ims):
            x = torch.as_tensor(np.stack(ims), dtype=torch.float32, device=self.dev)[:, None].expand(-1, 3, -1, -1)
            return x / 127.5 - 1
        with torch.no_grad():
            fl = self.net(prep(prevs), prep(curs), num_flow_updates=self.iters)[-1]
        return [f.permute(1, 2, 0).cpu().numpy() for f in fl]


def pick_device(pref="auto"):
    """cpu -> 'numpy' (reference CPU path, multi-process); gpu -> 'cuda' (or Apple 'mps' if no CUDA);
    auto -> 'cuda' if an NVIDIA GPU is present, else CPU (never picks the Mac GPU on its own);
    'cuda' / 'mps' / 'torch-cpu' are also accepted as-is."""
    if pref == "cpu":
        return "numpy"
    if pref == "torch-cpu":
        return "cpu"
    if pref in ("cuda", "mps"):
        return pref
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        has_mps = torch.backends.mps.is_available()
    except ImportError:
        has_cuda = has_mps = False
    if pref == "gpu":
        if has_cuda:
            return "cuda"
        if has_mps:
            return "mps"
        raise SystemExit("--device gpu: no CUDA or MPS GPU found")
    return "cuda" if has_cuda else "numpy"
