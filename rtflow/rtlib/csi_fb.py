"""Limited CSI feedback for the panel metric "eType II loss" (rtlib.metrics.panel_metrics uses et2:2).

Copied unchanged in its code from the eiw_mac experiment code (eiwmac/csi_fb.py, version v32, 2026-12-20) so that
rtlib and the RT viewer compute the metric without that code. Its original description follows.

v32: limited CSI feedback (EIW_CSI_FB), a deployment mismatch of contribution 2. Off by default.

The base station does not get the channel estimate of a user but a compressed report of it, and both the scheduler and
the precoder work on the channel rebuilt from the report. The array is the single-polarised 4 x 8 panel of the data
(element index = column * rows + row). The report follows the structure of the NR Type II codebooks:
  beams   an orthogonal group of rows * cols 2D-DFT beams, one of O x O rotations (oversampling O = 4 per dimension); per
          user the L beams of the group with the most energy over the whole band, the group chosen for the most energy
          in its L beams (wideband beam selection);
  trunc:L[:O]   the coefficients of the L beams on every RBG are reported as they are (no further loss): the spatial part
          alone, the least loss a report of L beams can have;
  et2:c[:O]     the structure of the Rel-16 enhanced Type II codebook with parameter combination c (L, p, beta): the L x G
          coefficients are transformed over the RBGs (DFT), M = ceil(p G) taps common to the L beams are kept, of their
          L M coefficients the K0 = ceil(beta L M) strongest, each quantised relative to the strongest one with 3 bits of
          amplitude (3 dB steps) and 16-PSK phase. Adapted to one polarisation (the standard has two, 2 L coefficients
          per tap and a second reference amplitude). The amplitude table and M are those of TS 38.214 as quoted in the
          literature; the combination table ET2 and the form of K0 are written from memory and are to be checked
          against clause 5.2.2.2.5 before they are cited.
The norm of the rebuilt channel on every RBG is set to the norm of the estimate (the strength is reported separately, as
a CQI), so only the direction is lost."""
import math

import torch

ET2 = {1: (2, 0.25, 0.25), 2: (2, 0.25, 0.5), 3: (4, 0.25, 0.25), 4: (4, 0.25, 0.5), 5: (4, 0.25, 0.75), 6: (4, 0.5, 0.5),
       7: (6, 0.25, 0.5), 8: (6, 0.25, 0.75)}          # combination -> (L, p, beta)
N_AMP, N_PH = 8, 16                                    # 3 bits of amplitude in 3 dB steps, 16-PSK


class CsiFeedback:
    def __init__(self, spec, rows, cols, G, dev):
        a = spec.split(":")
        self.kind = a[0]
        assert self.kind in ("trunc", "et2"), spec
        O = int(a[2]) if len(a) > 2 else 4
        if self.kind == "trunc":
            self.L, self.M, self.K0 = int(a[1]), None, None
        else:
            self.L, p, beta = ET2[int(a[1])]
            self.M = math.ceil(p * G)
            self.K0 = math.ceil(beta * self.L * self.M)
        nt = rows * cols
        c = torch.arange(cols).repeat_interleave(rows).double()         # column and row of every element
        r = torch.arange(rows).repeat(cols).double()
        m = torch.arange(cols).repeat_interleave(rows).double()         # beam (m, n) -> column index m * rows + n
        n = torch.arange(rows).repeat(cols).double()
        Bs = []
        for q1 in range(O):
            for q2 in range(O):
                ph = 2 * math.pi * (c[:, None] * (m[None, :] + q1 / O) / cols + r[:, None] * (n[None, :] + q2 / O) / rows)
                Bs.append(torch.polar(torch.full_like(ph, nt ** -0.5), ph))
        self.Bs = torch.stack(Bs).to(torch.complex64).to(dev)            # [Q,Nt,Nt], columns: the beams of one group
        self.spec = spec

    def __call__(self, H):
        """H [B,K,G,Nt] channel estimate -> the channel rebuilt from the report, same shape."""
        B, K, G, Nt = H.shape
        L = self.L
        C = torch.einsum("qnm,bkgn->bkqgm", self.Bs.conj(), H)           # [B,K,Q,G,Nt] beam coefficients of every group
        E = (C.real ** 2 + C.imag ** 2).sum(3)                           # [B,K,Q,Nt] energy over the band
        top = E.topk(L, -1)
        q = top.values.sum(-1).argmax(-1)                                # [B,K] the group
        idx = torch.gather(top.indices, 2, q[:, :, None, None].expand(-1, -1, 1, L))[:, :, 0]         # [B,K,L] its beams
        Cq = torch.gather(C, 2, q[:, :, None, None, None].expand(-1, -1, 1, G, Nt))[:, :, 0]          # [B,K,G,Nt]
        Cs = torch.gather(Cq, 3, idx[:, :, None, :].expand(-1, -1, G, -1))                            # [B,K,G,L]
        if self.kind == "et2":
            Cs = self._fd(Cs)
        Bsel = torch.gather(self.Bs[q], 3, idx[:, :, None, :].expand(-1, -1, Nt, -1))                 # [B,K,Nt,L]
        Hr = torch.einsum("bknl,bkgl->bkgn", Bsel, Cs)
        s = torch.linalg.vector_norm(H, dim=-1, keepdim=True) / torch.linalg.vector_norm(Hr, dim=-1, keepdim=True).clamp(min=1e-20)
        return Hr * s

    def _fd(self, Cs):
        """Frequency compression and quantisation of the coefficients [B,K,G,L] (enhanced Type II structure)."""
        B, K, G, L = Cs.shape
        D = torch.fft.fft(Cs, dim=2, norm="ortho")                       # taps [B,K,G,L]
        A = D.abs()
        taps = (A ** 2).sum(-1).topk(self.M, -1).indices                 # [B,K,M] common to the beams
        keep = torch.zeros(B, K, G, dtype=torch.bool, device=Cs.device).scatter_(2, taps, True)
        A = A * keep[..., None]
        flat = A.reshape(B, K, G * L)
        kth = flat.topk(self.K0, -1).values[..., -1:]                    # the K0 strongest coefficients
        nz = (flat >= kth) & (flat > 0)
        ref = flat.amax(-1, keepdim=True).clamp(min=1e-30)
        lev = (-2 * torch.log2((flat / ref).clamp(min=1e-12))).round().clamp(0, N_AMP - 1)             # 3 dB steps
        amp = ref * 2 ** (-lev / 2) * nz
        ph = (torch.angle(D).reshape(B, K, G * L) * N_PH / (2 * math.pi)).round() * (2 * math.pi / N_PH)
        Dq = torch.polar(amp, ph).reshape(B, K, G, L)
        return torch.fft.ifft(Dq, dim=2, norm="ortho")
