"""
Fourier Neural Operator (FNO) for Navier-Stokes
================================================
Based on: "Fourier Neural Operator for Parametric Partial Differential Equations"
Li et al., ICLR 2021 — https://arxiv.org/abs/2010.08895

Architecture (FNO-2D + RNN in time):
  - SpectralConv2d : the core Fourier integral operator  (Eq. 4 in paper)
  - FNOBlock2d     : one full layer  =  SpectralConv2d  +  local linear W  + σ
  - FNO2d          : lift → T FNOBlock2d layers → project → prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Spectral (Fourier Integral) Convolution
# ---------------------------------------------------------------------------

class SpectralConv2d(nn.Module):
    """
    Fourier integral operator  K(φ) v_t  (Definition 3, paper §4).

    Steps per forward pass
    ----------------------
    1. FFT  the input  v  →  v̂ in frequency space
    2. Multiply the *lower* kmax×kmax modes by a learnable complex weight R
    3. Inverse FFT  →  back to physical space
    """

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        """
        Parameters
        ----------
        in_channels  : dv  (channel width inside the network)
        out_channels : dv
        modes1       : k_max along first  spatial dimension
        modes2       : k_max along second spatial dimension
        """
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1   # number of Fourier modes to keep (x)
        self.modes2 = modes2   # number of Fourier modes to keep (y)

        # Complex weight tensors  R  ∈  C^{kmax × dv_in × dv_out}
        # We store as real (factor ×2) for compatibility with older torch
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Batched complex matrix–vector product over frequency modes.

        a : (batch, in_ch,  modes1, modes2)   complex
        b : (in_ch,  out_ch, modes1, modes2)  complex
        → (batch, out_ch, modes1, modes2)     complex
        """
        return torch.einsum("bixy,ioxy->boxy", a, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, in_channels, H, W)   real-valued
        → (batch, out_channels, H, W)    real-valued
        """
        batchsize = x.shape[0]
        H, W = x.shape[-2], x.shape[-1]

        # ---- 1. FFT --------------------------------------------------------
        x_ft = torch.fft.rfft2(x)   # shape: (B, C, H, W//2+1)

        # ---- 2. Multiply lower modes by learnable R ------------------------
        out_ft = torch.zeros(
            batchsize, self.out_channels, H, W // 2 + 1,
            dtype=torch.cfloat, device=x.device
        )

        # Top-left block of the spectrum  (low frequencies in both dims)
        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, :self.modes1, :self.modes2], self.weights1
        )
        # Bottom-left block  (negative low frequencies along dim 0)
        out_ft[:, :, -self.modes1:, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1:, :self.modes2], self.weights2
        )

        # ---- 3. Inverse FFT ------------------------------------------------
        x = torch.fft.irfft2(out_ft, s=(H, W))   # (B, out_ch, H, W)
        return x


# ---------------------------------------------------------------------------
# Single FNO Block  (one "layer" in the paper)
# ---------------------------------------------------------------------------

class FNOBlock2d(nn.Module):
    """
    One update  v_t → v_{t+1}  (Definition 1, paper §3):

        v_{t+1}(x) = σ( W v_t(x)  +  K(φ) v_t (x) )

    W is a *pointwise* (1×1 conv) linear transform.
    K is the SpectralConv2d operator above.
    """

    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes1, modes2)
        self.local_w  = nn.Conv2d(width, width, kernel_size=1)   # the W term

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Non-local integral path
        x1 = self.spectral(x)
        # Local linear path
        x2 = self.local_w(x)
        return F.gelu(x1 + x2)


# ---------------------------------------------------------------------------
# Full FNO-2D  (FNO-2d with RNN in time,  paper §5.3 / Table 1)
# ---------------------------------------------------------------------------

class FNO2d(nn.Module):
    """
    FNO-2d that predicts the *next* time step from the previous `T_in` steps.

    Designed for the Navier-Stokes vorticity prediction task:
        Input  : w(x, t)  for t = 1 … T_in        shape (B, T_in, H, W)
        Output : w(x, T_in+1)                       shape (B, 1,    H, W)

    Parameters
    ----------
    modes1, modes2 : Fourier mode truncation  (k_max per dim, paper uses 12)
    width          : channel dimension inside the network  (paper uses 20–64)
    depth          : number of FNO blocks  (paper uses 4)
    T_in           : number of input time steps used as channels
    """

    def __init__(
        self,
        modes1: int = 12,
        modes2: int = 12,
        width:  int = 20,
        depth:  int = 4,
        T_in:   int = 10,
    ):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width  = width
        self.depth  = depth
        self.T_in   = T_in

        # Lift:  (T_in + 2)  →  width
        # The +2 accounts for the (x, y) grid coordinates appended to the input
        self.fc0 = nn.Linear(T_in + 2, width)

        # FNO blocks
        self.blocks = nn.ModuleList(
            [FNOBlock2d(width, modes1, modes2) for _ in range(depth)]
        )

        # Project:  width → 128 → 1
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    # ------------------------------------------------------------------
    # Grid helper — appended so the network knows spatial coordinates
    # ------------------------------------------------------------------
    @staticmethod
    def get_grid(shape, device):
        """
        Returns a (1, H, W, 2) tensor with normalised (x, y) coords in [0,1].
        Appended to the channel dim so the operator is location-aware.
        """
        batchsize, H, W = shape[0], shape[1], shape[2]
        gridx = torch.linspace(0, 1, W, device=device).reshape(1, 1, W, 1).expand(batchsize, H, W, 1)
        gridy = torch.linspace(0, 1, H, device=device).reshape(1, H, 1, 1).expand(batchsize, H, W, 1)
        return torch.cat([gridx, gridy], dim=-1)  # (B, H, W, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, H, W, T_in)   — last dim is the time channel
        → (B, H, W, 1)
        """
        B, H, W, _ = x.shape

        # Append grid coordinates to channel dim → (B, H, W, T_in+2)
        grid = self.get_grid((B, H, W), x.device)
        x = torch.cat([x, grid], dim=-1)

        # Lift to 'width' channels  →  (B, H, W, width)
        x = self.fc0(x)

        # Rearrange for 2-D conv:  (B, width, H, W)
        x = x.permute(0, 3, 1, 2)

        # FNO blocks
        for block in self.blocks:
            x = block(x)

        # Back to  (B, H, W, width)  for linear projection
        x = x.permute(0, 2, 3, 1)

        x = F.gelu(self.fc1(x))
        x = self.fc2(x)          # (B, H, W, 1)
        return x