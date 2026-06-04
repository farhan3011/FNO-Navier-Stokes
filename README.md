# Fourier Neural Operator (FNO) for Navier-Stokes

This repository contains a PyTorch implementation of the Fourier Neural Operator (FNO) applied to the 2D Navier-Stokes equation, reproducing methodologies from *Fourier Neural Operator for Parametric Partial Differential Equations* (Li et al., ICLR 2021).

## 📌 Project Overview
The goal of this project is to model fluid dynamics using FNOs, which learn mappings between infinite-dimensional function spaces. Unlike standard CNNs or PINNs, FNOs are resolution-invariant and can efficiently capture complex spatial structures in turbulent flows.

### Architecture Details
* **Modes:** 12 (both x and y dimensions)
* **Width:** 20
* **Depth:** 4 FNO Blocks (`SpectralConv2d` → `FNOBlock2d` → `FNO2d`)
* **Total Parameters:** 465,557

### Dataset
* **Navier-Stokes vorticity data** (Viscosity = 1e-3)
* **Grid Resolution:** 64 × 64
* **Input sequence:** 10 time steps
* **Output sequence:** 1 time step
* **Train/Test split:** 500 train / 100 test samples
* *Note:* The code includes a `make_synthetic_ns_data` pipeline to run the model without needing the full `.mat` dataset locally.

## 🚀 Results & Performance
The model was trained for 50 epochs using a Cosine Annealing learning rate scheduler, minimizing the relative L2 loss. 

* **Final Train Relative L2 Error:** `0.0060`
* **Best Test Relative L2 Error:** `0.0061`

**Comparison to other architectures:**
* **FNO:** Achieved the lowest error (~0.006), outperforming the baseline paper results (~0.009 for viscosity 1e-3). It successfully learns the operator mapping independent of the grid resolution.
* **FNN:** Underfits due to the complexity of the spatial structure.
* **PINN:** Struggles to converge efficiently in this turbulent regime compared to the FNO.

## 💻 How to Run
**Dependencies:** `torch`, `scipy`, `matplotlib`, `h5py`

1. Clone the repository.
2. Run the `FNO Navier-Stokes Comparison.ipynb` notebook.
3. Toggle `USE_SYNTHETIC = True` in Section 3 if you do not have the real `.mat` data downloaded.

## 🛠️ Methodology & Tools
The PyTorch implementation, boilerplate training loops, and translation of the mathematical framework for the FNO, FNN, and PINN architectures in this repository were drafted and refined with the assistance of an LLM.