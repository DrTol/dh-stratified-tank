# Python Models for Stratified Thermal Energy Storage Tanks in District Heating

**Open-source 1D Python models for stratified hot-water thermal energy storage (TES), district heating, district energy systems, sensible heat storage, charging/discharging analysis, and numerical method comparison.**

This repository provides lightweight numerical models for the transient thermal behaviour of a **vertical stratified sensible heat storage tank**. The models resolve the tank temperature field in the vertical direction and are intended for district-heating and broader thermal-energy-system studies where the interaction between **mass flow, inlet temperature, thermal stratification, axial mixing/dispersion, and heat loss to ambient** matters.

The repository contains four interchangeable modelling approaches, ranging from an idealized plug-flow representation to finite-difference and finite-volume solutions of the one-dimensional advection-diffusion-loss equation. The common input/output structure makes it possible to compare numerical methods without restructuring the surrounding system model.

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/F2F01JB1KE)

## Why this repository?

Stratified thermal storage is central to many **district heating, renewable heat, waste-heat recovery, heat-pump, solar-thermal, power-to-heat, and sector-coupling** applications. In system-level studies, a storage model often has to be:

- physically interpretable;
- computationally inexpensive;
- sufficiently robust for long time-series simulations;
- explicit about charging and discharging direction;
- able to represent heat losses and degradation of stratification;
- easy to integrate into larger Python-based energy or district-heating models.

The models here are intended to fill the gap between very simple single-node storage models and computationally intensive multidimensional CFD.

## Main capabilities

| Capability | Plug flow | Multi-node | Finite difference | Finite volume |
|---|---:|---:|---:|---:|
| Vertical temperature profile | Yes | Yes | Yes | Yes |
| Bidirectional charging/discharging | Yes | Yes | Yes | Yes |
| Distributed side losses | Yes | Yes | Yes | Yes |
| Top and bottom losses | Yes | Yes | Yes | Yes |
| Axial diffusion / dispersion | No | No explicit diffusion term | Yes | Yes |
| Advection treatment | Semi-Lagrangian piston transport | Layer exchange | First-order upwind | First-order upwind |
| θ-time integration | No | No | Yes | Yes |
| Internal sub-stepping | No | No | Yes | Yes |
| Zero-gradient diffusive end treatment | N/A | N/A | Yes | Yes |
| Intended use | Fast bounds / screening | System studies | PDE studies | Conservative PDE studies |

## Scientific formulation

### Coordinate system and sign convention

The tank is represented by a one-dimensional vertical coordinate:

- $z=0$: tank bottom;
- $z=H$: tank top;
- positive $z$: upward;
- state vectors are stored **bottom → top**.

The mass-flow convention used by the solvers is:

- $\dot{m}>0$: **charging**, inlet at the top and outlet at the bottom;
- $\dot{m}<0$: **discharging**, inlet at the bottom and outlet at the top;
- $\dot{m}=0$: idle storage.

For the PDE-based models, the mean axial velocity follows

$$
u = \frac{\dot{m}_{\mathrm{dir}}}{\rho A},
$$

where the sign of $\dot{m}_{\mathrm{dir}}$ is selected according to the physical flow direction in the bottom-to-top coordinate system.

### Governing energy equation

For the finite-difference and finite-volume models, the interior tank domain is represented by the one-dimensional advection-diffusion equation with distributed sidewall heat loss:

$$
\rho A c_p
\frac{\partial T}{\partial t}
+
\rho A c_p u
\frac{\partial T}{\partial z}
=
\rho A c_p D_{\mathrm{ax}}
\frac{\partial^2 T}{\partial z^2}
-
U'_{\mathrm{side}}
\left(T-T_{\mathrm{amb}}\right).
$$

where:

- $T(z,t)$ is the water temperature [°C or K];
- $\rho$ is the fluid density [kg m$^{-3}$];
- $c_p$ is the specific heat capacity [J kg$^{-1}$ K$^{-1}$];
- $A$ is the tank cross-sectional area [m²];
- $u$ is the signed axial velocity [m s$^{-1}$];
- $D_{\mathrm{ax}}$ is the effective axial thermal diffusivity / dispersion coefficient [m² s$^{-1}$];
- $U'_{\mathrm{side}}$ is the distributed side-loss conductance per unit tank height [W m$^{-1}$ K$^{-1}$];
- $T_{\mathrm{amb}}$ is the ambient temperature.

The implementation represents top and bottom losses separately through lumped conductances $UA_{\mathrm{top}}$ and $UA_{\mathrm{bot}}$, applied to the upper and lower end cells respectively.

This formulation should be interpreted as a **reduced-order 1D thermal model**. The effective coefficient $D_{\mathrm{ax}}$ can represent unresolved axial thermal conduction, physical dispersion, and other mixing effects only to the extent that a one-dimensional diffusion representation is appropriate.

### Spatial discretisation

The tank height is divided into $N_z$ equal cells,

$$
\Delta z = \frac{H}{N_z},
$$

with thermal capacitance per cell

$$
C_{\mathrm{cell}}
=
\rho A \Delta z c_p.
$$

For each cell $i$, distributed side heat loss is represented through

$$
H_{\mathrm{side},i}
=
U'_{\mathrm{side}}\Delta z.
$$

The top and bottom conductances are added to the corresponding end cells.

### Advection

The FD and FV models use **first-order upwind advection**, selected according to the instantaneous flow direction. The imposed inlet temperature enters the appropriate boundary cell as an advective source, while the opposite end acts as the outlet.

The plug-flow model instead uses a **semi-Lagrangian piston-flow approximation**, making it useful as a fast limiting case with minimal numerical diffusion.

### Axial diffusion and insulated boundaries

The PDE-based methods use a second-order central representation of axial diffusion. Zero-gradient conditions are applied at the two external tank ends:

$$
\left.\frac{\partial T}{\partial z}\right|_{z=0}=0,
\qquad
\left.\frac{\partial T}{\partial z}\right|_{z=H}=0.
$$

These conditions imply zero diffusive heat flux through the end faces. The FD and FV operators therefore compensate for the missing neighbouring diffusive face at each end cell. This also handles the $N_z=1$ case without introducing a spurious diffusion sink.

### θ-time integration

The finite-difference and finite-volume models use the generalized θ-method:

$$
\frac{\mathbf{T}^{n+1}-\mathbf{T}^{n}}{\Delta t}
=
(1-\theta)
\left(\mathbf{M}\mathbf{T}^{n}+\mathbf{b}\right)
+
\theta
\left(\mathbf{M}\mathbf{T}^{n+1}+\mathbf{b}\right).
$$

Typical values are:

- $\theta=0$: explicit Euler;
- $\theta=0.5$: Crank-Nicolson;
- $0.5<\theta<1$: semi-implicit scheme with increasing numerical damping;
- $\theta=1$: fully implicit Euler.

Crank-Nicolson at $\theta=0.5$ is second-order accurate in time for the linear semi-discrete system. Choosing $\theta>0.5$ introduces additional damping and generally reduces the formal temporal order to first order, which can nevertheless improve robustness for some stiff or oscillatory cases.

For consistency with the discrete state update, reported heat loss in the FD and FV solvers is accumulated using the same θ-weighted temperature:

$$
T_\theta
=
(1-\theta)T^n+\theta T^{n+1}.
$$

This avoids using a fixed midpoint heat-loss estimate when $\theta\neq0.5$.

## Numerical methods

### 1. Plug-flow model: <code>plugflow.py</code>

Function:

<code>run_plug_flow(...)</code>

The plug-flow formulation represents idealized piston transport with distributed heat loss. Advection is handled semi-Lagrangianly and heat loss is applied using split half-steps.

**Best suited to:**

- fast scenario screening;
- idealized upper bounds on stratification;
- first checks of charging/discharging behaviour;
- comparison against more diffusive models;
- large parameter sweeps where computational speed is important.

It does not explicitly represent axial diffusion.

### 2. Multi-node model: <code>multinode.py</code>

Function:

<code>run_multi_node(...)</code>

The tank is divided into well-mixed vertical layers. Fluid exchange transports energy between adjacent layers according to the charging/discharging direction, while thermal losses are applied per layer.

**Best suited to:**

- district-heating system simulations;
- storage dispatch studies;
- renewable/waste-heat integration studies;
- control-concept screening;
- applications where a full PDE model is unnecessary.

This method offers a useful compromise between computational cost and representation of vertical stratification.

### 3. Finite-difference θ-model: <code>fd_cn.py</code>

Function:

<code>run_fd_cn(...)</code>

Features:

- cell-centred grid;
- first-order upwind advection;
- second-order central axial diffusion;
- zero-gradient diffusive end conditions;
- generalized θ-time stepping;
- tridiagonal linear-system solution;
- automatic internal sub-stepping;
- θ-consistent heat-loss accounting.

This solver is useful for numerical studies of the 1D advection-diffusion-loss equation and for sensitivity studies involving axial dispersion and time-integration parameters.

### 4. Finite-volume θ-model: <code>fv_cn.py</code>

Function:

<code>run_fv_cn(...)</code>

The finite-volume model uses control-volume balances and explicit south/north face terminology.

Features:

- conservative control-volume spatial formulation;
- directional upwind advective fluxes;
- central diffusive fluxes;
- zero-gradient diffusion at external faces;
- generalized θ-time integration;
- automatic internal sub-stepping;
- θ-consistent heat-loss accounting.

This formulation is particularly useful when transparent energy balances and boundary-flux interpretation are important.

## Numerical safeguards and diagnostic numbers

The PDE solvers internally limit the sub-step according to advection, diffusion, and explicit sink considerations.

### Courant number

$$
\mathrm{Co}
=
\frac{|u|\Delta t}{\Delta z}.
$$

The implementation uses an internal CFL-based time-step limit.

### Fourier number

$$
\mathrm{Fo}
=
D_{\mathrm{ax}}
\frac{\Delta t}{\Delta z^2}.
$$

The user-adjustable <code>fo_cap</code> limits the internal time step for diffusion accuracy.

### Heat-loss sink limit

For $\theta<1$, the implementation also considers

$$
\Delta t
\le
\frac{1}
{(1-\theta)S_{\max}},
\qquad
S_{\max}
=
\max_i
\left(
\frac{H_i}{C_{\mathrm{cell}}}
\right).
$$

### Grid Péclet number

A useful diagnostic for the balance between advection and axial diffusion is

$$
\mathrm{Pe}_{\Delta z}
=
\frac{|u|\Delta z}{2D_{\mathrm{ax}}}.
$$

Large values indicate advection-dominated transport; small values indicate a stronger role for axial diffusion/dispersion.

## Where these models can be used

Typical applications include:

- **district heating and district energy** thermal-storage studies;
- hot-water accumulator and buffer-tank modelling;
- integration of **heat pumps, solar thermal, geothermal energy, industrial waste heat, CHP, biomass, and power-to-heat**;
- charging/discharging strategy assessment;
- return-temperature and storage-utilisation studies;
- thermal-storage sizing and scenario comparison;
- renewable-energy and sector-coupling research;
- model benchmarking and numerical-method comparison;
- reduced-order components inside larger Python energy-system simulations;
- teaching and research on stratified thermal energy storage.

The models are intentionally transparent and lightweight, so they can be embedded in optimization frameworks, district-heating network simulations, supervisory-control studies, or custom research workflows.

## Where these models should not be used without further validation

This repository is **not a substitute for multidimensional CFD or experimentally calibrated tank models** when the application depends strongly on:

- inlet diffuser geometry;
- buoyancy jets and entrainment;
- three-dimensional recirculation;
- detailed natural convection;
- internal heat exchangers or immersed coils;
- temperature-dependent fluid properties;
- phase-change materials;
- detailed wall conduction;
- turbulence modelling;
- geometry-specific thermocline degradation.

For design decisions, experimental validation or calibration against an appropriate reference system is recommended.

## Repository layout

~~~
.
├── examplescript.py          # Example driver and plotting
├── plugflow.py               # Semi-Lagrangian plug-flow model
├── multinode.py              # Lumped multi-layer model
├── fd_cn.py                  # Finite-difference θ-scheme
├── fv_cn.py                  # Finite-volume θ-scheme
├── test_energy_balance.py    # Regression and discrete-energy checks
├── LICENSE
└── README.md
~~~

## Requirements

Minimal dependency:

~~~
numpy
~~~

Optional dependency for the plotting section of <code>examplescript.py</code>:

~~~
matplotlib
~~~

The source modules can be used directly; the repository is not currently distributed as an installable PyPI package.

## Installation and first run

### Option A: clone with Git

~~~bash
git clone https://github.com/DrTol/dh-stratified-tank.git
cd dh-stratified-tank
~~~

Install the minimal dependencies in your preferred Python environment:

~~~bash
python -m pip install numpy matplotlib
~~~

Then run:

~~~bash
python examplescript.py
~~~

### Option B: use inside an existing scientific Python environment

Copy or clone the repository into your project workspace and import the desired solver directly. This is convenient when the tank model is one component of a larger district-heating or energy-system workflow.

## Basic Python example

The example below runs the finite-volume model for a charging period.

~~~python
import numpy as np
from fv_cn import TankParams, run_fv_cn

# Tank geometry and fluid properties
H = 6.0
D = 2.0
A = 0.25 * np.pi * D**2
Nz = 40

params = TankParams(
    H=H,
    A=A,
    Nz=Nz,
    rho=985.0,
    cp=4180.0,
    UA_side_per_m=3.0,
    UA_top=4.0,
    UA_bot=6.0,
)

# 60 min simulation with 60 s reporting intervals
time_s = np.arange(0.0, 3600.0 + 60.0, 60.0)
Nt = len(time_s) - 1

# Positive mass flow = charging from top to bottom
m_dot = np.full(Nt, 4.0)
T_in = np.full(Nt, 80.0)
T_amb = np.full(Nt, 20.0)

# Temperature vector is ordered bottom -> top
T_init = np.full(Nz, 40.0)

result = run_fv_cn(
    time_s=time_s,
    m_dot=m_dot,
    T_in=T_in,
    T_amb=T_amb,
    T_init=T_init,
    params=params,
    theta=0.55,
    D_ax=1e-4,
)

T_hist = result["T_hist"]
T_return = result["T_return"]
Q_loss_W = result["Q_loss_W"]

print("Final bottom temperature:", T_hist[-1, 0])
print("Final top temperature:", T_hist[-1, -1])
print("Mean heat loss [W]:", np.mean(Q_loss_W))
~~~

## Common solver interface

The four models follow the same general data convention.

### Main inputs

| Input | Meaning | Typical unit |
|---|---|---|
| <code>time_s</code> | Reporting-time boundaries, length $N_t+1$ | s |
| <code>m_dot</code> | Signed mass-flow rate, length $N_t$ | kg/s |
| <code>T_in</code> | Inlet temperature | °C or K |
| <code>T_amb</code> | Ambient temperature, scalar or time series | °C or K |
| <code>T_init</code> | Initial vertical profile, bottom → top | °C or K |
| <code>H</code> | Tank height | m |
| <code>A</code> | Tank cross-sectional area | m² |
| <code>Nz</code> | Number of vertical cells/layers | - |
| <code>rho</code> | Fluid density | kg/m³ |
| <code>cp</code> | Specific heat capacity | J/(kg K) |
| <code>UA_side_per_m</code> | Side-loss conductance per unit height | W/(m K) |
| <code>UA_top</code> | Top heat-loss conductance | W/K |
| <code>UA_bot</code> | Bottom heat-loss conductance | W/K |

The PDE solvers additionally accept <code>theta</code>, <code>D_ax</code>, <code>safety</code>, and <code>fo_cap</code>.

### Main outputs

Each solver returns a dictionary containing:

| Output | Meaning |
|---|---|
| <code>T_hist</code> | Temperature history with shape $(N_t+1,N_z)$ |
| <code>T_return</code> | Outlet/return temperature for each reporting interval |
| <code>Q_loss_W</code> | Average heat-loss power over each reporting interval [W] |
| <code>meta</code> | Grid spacing and inlet/outlet port log |

When the tank is idle, <code>T_return</code> is reported as <code>NaN</code> because there is no physical outlet flow during that interval.

## Verification and regression tests

Run the test suite with:

~~~bash
python -m unittest discover -v
~~~

The current regression suite includes **3 test methods covering 64 parameterized subcases**. It checks:

- preservation of a uniform temperature field in an insulated idle tank;
- conservation of total stored energy during insulated axial diffusion;
- decay of a nonuniform temperature field under diffusion without artificial boundary losses;
- idle heating and cooling energy ledgers;
- multiple θ-values;
- single-cell and multi-cell cases;
- internally sub-stepped reporting intervals.

These checks verify important **discrete numerical properties** of the implemented schemes. They should not be interpreted as experimental validation of real storage-tank behaviour or as a complete validation of advective energy balances.

## Choosing a model

A practical selection guide is:

| Need | Suggested model |
|---|---|
| Very fast idealized stratification estimate | <code>plugflow.py</code> |
| Lightweight storage component in a district-heating study | <code>multinode.py</code> |
| Study of 1D PDE behaviour or θ-scheme sensitivity | <code>fd_cn.py</code> |
| Control-volume interpretation and transparent flux accounting | <code>fv_cn.py</code> |

For research work, comparing at least two formulations can be useful because the difference between methods gives an indication of sensitivity to numerical representation and assumed axial mixing.

## Research use, extensions, and contributions

The repository is intended to remain useful for both **district-heating engineering studies and reproducible thermal-energy-storage research**. Extensions of particular interest include experimental calibration, improved mixing correlations, variable thermophysical properties, internal heat exchangers, control strategies, storage-network coupling, and comparisons with measured tank data or established reference models.

Research and engineering groups working on related thermal-storage or district-energy problems are welcome to use the models, report reproducible numerical cases, compare results, and propose technically documented extensions through GitHub issues or pull requests. This is particularly valuable where a common open model can support comparison between institutions, projects, demonstrators, or numerical approaches.

## Scientific scope and interpretation

The code should be regarded as a set of **transparent reduced-order numerical models**, not as a universally validated storage-tank digital twin. Appropriate values of $D_{\mathrm{ax}}$, heat-loss coefficients, layer count, and time resolution depend on the physical tank, operating regime, and purpose of the study.

For scientific publications or engineering applications, users should document at least:

- tank geometry and discretisation;
- thermal properties;
- heat-loss coefficients;
- inlet/outlet convention;
- $D_{\mathrm{ax}}$ where applicable;
- θ-value and time-step settings;
- calibration or validation source;
- sensitivity of conclusions to model choice and discretisation.

## Reference background

The implementation was initially informed by classic one-dimensional stratified-storage modelling work, including:

> Kleinbach, E. M. *Performance Study of One-Dimensional Models for Stratified Thermal Storage Tanks*. M.Sc. thesis, University of Wisconsin-Madison, 1990.

Users applying the code in scientific work should also consult the broader literature relevant to their specific tank geometry, operating conditions, and validation requirements.

## License

This repository is open-source under the **MIT License**. Please retain the license and acknowledge the original authorship when reusing or modifying the implementation.

## Acknowledgements

Above all, I give thanks to **Allah, The Creator (C.C.)**, and honor His name **Al-‘Alīm (The All-Knowing)**.

This repository is lovingly dedicated to my parents who have passed away, in remembrance of their guidance and support.

I also thank **ChatGPT by OpenAI** for support in reviewing and improving parts of the Python implementation and technical documentation.

External numerical review and regression-test contributions are acknowledged through the Git history and pull-request record.

---

**Keywords:** district heating thermal storage, stratified thermal energy storage, hot water storage tank, sensible heat storage, thermal energy storage Python, TES modelling, district energy, stratified tank model, finite volume thermal model, finite difference heat transfer, Crank-Nicolson, thermal storage simulation, renewable heat integration, waste heat recovery, heat pump thermal storage, Python energy modelling.
