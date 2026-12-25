# HJ_local_update

A decomposition approximates a full Hamilton-Jacobi value function by combining two subsystem value functions, V = min(V1, V2) or max(V1, V2). The approximation goes wrong near the switching surface V1 = V2 (the leaking corners). The local update recomputes only those points, plus the ones the error spreads to, so the result matches the direct computation of the full system.

## Setup

- Install [Optimized_dp](https://github.com/SFU-MARS/optimized_dp) (includes HeteroCL).
- Run every command from the repository root. Scripts run as modules, e.g. `python -m numpy_impl.local_update_3d`.
- The stationary BRT update (`stationary/`, see [below](#stationary-brt-seeded-local-update-of-a-primitive-union)) needs only numpy and numba, not Optimized_dp.

## Workflow

1. **Generate** the direct computation (ground truth) and the decomposition with `compute/`. In every case both are solved with optimized_dp's HJSolver: the direct computation solves the full system (2D, 3D, 4D or 6D), and the decomposition solves each subsystem (1D for 2d, 2D for 3d, 3D for 4d, 4D for 6d) and combines them. HJSolver runs with `accuracy="low"` (1st order ENO + forward Euler) and exactly one step per time step; if `--t_step` is above its CFL bound, the scripts stop with an error. The results are saved to `results/` in 32-bit floats (as HJSolver computes them): the direct computation with time as the last axis, shape `(x, y, …, t)` (as HJSolver returns it), and the decomposition with time as the first axis, shape `(t, x, y, …)`, so the local update can read it without reordering. The direct computation is optional: it is only used for the comparison in step 3.
2. **Local update** with `numpy_impl/` or `hcl_impl/` (HeteroCL, much faster), from a parameter file in its `params/` folder. Every case uses the same growing-region method (`growing_region.py`): the leaking set comes from the subsystem values at t = 0 (V1 = V2 and its neighbours; `get_leaking_set` in `common/leaking.py` takes a list of 2 or more initial values and uses the gap between the smallest and second-smallest, which is \|V1 − V2\| for two), and at each time step the region is that set plus the points corrected at the previous step and their neighbours. With `grow_within_step` (on for 2d), the region also grows within each step until no new point changes. At each updated point it takes the same step as HJSolver, including the Lax-Friedrichs dissipation, in 32-bit floats (`common/hj_update.py`).
3. **Results** are saved to `results/result_local_<dim>_<combine>.npy` (numpy) or `results/result_local_hcl_<dim>_<combine>.npy` (HeteroCL), time as the first axis like the decomposition. If `true_file` (the direct computation result) is given, the local update also prints the error against it at the final time (also counted without the 2 points next to each grid edge, where HJSolver extrapolates); the direct computation result is only used for this comparison, never by the local update. It can be `null`, set `"true_file": null` in the parameter file or add `--true_file null`, and then the local update runs without the comparison. The HeteroCL version saves its compiled kernel in `kernels/` and loads it on later runs.

In the tables below, times are the time-stepping loops only, measured on a machine with 32 logical CPUs: HJSolver's "Total kernel time" for the direct computation and the decomposition (summed over the subsystems), and the correction loop for the local update. Kernel builds are not included: each HJSolver call builds its kernel first (about 0.1–0.4 s more), and the HeteroCL local update times are from a second run, which loads the kernel saved by the first. The input copies before the loop are not included either.

### Time step and lookback length of each example

The lookback length (time horizon) sets the number of time steps, `lookback_length / t_step`, and matters as much as the grid: a longer horizon lets the decomposition error spread further and gives 32-bit rounding more steps to grow, so the local update corrects more points and takes longer. `t_step` is limited by HJSolver's CFL bound. Use the same `--t_step` and `--lookback_length` for the direct computation and the decomposition; the local update reads the number of steps from the files and takes `t_step` from its parameter file.

| Example | Grid (default) | `--t_step` | `--lookback_length` | Time steps |
|---|---|---|---|---|
| 2D coupled control | 101² | 0.02 | 0.2 | 10 |
| 3D Dubins car | 41³ | 0.04 | 1.0 | 25 |
| 4D Dubins car | 41 × 41 × 21 × 41 (21 points in v) | 0.02 | 0.5 | 25 |
| 6D quadrotor | 21⁶ | 0.01 | 0.1 | 10 |

### Example: 2D Coupled Control

ẋ = ux, ẏ = uy with ux² + uy² ≤ uMax², split into subsystems x and y, from the intervals |x| ≤ 1 and |y| ≤ 1. Union: the cross-shaped obstacle, avoided (`uMode` `max`). Intersection: the square target, reached (`uMode` `min`). The subsystems each get the full uMax, so their dissipation is larger than the full system's: the decomposition is also wrong at kinks of V away from the leaking set, which is why 2d grows the region within each step.

```bash
# 1. generate: results/result_{direct,decomp}_2d_union.npy, results/init_{1,2}_2d.npy
python -m compute.direct_2d --grid_size 101 --t_step 0.02 --lookback_length 0.2 --combine union
python -m compute.decomposition_2d --grid_size 101 --t_step 0.02 --lookback_length 0.2 --combine union
# 2. local update
#   option 1: numpy
python -m numpy_impl.local_update_2d --params numpy_impl/params/local_update_2d_union.json
#   option 2: parallel HeteroCL
python -m hcl_impl.local_update_2d --params hcl_impl/params/local_update_2d_union.json
```

For intersection (reach), use `--combine intersection --dynamics_params '{"uMode": "min"}'` for both compute scripts and `local_update_2d_intersection.json` (which sets `uMode` to `min`).

| Grid | Combine | `t_step` / lookback (time steps) | Points off > 1e-6 at the final time: decomposition / numpy / HeteroCL | Max error at the final time: decomposition / numpy / HeteroCL | Direct computation (odp) | Decomposition (odp) | Local update: numpy / HeteroCL |
|---|---|---|---|---|---|---|---|
| 41² | union | 0.02 / 0.2 (10) | 1233 / 0 / 0 | 0.14 / 6.0e-8 / 2.4e-7 | 0.024 s | 0.016 s | 0.21 s / 0.0013 s |
| 41² | intersection | 0.02 / 0.2 (10) | 897 / 0 / 0 | 0.13 / 6.0e-8 / 3.0e-8 | 0.024 s | 0.016 s | 0.14 s / 0.0011 s |
| 101² | union | 0.02 / 0.2 (10) | 4569 / 0 / 0 | 0.22 / 2.4e-7 / 2.4e-7 | 0.024 s | 0.016 s | 0.66 s / 0.0024 s |
| 101² | intersection | 0.02 / 0.2 (10) | 3145 / 0 / 0 | 0.1 / 2.4e-7 / 1.2e-7 | 0.024 s | 0.016 s | 0.43 s / 0.0018 s |
| 201² | union | 0.02 / 0.2 (10) | 10473 / 0 / 0 | 0.33 / 4.8e-7 / 4.8e-7 | 0.025 s | 0.016 s | 1.5 s / 0.0060 s |
| 201² | intersection | 0.02 / 0.2 (10) | 7277 / 0 / 0 | 0.085 / 4.8e-7 / 4.8e-7 | 0.025 s | 0.016 s | 0.91 s / 0.0033 s |



### Example: 3D Dubins Car

ẋ = v cos θ, ẏ = v sin θ, θ̇ = w with |w| ≤ wMax, from the rectangles |x| ≤ 0.5 and |y| ≤ 0.5. Union: the cross-shaped obstacle, avoided (`uMode` `max`). Intersection: the square target, reached (`uMode` `min`).

```bash
# 1. generate: results/result_{direct,decomp}_3d_union.npy, results/init_{1,2}_3d.npy
python -m compute.direct_3d --grid_size 41 --t_step 0.04 --lookback_length 1.0 --combine union
python -m compute.decomposition_3d --grid_size 41 --t_step 0.04 --lookback_length 1.0 --combine union
# 2. local update
#   option 1: numpy
python -m numpy_impl.local_update_3d --params numpy_impl/params/local_update_3d_union.json
#   option 2: parallel HeteroCL
python -m hcl_impl.local_update_3d --params hcl_impl/params/local_update_3d_union.json
```

For intersection (reach), use `--combine intersection --dynamics_params '{"uMode": "min"}'` for both compute scripts and `local_update_3d_intersection.json` (which sets `uMode` to `min`).

| Grid | Combine | `t_step` / lookback (time steps) | Points off > 1e-6 at the final time: decomposition / numpy / HeteroCL | Max error at the final time: decomposition / numpy / HeteroCL | Direct computation (odp) | Decomposition (odp) | Local update: numpy / HeteroCL |
|---|---|---|---|---|---|---|---|
| 41³ | union | 0.04 / 1.0 (25) | 55224 / 6 / 30 | 2.5 / 1.4e-6 / 2.4e-6 | 0.047 s | 0.051 s | 20.9 s / 0.0048 s |
| 41³ | intersection | 0.04 / 1.0 (25) | 54902 / 2 / 18 | 0.69 / 1.4e-6 / 2.1e-6 | 0.046 s | 0.051 s | 20.9 s / 0.0048 s |


### Example: 4D Dubins Car

State (x, y, v, θ): ẋ = v cos θ, ẏ = v sin θ, v̇ = a, θ̇ = w with |a| ≤ aMax = 1, |w| ≤ wMax = 1, and speed limits v ∈ [0, 2] (v̇ = 0 if a < 0 at v = 0 or a > 0 at v = 2: no reversing, top speed 2). Otherwise the same as optimized_dp's `DubinsCar4D` without disturbance. Grid x, y ∈ [−4, 4], v ∈ [0, 2], θ ∈ [−π, π] (periodic), with `--grid_size` points in x, y and θ and `--grid_size_v` points in v (default 41 and 21, so v has a spacing of 0.1). Same sets as 3d, from the rectangles |x| ≤ 0.5 and |y| ≤ 0.5 (v and θ unbounded), split into subsystems (x, v, θ) and (y, v, θ), which share v, θ and the controls. `compute/direct_4d.py` and `compute/decomposition_4d.py` mirror the 3d scripts; `--dynamics_params` takes `aMax`, `wMax` and `uMode` (default 1, 1 and `max`), and there is no `--dynamics`. All three steps use the same dynamics: the full system `dubins_car_4d` in [dynamics/dubins_4d.py](dynamics/dubins_4d.py) (direct computation and local updates) and its subsystems in [subdynamics/dubins_4d.py](subdynamics/dubins_4d.py).

```bash
# 1. generate: results/result_{direct,decomp}_4d_union.npy, results/init_{1,2}_4d.npy
python -m compute.direct_4d --grid_size 41 --grid_size_v 21 --t_step 0.02 --lookback_length 0.5 --combine union
python -m compute.decomposition_4d --grid_size 41 --grid_size_v 21 --t_step 0.02 --lookback_length 0.5 --combine union
# 2. local update
#   option 1: numpy (small grids only, e.g. --grid_size 15 --grid_size_v 11: about 30 seconds)
python -m numpy_impl.local_update_4d --params numpy_impl/params/local_update_4d_union.json
#   option 2: parallel HeteroCL
python -m hcl_impl.local_update_4d --params hcl_impl/params/local_update_4d_union.json
```

For intersection (reach), use `--combine intersection --dynamics_params '{"uMode": "min"}'` for both compute scripts and `local_update_4d_intersection.json` (which sets `uMode` to `min`).

The default `--t_step 0.02` is below HJSolver's CFL bound with 41 points in x, y, θ and 21 in v (0.025 is above). With 41 points in v, the v spacing of 0.05 lowers the bound to about 0.017, so `t_step` has to be 0.01 and the same horizon takes twice the steps.

| Grid | Combine | `t_step` / lookback (time steps) | Points off > 1e-6 at the final time: decomposition / numpy / HeteroCL | Max error at the final time: decomposition / numpy / HeteroCL | Direct computation (odp) | Decomposition (odp) | Local update: numpy / HeteroCL |
|---|---|---|---|---|---|---|---|
| 15 × 15 × 11 × 15 | union | 0.02 / 0.5 (25) | 34210 / 0 / 0 | 1.4 / 9.5e-7 / 9.5e-7 | 0.060 s | 0.073 s | 29.2 s / 0.0071 s |
| 15 × 15 × 11 × 15 | intersection | 0.02 / 0.5 (25) | 33441 / 0 / 0 | 0.73 / 4.8e-7 / 4.8e-7 | 0.061 s | 0.073 s | 29.3 s / 0.0072 s |
| 41 × 41 × 15 × 41 | union | 0.02 / 0.5 (25) | 632013 / – / 96 | 2.7 / – / 2.9e-6 | 0.33 s | 0.080 s | – / 0.10 s |
| 41 × 41 × 15 × 41 | intersection | 0.02 / 0.5 (25) | 623765 / – / 0 | 0.72 / – / 9.5e-7 | 0.37 s | 0.082 s | – / 0.099 s |
| **41 × 41 × 21 × 41 (default)** | union | 0.02 / 0.5 (25) | 878638 / – / 28 | 2.7 / – / 1.9e-6 | 0.52 s | 0.088 s | – / 0.11 s |
| **41 × 41 × 21 × 41 (default)** | intersection | 0.02 / 0.5 (25) | 866506 / – / 0 | 0.72 / – / 9.5e-7 | 0.48 s | 0.083 s | – / 0.11 s |


### Example: 6D Quadrotor

State (x, y, vx, vy, θ, w), split into subsystems (x, vx, θ, w) and (y, vy, θ, w), which share θ, w and the controls. Union: the obstacle x ≤ 0 or y ≤ 0, avoided (`uMode` `max`). Intersection: the target x ≤ 0 and y ≤ 0, reached (`uMode` `min`).

```bash
# 1. generate: results/result_{direct,decomp}_6d_union.npy, results/init_{1,2}_6d.npy
python -m compute.direct_6d --grid_size 21 --t_step 0.01 --lookback_length 0.1 --combine union
python -m compute.decomposition_6d --grid_size 21 --t_step 0.01 --lookback_length 0.1 --combine union
# 2. local update
#   option 1: numpy (small grids only, e.g. --grid_size 9)
python -m numpy_impl.local_update_6d --params numpy_impl/params/local_update_6d_union.json
#   option 2: parallel HeteroCL (about 8 s in total with the comparison, under 1 s of it the local update)
python -m hcl_impl.local_update_6d --params hcl_impl/params/local_update_6d_union.json
```

Use `--grid_size 9` for a quick run (HeteroCL under a second, numpy about 100 s).

For intersection (reach), use `--combine intersection --dynamics_params '{"uMode": "min"}'` for both compute scripts and `local_update_6d_intersection.json` (which sets `uMode` to `min`).

| Grid | Combine | `t_step` / lookback (time steps) | Points off > 1e-6 at the final time: decomposition / numpy / HeteroCL | Max error at the final time: decomposition / numpy / HeteroCL | Direct computation (odp) | Decomposition (odp) | Local update: numpy / HeteroCL |
|---|---|---|---|---|---|---|---|
| 7⁶ | union | 0.01 / 0.1 (10) | 72058 / 0 / 0 | 0.25 / 4.8e-7 / 2.4e-7 | 0.10 s | 0.084 s | 28.6 s / 0.0059 s |
| 7⁶ | intersection | 0.01 / 0.1 (10) | 71538 / 0 / 0 | 0.25 / 4.8e-7 / 4.8e-7 | 0.099 s | 0.086 s | 27.7 s / 0.0092 s |
| 9⁶ | union | 0.01 / 0.1 (10) | 279471 / 0 / 0 | 0.26 / 4.8e-7 / 2.4e-7 | 0.16 s | 0.087 s | 104 s / 0.024 s |
| 9⁶ | intersection | 0.01 / 0.1 (10) | 276310 / 0 / 0 | 0.26 / 4.8e-7 / 4.8e-7 | 0.17 s | 0.086 s | 102 s / 0.022 s |
| 21⁶ | union | 0.01 / 0.1 (10) | 26250708 / – / 0 | 0.35 / – / 4.8e-7 | 10.8 s | 0.12 s | – / 0.82 s |
| 21⁶ | intersection | 0.01 / 0.1 (10) | 26200126 / – / 0 | 0.35 / – / 9.5e-7 | 10.9 s | 0.13 s | – / 0.87 s |

All points are within 1e-6 of the direct computation (32-bit rounding), and numpy and HeteroCL are within 4.8e-7 of each other. numpy is not run at 21⁶. At 21⁶ (85.8 million points) each result file is 3.8 GB. The local update recomputes 28% of the point updates of the direct computation (239 of 858 million over the 10 steps); the whole HeteroCL script takes about 7 s and 5.2 GB: about 2 s reading the decomposition file and setting up the HeteroCL arrays, under 1 s for the local update, 2.8 s writing the 3.8 GB result. The comparison with the direct computation adds about 1.4 s (8.8 GB peak). The HeteroCL version corrects the decomposition result in place, so it only writes the updated points.

## Stationary BRT: seeded local update of a primitive union

The examples above are time-indexed: the decomposition gives the subsystem values at every time step, on the same grid and with the same solver as the full system, so they are exact away from the leaking set. `stationary/` handles the converged (stationary) avoid BRT of a union of **placed primitives**: one converged value table per obstacle face, shifted and rotated to the face, then interpolated onto the grid (tilted walls). It is used by [fast-brt](https://github.com/SFU-MARS/fast-brt) (`fast_brt.core.hj_local_update`).

**Operator** (`stationary/operator.py`, `StationaryOperator`). Arrays have shape `(x, y, v, theta)`; the 3D Dubins car has a singleton `v` axis. One step at an interior node is a monotone first-order scheme: upwind x/y neighbors along the motion, the safety-maximizing turn (and acceleration), and the CFL time step that keeps every weight nonnegative:

    S(W) = W + |cx| (W_x - W) + |cy| (W_y - W) + bt (max(W_theta-, W_theta+) - W) + bv (max(W_v-, W_v+) - W)
    F(W) = min(ell, S(W))

XY boundary nodes stay fixed, theta is periodic, and at a speed endpoint the missing neighbor is the node itself. `solve()` descends from the terminal to the fixed point of `F`.

**Why a plain union is not enough.** The union `min_i P_i` is wrong at the leaking corners, where the joint avoidance needs controls that no single primitive uses. In addition, an interpolated primitive is not an exact fixed point anywhere: `F_i(P_i) != P_i` by a small amount at almost every node. Descending from the union would "repair" that placement error everywhere and touch the whole grid.

**Offsets** (`stationary/seeded_update.py`, `seeded_solve`). Each node `j` keeps the one-step residual of its winning primitive `i* = argmin_i P_i,j` as a fixed offset:

    c_j     = P_i*,j - min(ell_i*,j, S(P_i*)_j)
    F~(W)_j = min(ell_j, min(ell_j, S(W)_j) + c_j)

- Where the whole stencil of `j` has the same winner, the union is an exact fixed point of `F~`: nothing to update.
- The union is always a supersolution of `F~` (`F~(B) <= B`), so it needs no upward stage or full-grid check before the descent.
- `F~` is monotone, so the descent `W <- min(W, F~(W))` converges.
- For exact primitives every `c_j` is 0 and `F~` is `F`: the result is the joint fixed point of the full solve.
- `F~` commutes with constant shifts, so a calibrated safety margin can be subtracted after the update without changing where it runs.

**Algorithm.** The seed is the set of nodes whose stencil sees a different winning primitive (`switching_seed`), the stationary version of `get_leaking_set`. A Jacobi active-set descent then evaluates only queued nodes; every committed change re-queues the node and the nodes whose stencil reads it. `c_j` is computed when node `j` is first visited, from the winner's values on its stencil. The update never sweeps the full grid. It spreads exactly as far as values change, which is not bounded in advance.

```python
from stationary import StationaryOperator, seeded_solve

op = StationaryOperator((nx, ny, 1, nt), dx, dy, theta, [1.0], w_max=1.0, cfl=0.8)
# values, terminals: (m, nx, ny, 1, nt), one placed primitive and its rectangle terminal per face
W, stats = seeded_solve(op, values, terminals, tol=1e-6)
stats["seed_nodes"], stats["visited_fraction"], stats["evaluations"]
```

**Accuracy.** With exact primitives the result equals the full solve. With placement error the result error stays proportional to it. In the smooth-perturbation test below it is about 5 times the perturbation, from accumulation along characteristics inside the updated region. No amplification grows with the amplitude, and the visited region grows by at most a few percent.

### Tests

```bash
python -m pytest -q tests          # about a second, numpy and numba only
```

| Test (`tests/test_stationary.py`) | What it checks |
|---|---|
| `test_operator_descends_to_a_fixed_point` | `solve()` converges below the terminal, and one more step changes nothing |
| `test_exact_primitives_reproduce_the_joint_solve` | Grid-aligned L-shaped walls: the union leaks (> 1e-2); the seeded update from exact primitives matches the full joint solve to 1e-9 without visiting the whole grid |
| `test_single_primitive_needs_no_update` | One primitive: empty seed, no evaluation, values unchanged |
| `test_smooth_placement_error_stays_bounded` | A smooth error of 1e-3 or 1e-2 on one primitive, including where its terminal is active: result error at most 10 times the error, visited region at most 20 % larger |
| `test_switching_seed_marks_both_sides_and_wraps_theta` | The seed marks both sides of a winner change and wraps around in theta |

## Parameter Files

Each local update reads its arguments from a JSON file in `numpy_impl/params/` or `hcl_impl/params/`, one per case and setting, e.g. `local_update_3d_intersection.json`. Every case takes the same arguments (`common/local_update_setup.py`), only the defaults differ. Keys are the argument names without `--`. Arguments given on the command line override the file, and `null` (in the file or on the command line) means not given. Unknown keys and invalid values stop the script with an error.


| Argument | Cases | Default | Description |
|---|---|---|---|
| `--params` | all | none | JSON parameter file |
| `--decomp_file` | all | required | Decomposition result |
| `--true_file` | all | none | Direct computation result, for the comparison |
| `--combine` | all | 2d: `intersection`, 3d/4d/6d: `union` | `union` or `intersection` |
| `--dynamics`, `--dynamics_params` | all | the case's system, `{}` | Dynamics name from [dynamics/__init__.py](dynamics/__init__.py) and its parameters as JSON, e.g. `{"uMax": 1.5, "uMode": "min"}`; the same as for the files. `uMode` is the control mode, `max` (avoid, default) or `min` (reach), independent of `--combine` |
| `--t_step` | all | 2d: `0.02`, 3d: `0.04`, 4d: `0.02`, 6d: `0.01` | Time step used to compute the files |
| `--init_1`, `--init_2` | all | `results/init_{1,2}_<dim>.npy` | Subsystem values at t = 0, for the leaking set |
| `--leaking_mode` | all | `smallest` | `smallest` (V1 = V2 and its neighbours) or `delta` (\|V1 − V2\| < δ) |
| `--grow_within_step` | all | 2d: `true`, 3d/4d/6d: `false` | Also grow the region within each time step |
| `--threshold` | all | 4d: `1e-7`, others: `1e-6` | A point counts as corrected, and its neighbours join the update region, if it differs from the decomposition by more than this |
| `--cache_dir` | HeteroCL | `kernels` | Compiled kernel cache |

Compute scripts (`compute/direct_<dim>.py`, `compute/decomposition_<dim>.py`), the same for every case:

| Argument | Default | Description |
|---|---|---|
| `--grid_size` | 2d: `101`, 3d/4d: `41`, 6d: `21` | Grid points per dimension (4d: of x, y and θ) |
| `--grid_size_v` | 4d only: `21` | Grid points of v |
| `--combine` | 2d: `intersection`, 3d/4d/6d: `union` | `union` (V = min(V1, V2)) or `intersection` (V = max(V1, V2)); does not set the control mode |
| `--dynamics`, `--dynamics_params` | the case's system, `{}` | Dynamics name from [dynamics/__init__.py](dynamics/__init__.py) and its parameters as JSON, including `uMode` (`max` by default, `min` to reach) |
| `--t_step` | 2d: `0.02`, 3d: `0.04`, 4d: `0.02`, 6d: `0.01` | Time step, at most HJSolver's CFL bound (the scripts stop with an error otherwise) |
| `--lookback_length` | 2d: `0.2`, 3d: `1.0`, 4d: `0.5`, 6d: `0.1` | Look-back length, `lookback_length / t_step` time steps |
| `--results_dir` | `results` | Output folder |

3d and 4d only: `--accuracy` (HJSolver accuracy, default `low`, which matches the local updates) and `--plot` (also save an interactive plot to `plots/`).

## Code Layout

    dynamics/      full systems: coupled_2d.py, dubins_3d.py, dubins_4d.py, quadrotor_6d.py (numpy and HeteroCL methods)
    subdynamics/   their subsystems, same file names
    compute/       direct computation and decomposition per case (HJSolver, hj_solver_wrapper.py),
                   config_{2d,3d,4d,6d}.py: grid, initial values, file names and local update defaults of each case
    numpy_impl/    numpy local updates: local_update_{2d,3d,4d,6d}.py, growing_region.py, params/
    hcl_impl/      HeteroCL local updates: local_update_{2d,3d,4d,6d}.py, growing_region.py, kernel_cache.py, params/
    stationary/    stationary (converged) BRT: monotone operator (operator.py), seeded local update of a primitive
                   union (seeded_update.py); numpy and numba only
    tests/         tests of stationary/
    common/        shared code: local update arguments and setup (local_update_setup.py), HJSolver step and spatial
                   derivative (hj_update.py, spatial_deriv.py), leaking set, statistics, parameter files, union/intersection,
                   reading the large decomposition file straight into HeteroCL (npy_io.py),
                   plotly overlays of several value functions (plotting.py, not used by any script)
    results/       saved results (not in git)
    kernels/       compiled HeteroCL kernels (not in git)
