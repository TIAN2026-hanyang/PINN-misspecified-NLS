"""2W | Derivative-dependent compensation: c q q_x

Run this file directly to train 63 case(s) on CUDA. Use --device cpu for CPU.
--prepare-only creates and verifies the study inputs and plan without training.
The first run creates 2W/inputs. Outputs and checkpoints go to 2W/results.
Dependencies: Python 3.11, PyTorch, DeepXDE, NumPy, SciPy, Matplotlib,
scikit-learn and scikit-optimize. No external project files required.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback
import numpy as np

os.environ['DDE_BACKEND'] = 'pytorch'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
SCRIPT = Path(__file__).resolve()
PACKAGE = SCRIPT.parent
PROBLEM = '2W'
FAMILY = 'derivative'
SEEDS = (1234,)
INPUTS = PACKAGE / PROBLEM / 'inputs'
RESULTS = PACKAGE / PROBLEM / 'results'


class cfg:
    """Numerical settings. The L-BFGS budget is an upper bound."""
    PROBLEMS = (PROBLEM,)
    DEPTHS = (6,)
    WIDTH = 40
    SAMPLINGS = ("LHS",)
    CONFIGURATIONS = ("adaptive_decay",)
    SEED = 1234
    EVALUATION_SEED = 3260
    LOWER = (-10.0, -10.0, 0.0)
    UPPER = (10.0, 10.0, 1.0)
    ALPHAS = (0.4, 1.0, -1.0, -2.0)
    KAPPA_BRANCH = "paper_plus"
    DTYPE = "float32"
    INITIAL_COUNT = 2000
    BOUNDARY_COUNT = 2000
    INTERIOR_COUNT = 10000
    EVALUATION_COUNT = 100000
    ADAPTIVE_SCALE = 10.0
    ADAPTIVE_INITIAL = 0.1
    ADAM_LR = 1e-3
    ADAM_DECAY_RATE = 0.9
    ADAM_DECAY_STEPS = 2000
    ADAM_STEPS = 10000
    LBFGS_ITERATIONS = 30000
    LBFGS_HISTORY = 50
    LBFGS_GTOL = 1e-5
    LBFGS_FTOL = 2.220446049250313e-16
    MONITOR_INTERVAL = 1000
    PROGRESS_SECONDS = 30
    DEVICE = "cuda"
    PDE_POINT_SET = "interior_only"
    CUSTOM_EARLY_STOPPING = False
    SELECT_BEST_TEST_OR_VALIDATION_MODEL = False


    @staticmethod
    def adam_learning_rate(configuration, completed_steps):
        """Update k+1 uses eta(k), with k=number of completed Adam updates."""
        if configuration == "tanh_fixed":
            return cfg.ADAM_LR
        if configuration == "adaptive_decay":
            return cfg.ADAM_LR * cfg.ADAM_DECAY_RATE ** (completed_steps / cfg.ADAM_DECAY_STEPS)
        raise ValueError(configuration)

    # New training protocol: no changes to physics, network, dtype or optimizer settings.
    RESAMPLING_PERIOD = 100
    RESAMPLING_NAMESPACE = 20261218
    VALIDATION_SEED = 63260
    VALIDATION_INTERIOR_COUNT = 10000
    VALIDATION_INITIAL_COUNT = 2000
    VALIDATION_BOUNDARY_COUNT = 2000
    FRESH_TEST_SEED = 73260
    FRESH_TEST_COUNT = 100000

# Analytical field and physical equation

ALPHAS = (0.4, 1.0, -1.0, -2.0)
KAPPA = (-ALPHAS[2] + np.sqrt(ALPHAS[2]**2 -
          4*ALPHAS[1]*(ALPHAS[0]+ALPHAS[3]/2)))/(2*ALPHAS[1])


def _coordinates(points):
    value = np.asarray(points)
    dtype = np.float64 if value.dtype == np.float64 else np.float32
    value = np.asarray(value, dtype=dtype)
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError("Expected an (N,3) array of (x,y,t) coordinates")
    if not np.isfinite(value).all():
        raise ValueError("Coordinates must be finite")
    s = value[:, 0:1] + dtype(KAPPA)*value[:, 1:2]
    t = value[:, 2:3]
    return s, t, dtype


def exact_solution(points, problem):
    """Return [real(q),imag(q)] at the supplied coordinates and precision."""
    s, t, dtype = _coordinates(points)
    beta = dtype(ALPHAS[3])
    s2, tau2 = s*s, (beta*t)**2
    if problem == "1W":
        denominator = 4*s2 + 4*tau2 + 1
        amplitude_real = 4/denominator - 1
        amplitude_imag = -8*beta*t/denominator
    elif problem == "2W":
        # Algebraically identical to the expanded G21, G22 and H2 in the PDF.
        g21 = -192*(s2+5*tau2)*(s2+tau2)-288*(s2+3*tau2)+36
        g22 = -384*(s2+tau2)**2+576*s2-192*tau2+360
        # Sum-of-nonnegative-terms representation: denominator >= 9.
        denominator = 64*(s2+tau2)**3+48*(s2-3*tau2)**2+108*s2+396*tau2+9
        amplitude_real = 1+g21/denominator
        amplitude_imag = -beta*g22*t/denominator
    else:
        raise ValueError(f"Unknown problem: {problem}")
    cosine, sine = np.cos(beta*t), np.sin(-beta*t)
    result = np.hstack([amplitude_real*cosine-amplitude_imag*sine,
                        amplitude_real*sine+amplitude_imag*cosine])
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite analytical field")
    return result.astype(dtype, copy=False)


def reference_pde(x, q):
    """Real/imaginary reference NLSE residuals; all four alphas are fixed."""
    import deepxde as dde
    alpha1, alpha2, alpha3, alpha4 = ALPHAS
    u, v = q[:, 0:1], q[:, 1:2]
    u_t = dde.grad.jacobian(q, x, i=0, j=2)
    v_t = dde.grad.jacobian(q, x, i=1, j=2)
    u_xx = dde.grad.hessian(q, x, component=0, i=0, j=0)
    u_yy = dde.grad.hessian(q, x, component=0, i=1, j=1)
    u_xy = dde.grad.hessian(q, x, component=0, i=0, j=1)
    v_xx = dde.grad.hessian(q, x, component=1, i=0, j=0)
    v_yy = dde.grad.hessian(q, x, component=1, i=1, j=1)
    v_xy = dde.grad.hessian(q, x, component=1, i=0, j=1)
    norm2 = u*u+v*v
    return [-v_t+alpha1*u_xx+alpha2*u_yy+alpha3*u_xy-alpha4*norm2*u,
             u_t+alpha1*v_xx+alpha2*v_yy+alpha3*v_xy-alpha4*norm2*v]


def field_metrics(pred, ref):
    """Paper Eqs. (23),(24), float32 aggregation and no extra factor of 1/2."""
    pred, ref = np.asarray(pred,dtype=np.float32), np.asarray(ref,dtype=np.float32)
    if pred.shape != ref.shape or pred.ndim != 2 or pred.shape[1] != 2 or not len(pred):
        raise ValueError("Predicted and reference fields must have matching nonempty (N,2) shapes")
    if not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise FloatingPointError("Nonfinite prediction or reference")
    square = np.sum((pred-ref)**2,axis=1,dtype=np.float32)
    reference_sum = np.sum(ref**2,dtype=np.float32)
    if reference_sum <= 0:
        raise ValueError("Relative L2 is undefined for a zero reference field")
    return dict(RMSE_q=float(np.sqrt(np.mean(square,dtype=np.float32))),
                Rel_L2_q=float(np.sqrt(np.sum(square,dtype=np.float32)/reference_sum)))

# Network and initialization

def make_network(depth, configuration):
    import torch
    import deepxde as dde
    if depth not in cfg.DEPTHS or configuration not in cfg.CONFIGURATIONS:
        raise ValueError((depth, configuration))
    net = dde.nn.FNN([3] + [cfg.WIDTH] * depth + [2], "tanh", "Glorot normal")
    if configuration == "adaptive_decay":
        net.register_parameter("a", torch.nn.Parameter(torch.tensor([cfg.ADAPTIVE_INITIAL], dtype=torch.float32)))
        # One scalar shared by EVERY hidden layer. The final linear layer is unchanged.
        net.activation = lambda z: torch.tanh(cfg.ADAPTIVE_SCALE * net.a * z)
    else:
        net.register_parameter("a", None)
    return net


def weight_state(net):
    return {key: value for key, value in net.state_dict().items() if key != "a"}

# Paired Latin hypercube sampling and validation

LOWER = np.array([-10.,-10.,0.],dtype=np.float32)
UPPER = np.array([10.,10.,1.],dtype=np.float32)
TRAIN_SEED = 1234
EVALUATION_SEED = 3260


def _lhs(rng, count, dimension):
    """Randomized Latin hypercube: exactly one draw in each marginal stratum."""
    values = np.empty((count,dimension),dtype=np.float64)
    for axis in range(dimension):
        # One random permutation per axis and an independent uniform jitter.
        values[:,axis] = (rng.permutation(count)+rng.random(count))/count
    return values


def _scale_open(unit, lower, upper, strata_count=None):
    lower, upper = np.asarray(lower,dtype=np.float32),np.asarray(upper,dtype=np.float32)
    points = (np.asarray(lower,dtype=np.float64)+
              unit*(np.asarray(upper,dtype=np.float64)-lower)).astype(np.float32)
    lo = np.nextafter(lower,upper)
    hi = np.nextafter(upper,lower)
    points = np.clip(points,lo,hi).astype(np.float32,copy=False)
    if strata_count is not None:
        # Float32 rounding can cross an internal LHS stratum edge. Project such
        # coordinates to the nearest float32 value strictly inside THEIR bin.
        strata = np.floor(unit*strata_count).astype(np.int64)
        span = np.asarray(upper,dtype=np.float64)-lower
        left = lower+strata/strata_count*span
        right = lower+(strata+1)/strata_count*span
        left32,right32 = left.astype(np.float32),right.astype(np.float32)
        left32 = np.where(left32.astype(np.float64)<=left,
                          np.nextafter(left32,np.float32(np.inf)),left32)
        right32 = np.where(right32.astype(np.float64)>=right,
                           np.nextafter(right32,np.float32(-np.inf)),right32)
        if np.any(left32>right32):raise ValueError("LHS strata too narrow for float32")
        points = np.clip(points,left32,right32)
    return points.astype(np.float32,copy=False)


def build_arrays(train_seed=TRAIN_SEED, evaluation_seed=EVALUATION_SEED):
    """Build shared IC/BC, paired RS/LHS interiors and an independent test set."""
    train = np.random.default_rng(train_seed)
    xy = _scale_open(_lhs(train,2000,2),LOWER[:2],UPPER[:2],2000)
    initial = np.column_stack([xy,np.zeros(2000,dtype=np.float32)])
    faces = []
    for axis,side in [(0,-10.),(0,10.),(1,-10.),(1,10.)]:
        other_axis = 1-axis
        face = np.empty((500,3),dtype=np.float32)
        face[:,axis] = np.float32(side)
        varying = _scale_open(_lhs(train,500,2),[-10.,0.],[10.,1.],500)
        face[:,other_axis],face[:,2] = varying[:,0],varying[:,1]
        faces.append(face)
    boundary = np.vstack(faces)
    interior_rs = _scale_open(train.random((10000,3)),LOWER,UPPER)
    interior_lhs = _scale_open(_lhs(train,10000,3),LOWER,UPPER,10000)
    test = np.random.default_rng(evaluation_seed)
    evaluation = _scale_open(_lhs(test,100000,3),LOWER,UPPER,100000)
    return dict(initial=initial,boundary=boundary,interior_RS=interior_rs,
                interior_LHS=interior_lhs,evaluation=evaluation)


def _training_counts():
    return (cfg.INTERIOR_COUNT, cfg.INITIAL_COUNT, cfg.BOUNDARY_COUNT)


def _draw_arrays(rng, interior_count, initial_count, boundary_count):
    lower, upper = np.asarray(cfg.LOWER, dtype=np.float32), np.asarray(cfg.UPPER, dtype=np.float32)
    if boundary_count % 4:
        raise ValueError("Boundary count must be divisible by four spatial faces")
    xy = _scale_open(_lhs(rng, initial_count, 2),
                              lower[:2], upper[:2], initial_count)
    initial = np.column_stack([xy, np.full(initial_count, lower[2], dtype=np.float32)])
    faces, per_face = [], boundary_count // 4
    for axis, side in ((0, lower[0]), (0, upper[0]), (1, lower[1]), (1, upper[1])):
        other_axis = 1 - axis
        varying = _scale_open(_lhs(rng, per_face, 2),
            [lower[other_axis], lower[2]], [upper[other_axis], upper[2]], per_face)
        face = np.empty((per_face, 3), dtype=np.float32)
        face[:, axis] = side
        face[:, other_axis], face[:, 2] = varying[:, 0], varying[:, 1]
        faces.append(face)
    boundary = np.vstack(faces)
    interior = _scale_open(_lhs(rng, interior_count, 3),
                                    lower, upper, interior_count)
    arrays = dict(initial=initial, boundary=boundary, interior=interior)
    validate_arrays(arrays, (interior_count, initial_count, boundary_count))
    return arrays


def validate_arrays(arrays, counts=None):
    """Check dtype, shape, domain/face membership, and LHS marginal strata."""
    counts = _training_counts() if counts is None else counts
    lower, upper = np.asarray(cfg.LOWER, dtype=np.float64), np.asarray(cfg.UPPER, dtype=np.float64)
    expected = dict(zip(('interior', 'initial', 'boundary'), counts))
    for name, count in expected.items():
        values = np.asarray(arrays[name])
        if values.shape != (count, 3) or values.dtype != np.float32:
            raise ValueError(f"{name}: expected float32 ({count},3), got {values.dtype} {values.shape}")
        if not np.isfinite(values).all() or np.any(values < lower) or np.any(values > upper):
            raise ValueError(f"{name}: invalid coordinates")
    interior, initial, boundary = (arrays[name] for name in ('interior', 'initial', 'boundary'))
    if not np.all((interior > lower) & (interior < upper)):
        raise ValueError("PDE coordinates must be strictly interior")
    if not np.all(initial[:, 2] == lower[2]) or not np.all((initial[:, :2] > lower[:2]) & (initial[:, :2] < upper[:2])):
        raise ValueError("Initial coordinates must lie at t_min with open spatial coordinates")
    per_face = expected['boundary'] // 4
    if per_face * 4 != expected['boundary']:
        raise ValueError("Boundary count must be divisible by four")
    designs = [(interior, lower, upper), (initial[:, :2], lower[:2], upper[:2])]
    for face_index, (axis, side) in enumerate(((0, lower[0]), (0, upper[0]), (1, lower[1]), (1, upper[1]))):
        face = boundary[face_index * per_face:(face_index + 1) * per_face]
        varying_axes = [1 - axis, 2]
        varying = face[:, varying_axes]
        lo, hi = lower[varying_axes], upper[varying_axes]
        if not np.all(face[:, axis] == side) or not np.all((varying > lo) & (varying < hi)):
            raise ValueError(f"Incorrect coordinates on boundary face {face_index}")
        designs.append((varying, lo, hi))
    for points, lo, hi in designs:
        count = len(points)
        strata = np.floor((points.astype(np.float64) - lo) / (hi - lo) * count).astype(np.int64)
        expected_strata = np.arange(count)
        if any(not np.array_equal(np.sort(strata[:, axis]), expected_strata) for axis in range(points.shape[1])):
            raise ValueError("A point design does not contain exactly one point per marginal LHS stratum")


def batch_arrays(batch_index, inputs_dir=None, seed=None):
    """Batch 0: original points. Batch k>0: SeedSequence([seed,namespace,k])."""
    if isinstance(batch_index, (bool, np.bool_)) or not isinstance(batch_index, (int, np.integer)) or batch_index < 0:
        raise ValueError("batch_index must be a nonnegative integer")
    if batch_index == 0:
        source = (INPUTS if inputs_dir is None else Path(inputs_dir)) / 'points.npz'
        with np.load(source, allow_pickle=False) as saved:
            arrays = {name: saved[key].copy() for name, key in
                      [('initial', 'initial'), ('boundary', 'boundary'), ('interior', 'interior_LHS')]}
        validate_arrays(arrays)
        return arrays
    sequence = np.random.SeedSequence([cfg.SEED if seed is None else int(seed), cfg.RESAMPLING_NAMESPACE, int(batch_index)])
    return _draw_arrays(np.random.default_rng(sequence), *_training_counts())


def arrays_hashes(arrays):
    """Hashes of C-order float32 coordinates, including the full training layout."""
    def digest(values):
        return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
    bc = np.vstack([arrays['initial'], arrays['initial'], arrays['boundary'], arrays['boundary']])
    result = {name + '_sha256': digest(arrays[name]) for name in ('initial', 'boundary', 'interior')}
    result['ic_bc_points_sha256'] = digest(bc)
    result['train_x_sha256'] = digest(np.vstack([bc, arrays['interior']]))
    return result


def _conditions(problem, arrays):
    import deepxde as dde
    initial, boundary = arrays['initial'], arrays['boundary']
    initial_values, boundary_values = exact_solution(initial, problem), exact_solution(boundary, problem)
    return [dde.icbc.PointSetBC(initial, initial_values[:, 0:1], component=0),
            dde.icbc.PointSetBC(initial, initial_values[:, 1:2], component=1),
            dde.icbc.PointSetBC(boundary, boundary_values[:, 0:1], component=0),
            dde.icbc.PointSetBC(boundary, boundary_values[:, 1:2], component=1)]


def validation_arrays():
    """A fixed LHS validation design independent of ALL training RNG streams."""
    counts = (getattr(cfg, 'VALIDATION_INTERIOR_COUNT', 10000),
              getattr(cfg, 'VALIDATION_INITIAL_COUNT', 2000),
              getattr(cfg, 'VALIDATION_BOUNDARY_COUNT', 2000))
    return _draw_arrays(np.random.default_rng(cfg.VALIDATION_SEED), *counts)


def evaluate_validation(model, problem, arrays, prediction_batch_size=4096, residual_batch_size=512, pde_operator=None):
    """Monitor-only metrics: complex errors and PDE residuals, no parameter update.

    The network and derivatives remain float32; sums/squared errors for these
    diagnostic metrics are accumulated in float64. The original final-test
    metric implementation remains unchanged in field_metrics.
    """
    if prediction_batch_size < 1 or residual_batch_size < 1:
        raise ValueError("Evaluation batch sizes must be positive")
    was_training = model.net.training
    try:
        fields = {}
        for name in ('interior', 'initial', 'boundary'):
            points = arrays[name]
            predicted = np.vstack([model.predict(points[start:start + prediction_batch_size])
                                   for start in range(0, len(points), prediction_batch_size)])
            exact = exact_solution(points, problem)
            if predicted.shape != exact.shape or not np.isfinite(predicted).all():
                raise FloatingPointError(f"Invalid validation prediction for {name}")
            fields[name] = (predicted.astype(np.float64), exact.astype(np.float64))
        points = arrays['interior']
        residuals = []
        for start in range(0, len(points), residual_batch_size):
            batch = points[start:start + residual_batch_size]
            components = model.predict(batch, operator=reference_pde if pde_operator is None else pde_operator)
            if not isinstance(components, (tuple, list)) or len(components) != 2:
                raise ValueError("Expected separate real and imaginary PDE residuals")
            residuals.append(np.hstack(components).astype(np.float64))
        residual = np.vstack(residuals)
        if residual.shape != (len(points), 2) or not np.isfinite(residual).all():
            raise FloatingPointError("Invalid validation PDE residual")
        error_squared = {name: np.sum((pred - exact)**2, axis=1) for name, (pred, exact) in fields.items()}
        residual_squared = np.sum(residual**2, axis=1)
        reference_sum = float(np.sum(fields['interior'][1]**2))
        if reference_sum <= 0:
            raise ValueError("Relative error undefined for zero reference field")
        lpde = float(np.mean(residual_squared))
        lic, lbc = (float(np.mean(error_squared[name])) for name in ('initial', 'boundary'))
        result = dict(Validation_RMSE_q=float(np.sqrt(np.mean(error_squared['interior']))),
            Validation_Rel_L2_q=float(np.sqrt(np.sum(error_squared['interior']) / reference_sum)),
            Validation_L_PDE=lpde, Validation_L_IC=lic, Validation_L_BC=lbc,
            Validation_L_forward=lpde + lic + lbc,
            Validation_PDE_Point_Count=len(points),
            Validation_IC_Point_Count=len(arrays['initial']), Validation_BC_Point_Count=len(arrays['boundary']))
        reduced = points[:, 0].astype(np.float64) + KAPPA * points[:, 1].astype(np.float64)
        core = np.abs(reduced) <= 1.0
        early = points[:, 2] <= 0.2
        energy = float(np.sum(residual_squared))
        result['Validation_Core_PDE_Energy_Fraction'] = float(np.sum(residual_squared[core]) / energy) if energy else 0.0
        result['Validation_Early_PDE_Energy_Fraction'] = float(np.sum(residual_squared[early]) / energy) if energy else 0.0
        result['Validation_Core_Point_Count'] = int(core.sum())
        if np.any(core):
            result['Validation_Core_RMSE_q'] = float(np.sqrt(np.mean(error_squared['interior'][core])))
        return result
    finally:
        model.net.train(was_training)

# Experiment plan

FAMILIES = (FAMILY,)
NOISE_LEVELS = (0.0, 0.01, 0.05)
OBSERVATION_COUNT = 1000
OBSERVATION_SEED_OFFSET = 4026
NOISE_SEED_OFFSET = 5026


def seeds_for_family(family):
    if family != FAMILY:
        raise ValueError(family)
    return SEEDS


def _tag(value):
    return format(float(value), "g").replace("-", "m").replace(".", "p")


def cases(problem=PROBLEM, family=FAMILY):
    if problem != PROBLEM or family != FAMILY:
        return []
    rows = []
    for seed in SEEDS:
        for noise in NOISE_LEVELS:
            for alpha4 in (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0):
                for initial in (-1.0, 0.0, 1.0):
                    rows.append(dict(
                        number=154 + len(rows),
                        case=f"{problem}_{family}_seed{seed}_{_tag(100 * noise)}pct_a4_{_tag(alpha4)}_cinit_{_tag(initial)}",
                        problem=problem, family=family, seed=int(seed), fixed_alpha4=alpha4,
                        c_initial=initial, alpha4_initial=None,
                        parameter_name="c", parameter_initial=initial,
                        noise=float(noise)))
    return [dict(row, depth=6, width=40, sampling='LHS', configuration='adaptive_decay') for row in rows]

# Observations, inverse residual and data constraints

def make_observations(task):
    """Return only NumPy arrays, directly serializable by np.savez_compressed.

    Identical coordinates and standard-normal draws are used across coefficient
    initializations and noise levels. This preserves paired comparisons while
    keeping the observation/noise RNG streams independent of network training.
    The old scripts' exact random coordinates/draws are intentionally not reused.
    """
    if task["family"] not in FAMILIES or task["problem"] not in cfg.PROBLEMS:
        raise ValueError("Unknown inverse task")
    noise = float(task["noise"])
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("Noise must be nonnegative and finite")
    point_seed = int(task["seed"]) + OBSERVATION_SEED_OFFSET
    noise_seed = int(task["seed"]) + NOISE_SEED_OFFSET
    rng = np.random.default_rng(point_seed)
    points = _scale_open(
        _lhs(rng, OBSERVATION_COUNT, 3),
        cfg.LOWER, cfg.UPPER, OBSERVATION_COUNT)
    clean = exact_solution(points, task["problem"])
    component_std = np.std(clean, axis=0, dtype=np.float32)
    noise_rng = np.random.default_rng(noise_seed)
    normal = np.column_stack((noise_rng.standard_normal(OBSERVATION_COUNT),
                              noise_rng.standard_normal(OBSERVATION_COUNT)))
    # Match the source's in-place float32 assignment after float64 Gaussian draw.
    values = (clean + noise * component_std * normal).astype(np.float32)
    return dict(points=points, clean=clean, values=values,
                standard_normal=normal, noise_added=values - clean,
                component_std=component_std,
                noise_level=np.asarray(noise, dtype=np.float64),
                point_seed=np.asarray(point_seed, dtype=np.int64),
                noise_seed=np.asarray(noise_seed, dtype=np.int64))


def observation_hashes(observations):
    """Coordinate, clean-label and actual observation fingerprints."""
    return {key + "_sha256": hashlib.sha256(
        np.ascontiguousarray(observations[key]).tobytes()).hexdigest()
        for key in ("points", "clean", "values", "standard_normal")}


def loss_weights(task, completed_adam):
    """Source observation schedule, frozen at the Adam endpoint for L-BFGS.

    Update k+1 uses lambda(k)=10+90 exp(-k/2000). After the final Adam update,
    monitoring and L-BFGS use lambda(10000), matching the source callback order.
    No additional multiplier should be applied to already weighted DDE losses.
    """
    if task["family"] not in FAMILIES or completed_adam < 0:
        raise ValueError("Invalid task or Adam step count")
    k = min(int(completed_adam), cfg.ADAM_STEPS)
    weight = 10.0 + 90.0 * math.exp(-k / 2000.0)
    return [1.0] * 6 + [weight, weight]


def make_operators(task, parameter):
    """Return augmented NLSE and Eq.17 residual evaluated on the predicted q.

    Noise tasks infer alpha4 with no correction operator. The other tasks infer
    one constant c while alpha4 is fixed at the task's misspecified value:
      derivative: +c q q_x
      quintic:    +c |q|^4 q
      saturable:  +c q/(1+|q|^2).
    The common reference NLSE is reused verbatim and the mismatch is added.
    """
    family = task["family"]
    if family not in FAMILIES:
        raise ValueError(f"Unknown inverse family: {family}")
    if family != "noise" and task["fixed_alpha4"] is None:
        raise ValueError("Operator studies require a fixed alpha4")

    def eq17(x, q):
        u, v = q[:, 0:1], q[:, 1:2]
        norm2 = u * u + v * v
        alpha4 = parameter if family == "noise" else float(task["fixed_alpha4"])
        delta_alpha4 = alpha4 - ALPHAS[3]
        real = -delta_alpha4 * norm2 * u
        imag = -delta_alpha4 * norm2 * v
        import deepxde as dde
        u_x = dde.grad.jacobian(q, x, i=0, j=0)
        v_x = dde.grad.jacobian(q, x, i=1, j=0)
        real = real + parameter * (u * u_x - v * v_x)
        imag = imag + parameter * (u * v_x + v * u_x)
        return [real, imag]

    def pde(x, q):
        base = reference_pde(x, q)
        mismatch = eq17(x, q)
        return [base[0] + mismatch[0], base[1] + mismatch[1]]

    return pde, eq17


def _observed_conditions(problem, arrays, observations):
    import deepxde as dde
    points, values = observations["points"], observations["values"]
    if points.shape != (OBSERVATION_COUNT, 3) or values.shape != (OBSERVATION_COUNT, 2):
        raise ValueError("Expected exactly 1,000 fixed complex observations")
    if points.dtype != np.float32 or values.dtype != np.float32:
        raise ValueError("Training coordinates and observations must be float32")
    if not np.isfinite(points).all() or not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite observations")
    return _conditions(problem, arrays) + [
        dde.icbc.PointSetBC(points, values[:, 0:1], component=0),
        dde.icbc.PointSetBC(points, values[:, 1:2], component=1)]


def assert_data_points(data, problem, arrays, observations, pde=None):
    """Verify PDE membership, all six conditions and their live device labels."""
    import deepxde as dde
    validate_arrays(arrays)
    conditions = [(arrays["initial"], exact_solution(arrays["initial"], problem)),
                  (arrays["boundary"], exact_solution(arrays["boundary"], problem)),
                  (observations["points"], observations["values"])]
    expected_bc = np.vstack([points for points, _ in conditions for _ in range(2)])
    assert data.num_bcs == [len(points) for points, _ in conditions for _ in range(2)]
    assert np.array_equal(data.anchors, arrays["interior"])
    assert np.array_equal(data.train_x_all, arrays["interior"])
    assert np.array_equal(data.train_x_bc, expected_bc)
    assert np.array_equal(data.train_x, np.vstack([expected_bc, arrays["interior"]]))
    assert data.train_x.dtype == np.float32
    assert data.test_x is data.train_x
    if pde is not None:
        assert data.pde is pde
    for i, (points, values) in enumerate(conditions):
        for component in (0, 1):
            condition = data.bcs[2 * i + component]
            assert condition.component == component
            assert np.array_equal(condition.points, points)
            assert np.array_equal(dde.backend.to_numpy(condition.values), values[:, component:component+1])


def make_data(problem, arrays, observations, pde):
    """Eight MSE terms; PDE has only the shared 10,000 interior anchors."""
    import deepxde as dde
    validate_arrays(arrays)
    geometry = dde.geometry.GeometryXTime(
        dde.geometry.Rectangle(cfg.LOWER[:2], cfg.UPPER[:2]),
        dde.geometry.TimeDomain(cfg.LOWER[2], cfg.UPPER[2]))
    data = dde.data.TimePDE(
        geometry, pde, _observed_conditions(problem, arrays, observations),
        num_domain=0, num_boundary=0, num_initial=0,
        anchors=arrays["interior"], num_test=None)
    assert_data_points(data, problem, arrays, observations, pde)
    return data


def replace_data_points(data, problem, arrays, observations, pde=None):
    """Refresh IC/BC/PDE points while keeping fixed observations and optimizer.

    This mirrors the forward cache refresh; it never inserts observation points
    into PDE anchors, redraws noise, recompiles a model, or resets an optimizer.
    """
    validate_arrays(arrays)
    if data.num_domain or data.num_boundary or data.num_initial or data.num_test is not None:
        raise ValueError("Expected an explicitly sampled anchor-only TimePDE")
    if pde is not None:
        data.pde = pde
    data.bcs = _observed_conditions(problem, arrays, observations)
    data.anchors = np.array(arrays["interior"], dtype=np.float32, copy=True)
    data.train_x_all = data.train_x_bc = None
    data.train_x = data.train_y = data.train_aux_vars = None
    data.test_x = data.test_y = data.test_aux_vars = None
    data.train_next_batch()
    data.test()
    assert_data_points(data, problem, arrays, observations, pde)
    return data


def residual_metrics(model, points, pde, eq17, batch_size=512):
    """Complex residual RMSE on supplied coordinates, with bounded memory.

    Derivatives remain float32 as in training. Accumulation uses float64 to
    avoid batch-partition-dependent summation. No extra factor of 1/2 is used.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or batch_size < 1:
        raise ValueError("Expected nonempty (N,3) coordinates and positive batch_size")
    was_training = model.net.training
    try:
        result = {}
        for name, operator in (("Global_PDE_RMSE", pde), ("Eq17_R_mis", eq17)):
            if operator is None:
                continue
            total = 0.0
            for start in range(0, len(points), batch_size):
                batch = points[start:start + batch_size]
                components = model.predict(batch, operator=operator)
                if not isinstance(components, (list, tuple)) or len(components) != 2:
                    raise ValueError("Expected real and imaginary residual components")
                residual = np.hstack(components).astype(np.float64)
                if residual.shape != (len(batch), 2) or not np.isfinite(residual).all():
                    raise FloatingPointError("Nonfinite or malformed residual")
                total += float(np.sum(residual * residual, dtype=np.float64))
            result[name] = math.sqrt(total / len(points))
        return result
    finally:
        model.net.train(was_training)

# Saving final fields

SPACE_POINTS = 301
PREDICTION_BATCH_SIZE = 4096
FORMAT_VERSION = 1


def _finite(name, values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise FloatingPointError(f'Nonfinite {name} in physical-field data')
    return values


def export_field_data(model, problem, output_directory):
    """Save a full x-y grid at final_time=cfg.UPPER[2], without drawing figures."""
    if problem not in cfg.PROBLEMS:
        raise ValueError(f'Unsupported problem: {problem}')
    lower = _finite('lower bounds', np.asarray(cfg.LOWER, dtype=np.float64))
    upper = _finite('upper bounds', np.asarray(cfg.UPPER, dtype=np.float64))
    if lower.shape != (3,) or upper.shape != (3,) or not np.all(upper > lower):
        raise ValueError('Expected three increasing spatial/time bounds')
    final_time = float(upper[2])
    x = np.linspace(lower[0], upper[0], SPACE_POINTS, dtype=np.float32)
    y = np.linspace(lower[1], upper[1], SPACE_POINTS, dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing='xy')
    xyt = np.column_stack((xx.ravel(), yy.ravel(),
                           np.full(xx.size, final_time, dtype=np.float32)))
    reference = _finite('analytical field', exact_solution(xyt, problem))
    predictions = []
    for start in range(0, len(xyt), PREDICTION_BATCH_SIZE):
        points = xyt[start:start+PREDICTION_BATCH_SIZE]
        values = _finite('predicted field', model.predict(points))
        if values.shape != (len(points), 2) or not np.issubdtype(values.dtype, np.floating):
            raise ValueError('Prediction must contain real/imaginary columns, shape (N,2)')
        predictions.append(values)
    prediction = np.vstack(predictions)
    if reference.shape != prediction.shape:
        raise ValueError('Reference and prediction shapes differ')
    exact64, pred64 = reference.astype(np.float64), prediction.astype(np.float64)
    amplitude_exact = np.hypot(exact64[:, 0], exact64[:, 1])
    amplitude_pred = np.hypot(pred64[:, 0], pred64[:, 1])
    difference = pred64-exact64
    error_complex = np.hypot(difference[:, 0], difference[:, 1])
    error_amplitude = np.abs(amplitude_pred-amplitude_exact)
    arrays = dict(format_version=np.array(FORMAT_VERSION, dtype=np.int64),
                  problem=np.array(problem), x=x, y=y,
                  final_time=np.array(final_time, dtype=np.float32),
                  grid_shape=np.array(xx.shape, dtype=np.int64), xyt=xyt,
                  q_exact=reference, q_pred=prediction,
                  amplitude_exact=amplitude_exact, amplitude_pred=amplitude_pred,
                  error_complex=error_complex, error_amplitude=error_amplitude)
    for name in ('amplitude_exact','amplitude_pred','error_complex','error_amplitude'):
        _finite(name, arrays[name])
    destination = Path(output_directory).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    data_file = destination/'final_time_fields.npz'
    temporary = destination/'final_time_fields.tmp.npz'
    np.savez_compressed(temporary, **arrays)
    temporary.replace(data_file)
    metadata = dict(format_version=FORMAT_VERSION, problem=problem, final_time=final_time,
        domain=dict(lower=lower.tolist(), upper=upper.tolist()),
        grid=dict(nx=SPACE_POINTS, ny=SPACE_POINTS, shape=list(xx.shape),
                  point_count=len(xyt), endpoint_inclusive=True,
                  order='y-major; reshape flat arrays to (ny,nx) in C order'),
        component_order=['real','imaginary'],
        raw_dtype=str(prediction.dtype), diagnostic_error_dtype='float64',
        prediction_batch_size=PREDICTION_BATCH_SIZE,
        model_policy='Final stopped model; no checkpoint selection using evaluation or grid data',
        definitions=dict(amplitude='sqrt(real(q)^2+imag(q)^2)',
            complex_error='abs(q_pred-q_exact)',
            amplitude_error='abs(abs(q_pred)-abs(q_exact))',
            metric_scope='This 2D grid does not replace the independent 100000-point 3D evaluation set'),
        maximum_complex_absolute_error=float(error_complex.max()),
        maximum_amplitude_absolute_error=float(error_amplitude.max()),
        grid_complex_rmse=float(np.sqrt(np.mean(error_complex**2))),
        data_file=data_file.name, data_sha256=hashlib.sha256(data_file.read_bytes()).hexdigest(),
        figures_generated=False, plotting_entry='plot_fields.py')
    meta_file = destination/'field_metadata.json'
    temporary_meta = destination/'field_metadata.tmp.json'
    temporary_meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
                              encoding='utf-8')
    temporary_meta.replace(meta_file)
    return metadata

# Input generation and checkpoint bookkeeping

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace(source, target):
    for attempt in range(60):
        try:
            Path(source).replace(target)
            return
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(0.1)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    replace(temporary, path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    replace(temporary, path)


def scientific_settings():
    return {key: value for key, value in vars(cfg).items() if key.isupper() and key != "DEVICE"}


def get_seed_inputs(seed):
    return INPUTS if seed == cfg.SEED else INPUTS / 'seeds' / str(seed)


def build_inputs(folder):
    """Reproduce the saved CPU initialization, paired training design and independent tests."""
    import torch
    import deepxde as dde
    torch.set_default_device('cpu')
    dde.config.set_default_float('float32')
    for seed in SEEDS:
        destination = folder if seed == cfg.SEED else folder / 'seeds' / str(seed)
        destination.mkdir(parents=True, exist_ok=True)
        points = build_arrays(seed)
        if seed != cfg.SEED:
            points.pop('evaluation')
        np.savez_compressed(destination / 'points.npz', **points)
        if seed == cfg.SEED:
            np.savez_compressed(folder / f'reference_{PROBLEM}.npz', **{
                key: exact_solution(points[key], PROBLEM)
                for key in ('initial', 'boundary', 'evaluation')})
            test = build_arrays(seed, cfg.FRESH_TEST_SEED)['evaluation']
            np.savez_compressed(folder / f'fresh_test_{PROBLEM}.npz',
                                xyt=test, q_exact=exact_solution(test, PROBLEM))
            np.savez_compressed(folder / 'validation.npz', **validation_arrays())
        dde.config.set_random_seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        state = weight_state(make_network(6, 'adaptive_decay'))
        checkpoint = dict(network=state, seed=seed, depth=6, width=40,
                          tensor_sha256=tensor_hash(state))
        torch.save(checkpoint, destination / 'initial_depth6.pt')
    files = {p.relative_to(folder).as_posix(): digest(p)
             for p in sorted(folder.rglob('*')) if p.is_file()}
    write_json(folder / 'manifest.json', dict(settings=scientific_settings(),
               files=files, script_sha256=digest(SCRIPT)))


def prepare():
    """Create inputs only on the first invocation. Verify them on every restart."""
    if not INPUTS.exists():
        import tempfile
        INPUTS.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=INPUTS.parent) as tmp:
            new = Path(tmp) / 'inputs'
            build_inputs(new)
            new.rename(INPUTS)
    manifest = read_json(INPUTS / 'manifest.json')
    if manifest['settings'] != json.loads(json.dumps(scientific_settings())) or manifest['script_sha256'] != digest(SCRIPT):
        raise RuntimeError('Script or settings changed. Use a fresh folder for this experiment.')
    for name, value in manifest['files'].items():
        if digest(INPUTS / name) != value:
            raise RuntimeError(f'Changed input: {name}')
    return manifest


def prepare_run(run_dir):
    inputs = prepare()
    path = Path(run_dir) / 'manifest.json'
    manifest = dict(problem=PROBLEM, family=FAMILY, settings=inputs['settings'],
                    seeds=list(SEEDS), code=inputs['script_sha256'],
                    inputs_manifest_sha256=digest(INPUTS / 'manifest.json'),
                    input_files=inputs['files'])
    if path.exists() and read_json(path) != manifest:
        raise RuntimeError('Results use different inputs or settings. Use a fresh folder.')
    if not path.exists():
        write_json(path, manifest)
    return manifest

# Adam training and L-BFGS refinement

def tensor_hash(state):
    return hashlib.sha256(b''.join(value.detach().cpu().contiguous().numpy().tobytes()
                                   for value in state.values())).hexdigest()


def worker(args):
    import numpy as np
    import torch
    import deepxde as dde
    import scipy
    selected = [row for row in cases() if row['case'] == args.case]
    assert len(selected) == 1
    description = selected[0]
    args.problem = description['problem']
    training_seed = description['seed']
    seed_inputs = get_seed_inputs(training_seed)
    args.depth, args.sampling, args.configuration = 6, 'LHS', 'adaptive_decay'
    root = Path(args.run_dir).resolve()
    prepare_run(root)
    case = root / ('smoke' if args.smoke else 'cases') / description['case']
    case.mkdir(parents=True, exist_ok=True)
    if (case / 'result.json').exists():
        previous = read_json(case / 'result.json')
        if previous.get('Status') == 'complete':
            assert previous['Manifest_SHA256'] == digest(root / 'manifest.json')
            assert previous['Smoke'] == args.smoke
            print('SKIP completed case', description['case'], flush=True)
            return
    status = dict(case=description['case'], problem=args.problem, pid=os.getpid(),
                  started=now(), status='running', phase='setup', smoke=args.smoke)
    started, elapsed_offset = time.perf_counter(), 0.
    def progress(**values):
        status.update(values)
        status.update(updated=now(), elapsed_seconds=elapsed_offset + time.perf_counter() - started)
        write_json(case / 'progress.json', status)
    try:
        progress()
        dde.config.set_default_float('float32')
        dde.config.set_random_seed(training_seed)
        torch.manual_seed(training_seed)
        np.random.seed(training_seed)
        random.seed(training_seed)
        device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable in this Python environment.')
        if device.type == 'cpu':
            torch.set_num_threads(1)
            torch.autograd.set_multithreading_enabled(False)
        torch.set_default_device(device)
        inverse_parameter = torch.nn.Parameter(torch.tensor([description['parameter_initial']], dtype=torch.float32))
        pde_operator, eq17_operator = make_operators(description, inverse_parameter)
        observations = make_observations(description)
        observation_path = case / 'observations.npz'
        if observation_path.exists():
            with np.load(observation_path, allow_pickle=False) as saved:
                assert set(saved.files) == set(observations)
                for key in observations:
                    assert np.array_equal(saved[key], observations[key]), ('observation mismatch', key)
        else:
            temporary = observation_path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, **observations)
            replace(temporary, observation_path)
        observation_hash = digest(observation_path)
        def training_batch(index):
            return batch_arrays(index, inputs_dir=seed_inputs, seed=training_seed)
        data = make_data(args.problem, training_batch(0), observations, pde_operator)
        active_batch_index = 0
        active_arrays = training_batch(0)
        resampling_period = 2 if args.smoke else cfg.RESAMPLING_PERIOD
        sampling_history = []
        validation_elapsed = 0.0
        with np.load(INPUTS / 'validation.npz') as saved:
            validation_points = {key: saved[key] for key in saved.files}
        def save_batch():
            batch_dir = case / 'training_batches'
            batch_dir.mkdir(exist_ok=True)
            destination = batch_dir / f'batch_{active_batch_index:03d}.npz'
            if destination.exists():
                with np.load(destination, allow_pickle=False) as saved:
                    for key in active_arrays:
                        assert np.array_equal(saved[key], active_arrays[key]), ('saved training batch modified', destination, key)
            else:
                temporary = destination.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, **active_arrays)
                replace(temporary, destination)
            event = dict(batch=active_batch_index, first_adam_step=active_batch_index*resampling_period+1,
                         **arrays_hashes(active_arrays))
            if not any(row['batch'] == active_batch_index for row in sampling_history):
                sampling_history.append(event)
            write_csv(case / 'resampling_log.csv', sampling_history)
        save_batch()
        net = make_network(args.depth, args.configuration)
        canonical = torch.load(seed_inputs / f'initial_depth{args.depth}.pt', map_location='cpu', weights_only=True)
        state = {key: value.to(device=device, dtype=torch.float32) for key, value in canonical['network'].items()}
        missing, unexpected = net.load_state_dict(state, strict=False)
        assert missing == (['a'] if net.a is not None else []) and not unexpected
        assert all(parameter.dtype == torch.float32 for parameter in net.parameters())
        initial_hash = tensor_hash(weight_state(net))
        assert initial_hash == canonical['tensor_sha256']
        net.register_parameter('inverse_parameter', inverse_parameter)
        adam_cap, lbfgs_cap = (4, 3) if args.smoke else (cfg.ADAM_STEPS, cfg.LBFGS_ITERATIONS)
        interval = 1 if args.smoke else cfg.MONITOR_INTERVAL
        metadata = dict(**description, dtype='float32', evaluation_seed=cfg.EVALUATION_SEED,
            device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            python=sys.version, torch=torch.__version__, deepxde=dde.__version__, numpy=np.__version__, scipy=scipy.__version__,
            kappa_branch=cfg.KAPPA_BRANCH, kappa=float(KAPPA), alphas=list(cfg.ALPHAS),
            domain_lower=cfg.LOWER, domain_upper=cfg.UPPER, network_weight_count=sum(p.numel() for n,p in net.named_parameters() if n not in ('a', 'inverse_parameter')),
            inverse_parameter_count=1, observations_sha256=observation_hash,
            observation_count=len(observations['points']),
            constraint_points_hash_scope='IC/BC/observation constraint rows, including real/imaginary duplication',
            observation_policy='Fixed LHS observations; noise only in the observation labels, drawn once and saved',
            activation_parameter_count=0 if net.a is None else 1, activation_initial=None if net.a is None else cfg.ADAPTIVE_INITIAL,
            activation_scope='all hidden layers share ONE scalar a', a_trainable_in_both_stages=net.a is not None,
            pde_points=len(data.train_x_all), initial_points=cfg.INITIAL_COUNT, boundary_points=cfg.BOUNDARY_COUNT,
            total_input_rows=len(data.train_x), initial_weights_sha256=initial_hash,
            training_points_sha256=hashlib.sha256(data.train_x_all.tobytes()).hexdigest(),
            ic_bc_points_sha256=hashlib.sha256(data.train_x_bc.tobytes()).hexdigest(),
            input_manifest_sha256=digest(INPUTS / 'manifest.json'), manifest_sha256=digest(root / 'manifest.json'),
            adam_cap=adam_cap, lbfgs_cap=lbfgs_cap, monitor_interval=interval, smoke=args.smoke,
            adam_initial_lr=cfg.ADAM_LR, adam_decay=args.configuration=='adaptive_decay',
            lbfgs_gtol=cfg.LBFGS_GTOL, lbfgs_ftol=cfg.LBFGS_FTOL, lbfgs_history=cfg.LBFGS_HISTORY,
            loss_weights=loss_weights(description, 0),
            observation_weight_schedule='10+90*exp(-completed_adam/2000), frozen during L-BFGS',
            custom_early_stopping=False, threshold_step_statistics=False,
            evaluation_used_for_training_or_selection=False,
            protocol='Adam resampling of interior, initial and boundary LHS points; fixed last batch for L-BFGS',
            resampling_period=resampling_period, resampling_namespace=cfg.RESAMPLING_NAMESPACE,
            validation_seed=cfg.VALIDATION_SEED,
            validation_used_for_training_stopping_or_selection=False,
            fresh_test_seed=cfg.FRESH_TEST_SEED,
            runtime_note='Runtime versions and GPU are recorded; exact bitwise reproduction across environments is not guaranteed')
        model = dde.Model(data, net)
        def compile_optimizer(phase):
            if phase == 'adam':
                optimizer = torch.optim.Adam(net.parameters(), lr=cfg.ADAM_LR)
                model.compile(optimizer, loss_weights=loss_weights(description, adam_done))
            else:
                dde.optimizers.config.set_LBFGS_options(maxiter=lbfgs_cap, maxfun=max(1, lbfgs_cap * 5 // 4),
                    maxcor=cfg.LBFGS_HISTORY, ftol=cfg.LBFGS_FTOL, gtol=cfg.LBFGS_GTOL, maxls=50)
                model.compile('L-BFGS', loss_weights=loss_weights(description, adam_done))
            assert len(model.opt.param_groups) == 1
            assert any(p is inverse_parameter for p in model.opt.param_groups[0]['params'])
            if net.a is not None:
                assert net.a.requires_grad and any(p is net.a for p in model.opt.param_groups[0]['params'])
        phase, adam_done, lbfgs_done = 'adam', 0, 0
        history, stop_reason = [], None
        checkpoint_path = case / 'checkpoint_latest.pt'
        if checkpoint_path.exists():
            restored = torch.load(checkpoint_path, map_location=device, weights_only=False)
            for key in ['case', 'manifest_sha256', 'initial_weights_sha256', 'training_points_sha256',
                        'ic_bc_points_sha256', 'observations_sha256', 'adam_cap', 'lbfgs_cap', 'smoke']:
                assert restored['metadata'][key] == metadata[key], key
            net.load_state_dict(restored['network'])
            phase, adam_done, lbfgs_done = restored['phase'], restored['adam_steps'], restored['lbfgs_iterations']
            history, stop_reason = restored['history'], restored['stop_reason']
            elapsed_offset = restored['elapsed_seconds']
            active_batch_index = restored['active_batch_index']
            active_arrays = restored['active_training_points']
            regenerated = training_batch(active_batch_index)
            for key in regenerated:
                assert np.array_equal(active_arrays[key], regenerated[key]), ('resume batch mismatch', key)
            replace_data_points(data, args.problem, active_arrays, observations, pde_operator)
            sampling_history = restored['sampling_history']
            validation_elapsed = restored['validation_elapsed_seconds']
            save_batch()
            compile_optimizer(phase)
            model.opt.load_state_dict(restored['optimizer'])
            torch.set_rng_state(restored['torch_rng'].cpu())
            if device.type == 'cuda': torch.cuda.set_rng_state_all([v.cpu() for v in restored['cuda_rng']])
            np.random.set_state(restored['numpy_rng'])
            random.setstate(restored['python_rng'])
            write_json(case / 'resume_check.json', dict(phase=phase, adam_steps=adam_done,
                lbfgs_iterations=lbfgs_done, optimizer_restored=True, network_a_and_inverse_parameter_restored=True, updated=now()))
        else:
            compile_optimizer(phase)
        # Write the current runtime only after checkpoint compatibility was checked.
        runtime_path = case / 'runtime_history.json'
        runtime_history = read_json(runtime_path) if runtime_path.exists() else []
        runtime_history.append(dict(recorded=now(), resumed=checkpoint_path.exists(),
            adam_steps=adam_done, lbfgs_iterations=lbfgs_done,
            **{key:metadata[key] for key in ['device','gpu','python','torch','deepxde','numpy','scipy']}))
        write_json(runtime_path, runtime_history)
        if not (case / 'metadata_initial.json').exists():
            write_json(case / 'metadata_initial.json', metadata)
        write_json(case / 'metadata.json', metadata)
        def optimizer_state():
            return next(iter(model.opt.state.values())) if model.opt.state else {}
        def iteration():
            return int(optimizer_state().get('n_iter', 0))
        def activation_value():
            return None if net.a is None else float(net.a.detach().item())
        def checkpoint(filename):
            path = case / filename
            temporary = path.with_suffix('.tmp.pt')
            torch.save(dict(network=net.state_dict(), optimizer=model.opt.state_dict(), phase=phase,
                adam_steps=adam_done, lbfgs_iterations=lbfgs_done, history=history, stop_reason=stop_reason,
                elapsed_seconds=elapsed_offset + time.perf_counter() - started, metadata=metadata,
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                active_batch_index=active_batch_index, active_training_points=active_arrays,
                sampling_history=sampling_history, validation_elapsed_seconds=validation_elapsed,
                observations=observations, loss_weights=list(model.loss_weights)), temporary)
            replace(temporary, path)
        def record(delta):
            nonlocal validation_elapsed
            losses = np.asarray(model._outputs_losses(True, data.train_x, data.train_y, data.train_aux_vars)[1])
            assert losses.shape == (8,) and np.isfinite(losses).all()
            row = dict(phase=phase, adam_steps=adam_done, lbfgs_iterations=lbfgs_done,
                total_steps=adam_done+lbfgs_done, delta_lbfgs_iterations=delta,
                lbfgs_function_evaluations=int(optimizer_state().get('func_evals', 0)) if phase=='lbfgs' else 0,
                L_total=float(losses.sum()), L_forward=float(losses[:6].sum()), L_PDE=float(losses[:2].sum()),
                L_IC=float(losses[2:4].sum()), L_BC=float(losses[4:6].sum()),
                L_Obs_Weighted=float(losses[6:8].sum()),
                L_Obs_Unweighted=float(losses[6:8].sum()/model.loss_weights[6]),
                Observation_Weight=float(model.loss_weights[6]),
                Data_to_PDE_Ratio=float(losses[6:8].sum()/losses[:2].sum()) if losses[:2].sum()>0 else None,
                Inverse_Parameter=float(inverse_parameter.detach().item()),
                adam_lr_last_used=float(model.opt.param_groups[0]['lr']) if phase=='adam' else None,
                a=activation_value(), effective_slope=None if net.a is None else cfg.ADAPTIVE_SCALE*activation_value(),
                elapsed_seconds=elapsed_offset+time.perf_counter()-started, recorded=now())
            row.update(dict(zip(['pde_real','pde_imag','ic_real','ic_imag','bc_real','bc_imag','obs_real_weighted','obs_imag_weighted'],map(float,losses))))
            validation_started = time.perf_counter()
            row.update(evaluate_validation(model, args.problem, validation_points, pde_operator=pde_operator))
            validation_elapsed += time.perf_counter() - validation_started
            row.update(training_batch=active_batch_index,
                       validation_elapsed_seconds=validation_elapsed,
                       elapsed_seconds=elapsed_offset+time.perf_counter()-started)
            if phase == 'lbfgs':
                opt_state = optimizer_state()
                previous_gradient = opt_state.get('prev_flat_grad')
                row['LBFGS_Previous_Gradient_Inf'] = (float(previous_gradient.abs().max().item())
                    if previous_gradient is not None else None)
                row['LBFGS_Last_Step_Size'] = float(opt_state['t']) if 't' in opt_state else None
            history.append(row)
            write_csv(case / 'trace.csv', history)
            write_json(case / 'trace.json', history)
            checkpoint('checkpoint_latest.pt')
            progress(phase=phase, adam_steps=adam_done, lbfgs_iterations=lbfgs_done,
                     total_steps=adam_done+lbfgs_done, L_forward=row['L_forward'], L_total=row['L_total'],
                     inverse_parameter=row['Inverse_Parameter'], a=row['a'], adam_lr=row['adam_lr_last_used'],
                     validation_rmse=row['Validation_RMSE_q'], validation_pde=row['Validation_L_PDE'],
                     training_batch=active_batch_index)
            print('CHECK ' + str({k:row[k] for k in ['phase','total_steps','training_batch','L_forward','L_PDE','Validation_RMSE_q','Validation_L_PDE','adam_lr_last_used','a']}),flush=True)
        if not history:
            record(0)
            checkpoint('checkpoint_initial.pt')
        if phase == 'adam':
            last_progress = time.perf_counter()
            while adam_done < adam_cap:
                next_batch = adam_done // resampling_period
                if next_batch != active_batch_index:
                    active_batch_index = next_batch
                    active_arrays = training_batch(active_batch_index)
                    replace_data_points(data, args.problem, active_arrays, observations, pde_operator)
                    save_batch()
                rate = cfg.adam_learning_rate(args.configuration, adam_done)
                model.opt.param_groups[0]['lr'] = rate
                model.loss_weights = loss_weights(description, adam_done)
                model.train_step(data.train_x, data.train_y, data.train_aux_vars)
                adam_done += 1
                model.loss_weights = loss_weights(description, adam_done)
                model.train_state.step = model.train_state.iteration = adam_done
                if adam_done % interval == 0 or adam_done == adam_cap:
                    record(0)
                    if args.stop_after_adam_check and adam_done >= args.stop_after_adam_check:
                        progress(status='paused_for_verification')
                        return
                elif time.perf_counter() - last_progress >= cfg.PROGRESS_SECONDS:
                    progress(phase=phase, adam_steps=adam_done, lbfgs_iterations=0,
                             total_steps=adam_done, a=activation_value(), adam_lr=rate)
                    last_progress = time.perf_counter()
            checkpoint('checkpoint_adam.pt')
            export_field_data(model, args.problem, case / 'field_data_adam')
            phase = 'lbfgs'
            compile_optimizer(phase)
            record(0)
        assert adam_done == adam_cap and iteration() == lbfgs_done
        frozen_hashes = arrays_hashes(active_arrays)
        assert active_batch_index == (adam_cap - 1) // resampling_period
        write_json(case / 'lbfgs_frozen_batch.json', dict(batch=active_batch_index, **frozen_hashes))
        while lbfgs_done < lbfgs_cap and stop_reason is None:
            assert arrays_hashes(active_arrays) == frozen_hashes
            assert np.array_equal(data.train_x_all, active_arrays['interior'])
            before = iteration()
            evaluations_before = int(optimizer_state().get('func_evals', 0))
            requested = min(interval, lbfgs_cap - before)
            # Limits are per optimizer.step call. Function evaluations are NOT iterations.
            group = model.opt.param_groups[0]
            group['max_iter'] = requested
            group['max_eval'] = max(2, requested * 5 // 4)
            model.train_step(data.train_x, data.train_y, data.train_aux_vars)
            lbfgs_done = iteration()
            delta = lbfgs_done - before
            evaluations_delta = int(optimizer_state().get('func_evals', 0)) - evaluations_before
            assert 0 <= delta <= requested
            if delta == 0:
                stop_reason = 'optimizer_internal_termination'
            elif delta < requested and evaluations_delta < group['max_eval']:
                stop_reason = 'optimizer_internal_termination'
            # Hitting the per-call max_eval permits a subsequent call with remaining iteration budget.
            model.train_state.step = model.train_state.iteration = adam_done + lbfgs_done
            record(delta)
            if args.stop_after_lbfgs_check and lbfgs_done >= args.stop_after_lbfgs_check:
                progress(status='paused_for_verification')
                return
        if stop_reason is None:
            stop_reason = 'smoke_iteration_cap' if args.smoke else 'iteration_cap'
        checkpoint('checkpoint_final.pt')
        checkpoint('checkpoint_latest.pt')
        training_elapsed = elapsed_offset+time.perf_counter()-started
        progress(phase='final_evaluation', stop_reason=stop_reason)
        # Historical common test is for comparison; a separate fresh holdout is evaluated only here.
        with np.load(INPUTS / 'points.npz') as saved:
            points = saved['evaluation']
        with np.load(INPUTS / f'reference_{args.problem}.npz') as saved:
            reference = saved['evaluation']
        predictions = np.vstack([model.predict(points[start:start+4096]) for start in range(0, len(points), 4096)])
        assert predictions.dtype == reference.dtype == points.dtype == np.float32
        assert np.isfinite(predictions).all()
        errors = field_metrics(predictions, reference)
        np.savez_compressed(case / 'predictions_final.npz', xyt=points, q_pred=predictions, q_exact=reference)
        losses = np.asarray(model._outputs_losses(True, data.train_x, data.train_y, data.train_aux_vars)[1])
        assert losses.shape == (8,) and np.isfinite(losses).all()
        inverse_metrics = residual_metrics(model, points, pde_operator, eq17_operator)
        recovered = float(inverse_parameter.detach().item())
        if description['family'] == 'noise':
            inverse_metrics.update(Recovered_a4=recovered, E_a4=abs(recovered-cfg.ALPHAS[3])/abs(cfg.ALPHAS[3]))
            if args.problem == '2W':
                xx, yy = np.meshgrid(np.linspace(cfg.LOWER[0],cfg.UPPER[0],80),
                                     np.linspace(cfg.LOWER[1],cfg.UPPER[1],80))
                ic_points = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size,cfg.LOWER[2])]).astype(np.float32)
                inverse_metrics['IC_PDE_Res'] = residual_metrics(model, ic_points, pde_operator, eq17_operator)['Global_PDE_RMSE']
        else:
            inverse_metrics['Recovered_c'] = recovered
            inverse_metrics['Abs_c'] = abs(recovered)
        with np.load(INPUTS / f'fresh_test_{args.problem}.npz') as saved:
            fresh_points, fresh_reference = saved['xyt'], saved['q_exact']
        fresh_predictions = np.vstack([model.predict(fresh_points[start:start+4096])
            for start in range(0, len(fresh_points), 4096)])
        fresh_errors = field_metrics(fresh_predictions, fresh_reference)
        np.savez_compressed(case / 'predictions_fresh_test.npz', xyt=fresh_points,
                            q_pred=fresh_predictions, q_exact=fresh_reference)
        progress(phase='physical_field_data_export', stop_reason=stop_reason)
        field_started = time.perf_counter()
        field_summary = export_field_data(model, args.problem, case / 'field_data')
        field_elapsed = time.perf_counter()-field_started
        result = dict(Experiment_Number=description['number'], Case=description['case'], Problem=args.problem,
            Family=description['family'], Parameter_Name=description['parameter_name'],
            Parameter_Initial=description['parameter_initial'], Fixed_alpha4=description['fixed_alpha4'],
            Noise=description['noise'], Inverse_Parameter=recovered, **inverse_metrics,
            Depth=args.depth, Width=cfg.WIDTH, Sampling=args.sampling, Configuration=args.configuration,
            Seed=training_seed, DType='float32', Device=str(device), Kappa=float(KAPPA), Kappa_Branch=cfg.KAPPA_BRANCH,
            Adam_Iterations=adam_done, LBFGS_Iterations=lbfgs_done, Total_Iterations=adam_done+lbfgs_done,
            LBFGS_Function_Evaluations=int(optimizer_state().get('func_evals', 0)), Stop_Reason=stop_reason,
            Adam_Initial_LR=cfg.ADAM_LR, Adam_Last_Update_LR=cfg.adam_learning_rate(args.configuration,adam_done-1),
            Adam_LR_At_Completed_Budget=cfg.adam_learning_rate(args.configuration,adam_done),
            Adaptive_a_Final=activation_value(), Activation_Parameter_Count=metadata['activation_parameter_count'],
            Network_Weight_Count=metadata['network_weight_count'], **errors,
            L_total=float(losses.sum()), L_forward=float(losses[:6].sum()), L_PDE=float(losses[:2].sum()),
            Loss_PDE_real=float(losses[0]), Loss_PDE_imag=float(losses[1]),
            L_IC=float(losses[2:4].sum()), L_BC=float(losses[4:6].sum()),
            L_Obs_Weighted=float(losses[6:8].sum()), L_Obs_Unweighted=float(losses[6:8].sum()/model.loss_weights[6]),
            Observation_Weight=float(model.loss_weights[6]), Observations_SHA256=observation_hash,
            PDE_Point_Count=len(data.train_x_all), Evaluation_Point_Count=len(points), Evaluation_Seed=cfg.EVALUATION_SEED,
            Initial_Weights_SHA256=initial_hash,
            Initial_Interior_Points_SHA256=metadata['training_points_sha256'],
            Initial_IC_BC_Points_SHA256=metadata['ic_bc_points_sha256'],
            Final_Training_Batch=active_batch_index, Resampling_Period=resampling_period,
            Resampling_Batches=len(sampling_history),
            Final_Interior_Points_SHA256=hashlib.sha256(data.train_x_all.tobytes()).hexdigest(),
            Final_IC_BC_Points_SHA256=hashlib.sha256(data.train_x_bc.tobytes()).hexdigest(),
            Fresh_Test_RMSE_q=fresh_errors['RMSE_q'], Fresh_Test_Rel_L2_q=fresh_errors['Rel_L2_q'],
            Fresh_Test_Seed=cfg.FRESH_TEST_SEED,
            **{key:value for key,value in history[-1].items() if key.startswith('Validation_')},
            Evaluation_Points_SHA256=hashlib.sha256(points.tobytes()).hexdigest(),
            Manifest_SHA256=metadata['manifest_sha256'], Status='complete', Smoke=args.smoke,
            Training_Elapsed_Seconds=training_elapsed,
            Validation_Elapsed_Seconds=validation_elapsed,
            Training_Seconds_Excluding_Validation=training_elapsed-validation_elapsed,
            Field_Data_Export_Seconds=field_elapsed,
            Field_Metadata='field_data/field_metadata.json',
            Field_Data_File='field_data/final_time_fields.npz',
            Figures_Generated=False,
            Elapsed_Seconds=elapsed_offset+time.perf_counter()-started, Finished=now())
        write_json(case / 'field_summary.json', field_summary)
        write_json(case / 'result.json', result)
        progress(status='complete', phase='complete', RMSE_q=result['RMSE_q'],
                 Rel_L2_q=result['Rel_L2_q'], stop_reason=stop_reason)
        print('RESULT ' + str(result), flush=True)
    except BaseException as exc:
        progress(status='failed', error=repr(exc))
        traceback.print_exc()
        raise

# Completion checks, summaries and process control

GROUP_FIELDS = ('Family', 'Problem', 'Noise', 'Fixed_alpha4', 'Parameter_Name', 'Parameter_Initial')
METRICS = ('RMSE_q', 'Rel_L2_q', 'Global_PDE_RMSE', 'Eq17_R_mis',
           'L_total', 'L_PDE', 'Inverse_Parameter', 'Training_Elapsed_Seconds')
MEAN_FIELDS = [*GROUP_FIELDS, 'Seeds_Completed', 'Seeds_Expected', 'Seeds_List',
               'Complete_Expected_Seeds', 'Summary_Status', 'Summary_Type',
               *(name + suffix for name in METRICS for suffix in ('_mean', '_std'))]


def write_rows(path, rows, empty_fields):
    """Replace even an empty table, so a stale prior summary cannot survive."""
    if rows:
        write_csv(path, rows)
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.csv')
    with temporary.open('w', newline='', encoding='utf-8-sig') as handle:
        csv.DictWriter(handle, fieldnames=empty_fields).writeheader()
    replace(temporary, path)


def validate_result(result, spec, manifest_hash, result_path):
    if result.get('Status') != 'complete' or result.get('Smoke') is not False:
        return False
    expected = dict(Case=spec['case'], Problem=spec['problem'], Family=spec['family'],
                    Seed=spec['seed'], Noise=spec['noise'],
                    Fixed_alpha4=spec['fixed_alpha4'], Parameter_Name=spec['parameter_name'],
                    Parameter_Initial=spec['parameter_initial'], Manifest_SHA256=manifest_hash)
    for key, value in expected.items():
        if result.get(key) != value:
            raise RuntimeError(f'Result {key} mismatch in {result_path}: '
                               f'{result.get(key)!r} != {value!r}')
    return True


def collect(run_dir, family, problem, persist=True):
    """Read completed non-smoke results under the current checked manifest."""
    run_dir = Path(run_dir)
    prepare_run(run_dir)
    manifest_hash = digest(run_dir / 'manifest.json')
    rows = []
    for spec in cases(problem=problem, family=family):
        path = run_dir / 'cases' / spec['case'] / 'result.json'
        if not path.is_file():
            continue
        result = read_json(path)
        if validate_result(result, spec, manifest_hash, path):
            rows.append({**result, 'Experiment_Number': spec['number']})
    if persist:
        write_rows(run_dir / 'results.csv', rows, ['Case', 'Problem', 'Family', 'Seed', 'Status'])
        write_json(run_dir / 'results.json', rows)
    return rows


def seed_summaries(rows):
    """Family-specific seed completeness; single-seed SD remains undefined."""
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in GROUP_FIELDS)
        seed = int(row['Seed'])
        expected_seeds = set(seeds_for_family(row['Family']))
        if seed not in expected_seeds:
            raise ValueError(f'Unexpected seed {seed} in summary')
        per_seed = groups.setdefault(key, {})
        if seed in per_seed:
            raise ValueError(f'Duplicate seed {seed} for summary group {key}')
        per_seed[seed] = row
    results = []
    for key, per_seed in groups.items():
        expected_seeds = set(seeds_for_family(key[0]))
        complete = set(per_seed) == expected_seeds
        summary = dict(zip(GROUP_FIELDS, key))
        summary.update(Seeds_Completed=len(per_seed), Seeds_Expected=len(expected_seeds),
                       Seeds_List=';'.join(str(seed) for seed in sorted(per_seed)),
                       Complete_Expected_Seeds=complete,
                       Summary_Status='complete' if complete else 'partial',
                       Summary_Type='single_seed' if len(expected_seeds) == 1 else 'cross_seed')
        for metric in METRICS:
            values = []
            for seed in sorted(per_seed):
                raw = per_seed[seed].get(metric)
                if raw is None or raw == '':
                    # Never average a metric over fewer seeds than the group's
                    # reported count when that metric is absent for a task.
                    values = []
                    break
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError(f'Nonfinite {metric} in {per_seed[seed].get("Case")}')
                values.append(value)
            summary[metric + '_mean'] = statistics.fmean(values) if values else None
            summary[metric + '_std'] = statistics.stdev(values) if len(values) > 1 else None
        results.append(summary)
    return results


def _save_seed_summaries(directory, rows):
    means = seed_summaries(rows)
    write_rows(directory / 'mean_std.csv', means, MEAN_FIELDS)
    write_rows(directory / 'mean_std_complete.csv',
               [row for row in means if row['Complete_Expected_Seeds']], MEAN_FIELDS)


def run_group(family, problem, selected, args):
    run_dir = (Path(args.run_dir).resolve() if args.run_dir
               else PACKAGE / family / problem / 'results')
    run_dir.mkdir(parents=True, exist_ok=True)
    lock, child = run_dir / 'run.lock', None
    try:
        with lock.open('x', encoding='utf-8') as handle:
            json.dump(dict(pid=os.getpid(), family=family, problem=problem, started=now()), handle)
    except FileExistsError as exc:
        raise RuntimeError(f'{lock} already exists. Verify that the previous controller AND worker '
                           'have exited before removing a stale lock.') from exc
    try:
        prepare_run(run_dir)
        all_cases = cases(problem=problem, family=family)
        write_csv(run_dir / 'experiment_plan.csv', all_cases)
        write_csv(run_dir / 'selected_plan.csv', selected)
        if args.prepare_only:
            print(f'{family}/{problem}: {len(selected)} selected of {len(all_cases)} cases; '
                  f'inputs and manifest checked, no training started. Plan: {run_dir}', flush=True)
            return
        total = len(all_cases)
        manifest_hash = digest(run_dir / 'manifest.json')
        for position, spec in enumerate(selected, 1):
            directory = run_dir / 'cases' / spec['case']
            directory.mkdir(parents=True, exist_ok=True)
            result_path = directory / 'result.json'
            if result_path.exists():
                if validate_result(read_json(result_path), spec, manifest_hash, result_path):
                    print('SKIP completed:', spec['case'], flush=True)
                    continue
                raise RuntimeError(f'Unexpected unfinished/smoke result.json: {result_path}')
            rows = collect(run_dir, family, problem)
            write_json(run_dir / 'status.json', dict(
                status='running', family=family, problem=problem, current_case=spec['case'],
                current_seed=spec['seed'], selected_position=position, selected_count=len(selected),
                completed=len(rows), total=total, controller_pid=os.getpid(), updated=now()))
            command = [sys.executable, '-u', str(SCRIPT), '--worker', '--case', spec['case'],
                       '--run-dir', str(run_dir), '--device', args.device]
            environment = os.environ.copy()
            environment.update(PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
                               PYTHONDONTWRITEBYTECODE='1', DDE_BACKEND='pytorch', MPLBACKEND='Agg')
            if args.device == 'cpu':
                environment['CUDA_VISIBLE_DEVICES'] = '-1'
            log_path = directory / 'train.log'
            print(f'START {position}/{len(selected)} {spec["case"]}\nLog: {log_path}', flush=True)
            with log_path.open('a', encoding='utf-8') as log:
                child = subprocess.Popen(command, cwd=PACKAGE, env=environment,
                    stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                write_json(directory / 'process.json', dict(pid=child.pid, command=command, started=now()))
                while True:
                    try:
                        code = child.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        path = directory / 'progress.json'
                        if path.is_file():
                            try:
                                progress = read_json(path)
                                print(spec['case'], 'phase=', progress.get('phase'),
                                      'Adam=', progress.get('adam_steps'),
                                      'L-BFGS=', progress.get('lbfgs_iterations'),
                                      'loss=', progress.get('L_total'),
                                      'validation_RMSE=', progress.get('validation_rmse'),
                                      'parameter=', progress.get('inverse_parameter'), flush=True)
                            except (OSError, ValueError):
                                pass
                child = None
            if code != 0:
                raise RuntimeError(f'Worker exited with code {code}; inspect {log_path}')
            if not result_path.is_file() or not validate_result(
                    read_json(result_path), spec, manifest_hash, result_path):
                raise RuntimeError(f'Worker did not produce a completed result: {result_path}')
            rows = collect(run_dir, family, problem)
            _save_seed_summaries(run_dir, rows)
            print(f'FINISHED {spec["case"]}; {len(rows)}/{total} cases complete', flush=True)
        rows = collect(run_dir, family, problem)
        _save_seed_summaries(run_dir, rows)
        write_json(run_dir / 'status.json', dict(
            status='complete' if len(rows) == total else 'selected_subset_complete',
            family=family, problem=problem, completed=len(rows), total=total, finished=now()))
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        write_json(run_dir / 'status.json', dict(
            status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
            family=family, problem=problem, error=repr(exc), updated=now()))
        raise
    finally:
        lock.unlink(missing_ok=True)

# Command-line interface

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu', 'auto'), default=cfg.DEVICE)
    parser.add_argument('--run-dir', default=str(RESULTS))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--case', help='Run one experiment ID from the plan')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--problem', choices=[PROBLEM], default=PROBLEM)
    parser.add_argument('--depth', type=int, choices=[6], default=6)
    parser.add_argument('--sampling', choices=['LHS'], default='LHS')
    parser.add_argument('--configuration', choices=['adaptive_decay'], default='adaptive_decay')
    args = parser.parse_args()
    args.smoke = False
    args.stop_after_adam_check = args.stop_after_lbfgs_check = 0
    if args.worker:
        if args.prepare_only:
            parser.error('Cannot combine worker mode with --prepare-only.')
        worker(args)
        return
    selected = [r for r in cases() if (args.case is None or r['case'] == args.case)
                and (args.seed is None or r.get('seed', cfg.SEED) == args.seed)]
    if not selected:
        parser.error('No matching experiment.')
    print(PROBLEM, FAMILY, len(selected), 'cases', flush=True)
    prepare()
    run_group(FAMILY, PROBLEM, selected, args)


if __name__ == '__main__':
    main()
