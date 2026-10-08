# WUT Vehicle Dynamics Simulation

Vehicle dynamics simulation and performance engineering projects developed in Python.

The repository is intended as a progressive engineering framework for studying vehicle dynamics, numerical simulation, telemetry analysis and model validation.

The first completed project is a nonlinear four-wheel 3DOF vehicle dynamics model.

---

## 3DOF Vehicle Dynamics Model

The 3DOF model describes planar vehicle motion using the state vector:

$$
\mathbf{x}
=
\begin{bmatrix}
u \\
v \\
r
\end{bmatrix}
$$

where:

- $u$ - longitudinal velocity,
- $v$ - lateral velocity,
- $r$ - yaw rate.

The model was developed progressively from a classical bicycle model into a nonlinear four-wheel simulation framework.

---

## Main Features

The current 3DOF model includes:

- longitudinal, lateral and yaw dynamics,
- four-wheel vehicle geometry,
- individual wheel slip angles,
- nonlinear lateral tire forces,
- lateral load transfer,
- per-wheel vertical loads,
- friction-limited tire forces,
- simplified combined longitudinal and lateral force capability,
- braking and traction force inputs,
- aerodynamic drag,
- aerodynamic downforce,
- aerodynamic balance,
- speed sensitivity analysis,
- parameter sensitivity analysis,
- telemetry steering input,
- simulation-to-telemetry comparison framework,
- quantitative validation metrics.

---

## Model Development

The model was developed incrementally:

```text
Linear Bicycle Model
        ↓
Full Planar 3DOF Model
        ↓
Nonlinear Tire Model
        ↓
Four-Wheel Vehicle Model
        ↓
Lateral Load Transfer
        ↓
Combined Tire Forces
        ↓
Aerodynamic Model
        ↓
Validation and Telemetry Interface
```

This development strategy allows each additional level of physical complexity to be verified before extending the model further.

---

## Tire Model

The nonlinear lateral tire force is represented using:

$$
F_y
=
-F_{y,\max}
\tanh
\left(
\frac{C_\alpha \alpha}{F_{y,\max}}
\right)
$$

with:

$$
F_{y,\max}
=
\mu F_z
$$

The model therefore captures:

- approximately linear tire behaviour at small slip angles,
- cornering stiffness effects,
- smooth transition toward tire-force saturation,
- vertical-load-dependent force limits.

---

## Vehicle Parameters

Current baseline parameters:

| Parameter | Symbol | Value |
|---|---:|---:|
| Vehicle mass | $m$ | 280 kg |
| CG to front axle | $a$ | 0.75 m |
| CG to rear axle | $b$ | 0.80 m |
| Wheelbase | $L$ | 1.55 m |
| Yaw moment of inertia | $I_z$ | 120 kg m² |
| Front cornering stiffness | $C_f$ | 40000 N/rad |
| Rear cornering stiffness | $C_r$ | 45000 N/rad |
| Front track width | $t_f$ | 1.20 m |
| Rear track width | $t_r$ | 1.20 m |
| CG height | $h_{CG}$ | 0.30 m |
| Friction coefficient | $\mu$ | 1.60 |

Several parameters, particularly aerodynamic parameters, are currently provisional and are intended primarily for model development and sensitivity studies rather than high-fidelity prediction of a specific vehicle.

---

## Validation

The 3DOF model was evaluated using several complementary methods:

- analytical comparison with the linear bicycle model,
- steady-state validation,
- step steer response,
- ramp steer response,
- sine steer response,
- small-angle linearity checks,
- linear vs nonlinear model comparison,
- large steering-angle manoeuvres,
- combined braking and cornering,
- aerodynamic decomposition,
- parameter sensitivity analysis,
- synthetic telemetry comparison,
- quantitative error metrics.

Validation metrics include:

- Mean Absolute Error (MAE),
- Root Mean Square Error (RMSE),
- Peak Absolute Error,
- Mean Error.

---

## Parameter Sensitivity

The model was used to study the influence of several key vehicle parameters.

### Front Cornering Stiffness

$$
C_f \uparrow
\Rightarrow
\text{greater yaw response}
$$

### Rear Cornering Stiffness

$$
C_r \uparrow
\Rightarrow
\text{greater vehicle stability}
$$

### Yaw Moment of Inertia

$$
I_z \downarrow
\Rightarrow
\text{faster transient yaw response}
$$

### Tire-Road Friction Coefficient

At small slip angles, the response is governed primarily by cornering stiffness.

Closer to tire saturation:

$$
\mu \uparrow
\Rightarrow
F_{y,\max} \uparrow
$$

and the available lateral-force capability increases.

---

## Telemetry Interface

The model can accept externally sampled steering data.

Discrete steering measurements are interpolated into a continuous input:

$$
\delta = \delta(t)
$$

which can then be passed directly to the numerical vehicle model.

This architecture is intended for future comparison with external telemetry datasets.

---

## Current Limitations

The present model does not yet include:

- wheel rotational dynamics,
- longitudinal slip ratio,
- dynamic longitudinal load transfer,
- suspension kinematics,
- suspension compliance,
- roll dynamics,
- pitch dynamics,
- heave dynamics,
- detailed tire load sensitivity,
- camber effects,
- tire thermal behaviour,
- tire relaxation dynamics,
- high-fidelity aerodynamic maps,
- ride-height-dependent aerodynamics.

Combined slip is currently represented using a simplified friction-circle approach.

---

## Repository Roadmap

Planned simulation development:

```text
3DOF v1.0
    ↓
QSS Lap Time Simulator
    ↓
7DOF Vehicle Model
    ↓
14DOF Vehicle Model
```

Future development areas include:

- quasi-steady-state lap time simulation,
- wheel rotational dynamics,
- longitudinal slip modelling,
- braking and drivetrain models,
- true combined-slip tire modelling,
- differential modelling,
- telemetry-based model validation,
- suspension and body dynamics,
- simulation-to-performance-engineering integration.

---

## Tools

The project currently uses:

- Python
- NumPy
- SciPy
- Matplotlib
- Jupyter Notebook

Install the required Python packages using:

```bash
pip install -r requirements.txt
```

---

## Project Status

### 3DOF Vehicle Dynamics Model

**Status: v1.0 complete**

The current version provides a validated foundation for future vehicle dynamics simulation and performance engineering development.
