#!/usr/bin/env python
# coding: utf-8

# # 3DOF Vehicle Dynamics Model
# 
# This notebook develops a planar vehicle dynamics model progressively from a
# classical bicycle model to a nonlinear four-wheel simulation framework.
# 
# The final model includes:
# 
# - longitudinal, lateral and yaw dynamics,
# - four-wheel geometry,
# - nonlinear tire forces,
# - lateral load transfer,
# - combined tire-force limits,
# - braking and traction inputs,
# - aerodynamic drag and downforce,
# - parameter sensitivity analysis,
# - telemetry input preparation,
# - simulation validation.
# 
# The model is intended as an educational and engineering development platform
# for future higher-order vehicle dynamics models.
# 
# ## Final Model Parameters
# 
# | Parameter | Symbol | Value |
# |---|---:|---:|
# | Vehicle mass | $m$ | 280 kg |
# | CG to front axle | $a$ | 0.75 m |
# | CG to rear axle | $b$ | 0.80 m |
# | Wheelbase | $L$ | 1.55 m |
# | Yaw inertia | $I_z$ | 120 kg m² |
# | Front cornering stiffness | $C_f$ | 40000 N/rad |
# | Rear cornering stiffness | $C_r$ | 45000 N/rad |
# | Front track width | $t_f$ | 1.20 m |
# | Rear track width | $t_r$ | 1.20 m |
# | CG height | $h_{CG}$ | 0.30 m |
# | Friction coefficient | $\mu$ | 1.60 |
# 
# Aerodynamic parameters used in the current model are provisional and are
# intended for sensitivity studies rather than high-fidelity vehicle prediction.

# ## 1. Vehicle Parameters
# 
# Initial parameters of the Formula Student vehicle.

# In[1]:


import numpy as np

# ==========================================
# 1. VEHICLE PARAMETERS
# ==========================================

m = 280.0       # Vehicle mass with driver [kg]
L = 1.55        # Wheelbase [m]

a = 0.75        # Distance from front axle to CG [m]
b = L - a       # Distance from CG to rear axle [m]

Iz = 120.0      # Yaw moment of inertia [kg*m^2]

# Initial conditions
V = 15.0        # Longitudinal velocity [m/s]

vy_0 = 0.0      # Initial lateral velocity [m/s]
r_0 = 0.0       # Initial yaw rate [rad/s]

# Tire parameters
Cf = 40000.0    # Front axle cornering stiffness [N/rad]
Cr = 45000.0    # Rear axle cornering stiffness [N/rad]

print("Vehicle parameters loaded successfully.")


# 

# ## 2. Tire Slip Angles
# ### Front Axle
# 
# $$
# \alpha_f = \arctan\left(\frac{v_y+ar}{V}\right)-\delta
# $$
# 
# ### Rear Axle
# 
# $$
# \alpha_r = \arctan\left(\frac{v_y-br}{V}\right)
# $$

# In[2]:


# ==========================================
# 2. TIRE SLIP ANGLES
# ==========================================

def calculate_slip_angles(vy, r, delta):

    # Front axle slip angle
    alpha_f = np.arctan2(vy + a * r, V) - delta

    # Rear axle slip angle
    alpha_r = np.arctan2(vy - b * r, V)

    return alpha_f, alpha_r


# ## 3. Tire Lateral Forces
# 
# Linear tire model:
# 
# $$
# F_{yf}=-C_f\alpha_f
# $$
# 
# $$
# F_{yr}=-C_r\alpha_r
# $$
# 
# The cornering stiffness parameters represent the
# combined stiffness of the front and rear axles.

# In[3]:


# ==========================================
# 3. TIRE LATERAL FORCES
# ==========================================

def calculate_tire_forces(alpha_f, alpha_r):

    # Front axle lateral force
    Fyf = -Cf * alpha_f

    # Rear axle lateral force
    Fyr = -Cr * alpha_r

    return Fyf, Fyr


# 

# ## 4. Equations of Motion
# 
# ### Lateral Dynamics
# 
# $$
# m(\dot v_y+Vr)=F_{yf}+F_{yr}
# $$
# 
# $$
# \dot v_y=\frac{F_{yf}+F_{yr}}{m}-Vr
# $$
# 
# ### Yaw Dynamics
# 
# $$
# I_z\dot r=aF_{yf}-bF_{yr}
# $$
# 
# $$
# \dot r=\frac{aF_{yf}-bF_{yr}}{I_z}
# $$

# In[4]:


# ==========================================
# 4. EQUATIONS OF MOTION
# ==========================================

def calculate_vehicle_dynamics(Fyf, Fyr, vy, r):

    # Lateral acceleration at CG
    ay = (Fyf + Fyr) / m

    # Lateral velocity derivative
    vy_dot = ay - V * r

    # Yaw acceleration
    r_dot = (a * Fyf - b * Fyr) / Iz

    return ay, vy_dot, r_dot


# ## 5. Initial Vehicle Response
# 
# Initial response to a 5-degree front-wheel steering input.

# In[5]:


# ==========================================
# 5. INITIAL VEHICLE RESPONSE
# ==========================================

# Steering input
delta = np.radians(0.5)

# Calculate slip angles
alpha_f, alpha_r = calculate_slip_angles(
    vy_0, r_0, delta
)

# Calculate lateral tire forces
Fyf, Fyr = calculate_tire_forces(
    alpha_f, alpha_r
)

# Calculate vehicle dynamics
ay, vy_dot, r_dot = calculate_vehicle_dynamics(
    Fyf, Fyr, vy_0, r_0
)

# Display results
print("==================================")
print("INITIAL VEHICLE RESPONSE")
print("==================================")

print("\nSLIP ANGLES")
print(f"Front axle: {np.degrees(alpha_f):.2f} deg")
print(f"Rear axle: {np.degrees(alpha_r):.2f} deg")

print("\nTIRE FORCES")
print(f"Front axle: {Fyf:.2f} N")
print(f"Rear axle: {Fyr:.2f} N")

print("\nVEHICLE DYNAMICS")
print(f"Lateral acceleration: {ay:.3f} m/s^2")
print(f"Lateral acceleration: {ay / 9.81:.3f} g")
print(f"Lateral velocity derivative: {vy_dot:.3f} m/s^2")
print(f"Yaw acceleration: {np.degrees(r_dot):.2f} deg/s^2")


# ## 6. Step Steer Response
# 
# The vehicle is initially travelling in a straight line
# at a constant longitudinal velocity.
# 
# At t = 1 s, a step steering input of 0.5 degrees
# is applied to the front wheels.
# 
# The simulation calculates the transient response
# of the vehicle using the equations of motion.
# 
# ### State Vector
# 
# $$
# \mathbf{x}(t)=
# \begin{bmatrix}
# v_y(t)\\
# r(t)
# \end{bmatrix}
# $$
# 
# ### Equations of Motion
# 
# $$
# \dot v_y=\frac{F_{yf}+F_{yr}}{m}-Vr
# $$
# 
# $$
# \dot r=\frac{aF_{yf}-bF_{yr}}{I_z}
# $$

# 

# In[6]:


# 6. STEP STEER INPUT

# Simulation parameters

t_start = 0.0
t_end = 5.0

t_steer = 1.0

delta_step = np.radians(0.5) # Steering angle [rad]

def steering_input(t):

    if t < t_steer:
        delta = 0.0

    else:
        delta = delta_step

    return delta


# 
# ## 7. Vehicle Dynamics ODE
# 
# ### Objective
# 
# The objective of this section is to define the system of ordinary differential equations (ODEs) describing the lateral and yaw dynamics of the vehicle.
# 
# At this stage, the vehicle is represented by a simplified bicycle model with a constant longitudinal velocity.
# 
# ### State Vector
# 
# The dynamic state vector is defined as:
# 
# $$
# \mathbf{x}(t)=
# \begin{bmatrix}
# v_y(t)\\
# r(t)
# \end{bmatrix}
# $$
# 
# where:
# 
# - $v_y$ — lateral velocity at the vehicle centre of gravity [m/s].
# - $r$ — yaw rate [rad/s].
# 
# The longitudinal velocity $V$ is assumed to be constant.
# 
# ### Equations of Motion
# 
# The lateral equation of motion is:
# 
# $$
# m(\dot{v}_y+Vr)=F_{yf}+F_{yr}
# $$
# 
# Rearranging:
# 
# $$
# \boxed{
# \dot{v}_y=\frac{F_{yf}+F_{yr}}{m}-Vr
# }
# $$
# 
# The yaw equation of motion is:
# 
# $$
# I_z\dot{r}=aF_{yf}-bF_{yr}
# $$
# 
# Rearranging:
# 
# $$
# \boxed{
# \dot{r}=\frac{aF_{yf}-bF_{yr}}{I_z}
# }
# $$
# 
# ### State-Space Representation
# 
# The system can be expressed in the general form:
# 
# $$
# \boxed{
# \dot{\mathbf{x}}=f(t,\mathbf{x})
# }
# $$
# 
# For the current vehicle model:
# 
# $$
# \frac{d}{dt}
# \begin{bmatrix}
# v_y\\
# r
# \end{bmatrix}
# =
# \begin{bmatrix}
# \frac{F_{yf}+F_{yr}}{m}-Vr\\
# \frac{aF_{yf}-bF_{yr}}{I_z}
# \end{bmatrix}
# $$
# 
# The tire forces depend on the current vehicle state and the steering input:
# 
# $$
# F_{yf}=f(\alpha_f)
# $$
# 
# $$
# F_{yr}=f(\alpha_r)
# $$
# 
# The tire slip angles are calculated from the current lateral velocity, yaw rate and steering angle.
# 
# ### Python Implementation
# 
# The function `vehicle_ode(t, state)` receives the current simulation time and vehicle state.
# 
# It performs the following calculations:
# 
# 1. Extracts lateral velocity and yaw rate from the state vector.
# 2. Determines the current steering input.
# 3. Calculates the front and rear tire slip angles.
# 4. Calculates the lateral tire forces.
# 5. Evaluates the lateral and yaw equations of motion.
# 6. Returns the state derivatives.
# 
# The function returns:
# 
# $$
# \boxed{
# \dot{\mathbf{x}}=
# \begin{bmatrix}
# \dot{v}_y\\
# \dot{r}
# \end{bmatrix}
# }
# $$
# 
# These derivatives are subsequently used by the numerical solver to calculate the vehicle response over time.

# In[7]:


# 7. VEHICLE DYNAMICS ODE

def vehicle_ode(t, state):

    # Current vehicle state
    vy, r = state

    # Current steering input
    delta = steering_input(t)

    # Calculate tire slip angles
    alpha_f, alpha_r = calculate_slip_angles(vy, r, delta)

    # Calculate lateral tire forces
    Fyf, Fyr = calculate_tire_forces(alpha_f, alpha_r)

    # Calculate vehicle dynamics
    ay, vy_dot, r_dot = calculate_vehicle_dynamics(Fyf, Fyr, vy, r)

    # Return state derivatives
    return [vy_dot, r_dot]



# 
# ## 8. Numerical Simulation
# 
# ### Objective
# 
# The objective of this section is to numerically integrate the equations of motion and calculate the transient response of the vehicle to a step steering input.
# 
# The initial vehicle state is defined as:
# 
# $$
# \mathbf{x}_0=
# \begin{bmatrix}
# v_y(0)\\
# r(0)
# \end{bmatrix}
# =
# \begin{bmatrix}
# 0\\
# 0
# \end{bmatrix}
# $$
# 
# The vehicle initially travels in a straight line with a constant longitudinal velocity.
# 
# ### Numerical Integration
# 
# The vehicle dynamics model is expressed as:
# 
# $$
# \dot{\mathbf{x}}=f(t,\mathbf{x})
# $$
# 
# The solution is calculated using the `solve_ivp()` function from the SciPy library.
# 
# The default integration method is RK45, an adaptive Runge-Kutta method.
# 
# The solver repeatedly evaluates the state derivatives and uses them to calculate the evolution of the vehicle state over time.
# 
# For comparison, a simple forward Euler integration step can be written as:
# 
# $$
# \mathbf{x}_{k+1}
# \approx
# \mathbf{x}_k+
# \dot{\mathbf{x}}_k\Delta t
# $$
# 
# The RK45 method uses multiple derivative evaluations within each integration step and adjusts the step size according to numerical error estimates.
# 
# ### Simulation Time
# 
# The simulation covers the following time interval:
# 
# $$
# t\in[0,5]\ \mathrm{s}
# $$
# 
# The steering input is applied at:
# 
# $$
# t_{\mathrm{steer}}=1\ \mathrm{s}
# $$
# 
# The steering angle is defined as:
# 
# $$
# \delta(t)=
# \begin{cases}
# 0, & t<1\ \mathrm{s}\\
# 0.5^\circ, & t\geq1\ \mathrm{s}
# \end{cases}
# $$
# 
# The steering angle represents the front wheel steering angle rather than the steering wheel rotation angle.
# 
# ### Integration Intervals
# 
# The numerical integration is divided into two intervals:
# 
# **Interval 1: Straight-line driving**
# 
# $$
# t\in[0,1]\ \mathrm{s}
# $$
# 
# The vehicle travels without steering input.
# 
# **Interval 2: Step steer response**
# 
# $$
# t\in[1,5]\ \mathrm{s}
# $$
# 
# A constant steering angle of 0.5 degrees is applied.
# 
# The final state of the first interval is used as the initial state of the second interval:
# 
# $$
# \mathbf{x}_{0,2}
# =
# \mathbf{x}_1(t_{\mathrm{steer}})
# $$
# 
# This ensures continuity of the vehicle state at the steering input transition.
# 
# The integration is split at the steering discontinuity to avoid requiring the adaptive solver to locate the discontinuity internally.
# 
# ### Numerical Settings
# 
# The simulation uses the following settings:
# 
# | Parameter | Value |
# |---|---|
# | Output sampling interval | 0.01 s |
# | Output sampling frequency | 100 Hz |
# | Maximum integration step | 0.01 s |
# | Relative tolerance | 1e-8 |
# | Absolute tolerance | 1e-10 |
# 
# The output sampling interval determines the spacing between stored simulation results.
# 
# The maximum integration step limits the internal step size of the numerical solver.
# 
# The solver may use smaller integration steps to satisfy the specified error tolerances.
# 
# ### Solver Output
# 
# The solver returns the simulation time and vehicle state history.
# 
# The state history is stored in a two-dimensional array:
# 
# $$
# \mathbf{Y}=
# \begin{bmatrix}
# v_y(t_0)&v_y(t_1)&\cdots&v_y(t_n)\\
# r(t_0)&r(t_1)&\cdots&r(t_n)
# \end{bmatrix}
# $$
# 
# The first row contains lateral velocity.
# 
# The second row contains yaw rate.
# 
# Results from both integration intervals are combined into continuous time histories:
# 
# $$
# t,\qquad v_y(t),\qquad r(t)
# $$
# 
# The duplicate time sample at the interval boundary is removed during this operation.

# In[8]:


# 8. NUMERICAL SIMULATION

from scipy.integrate import solve_ivp

# Initial state
initial_state = [vy_0, r_0]

# Time points for simulation results
dt = 0.01

# Split sumulation at the steering discontinuity. This ensures that the solver starts a new integration exactly when the steering input changes.

t_before = np.linspace(t_start, t_steer, 101)

t_after = np.linspace(t_steer, t_end, 401)

# First integration: straight-line driving

sol_before = solve_ivp(vehicle_ode, (t_start, t_steer), initial_state, t_eval=t_before, max_step=dt, rtol=1e-8, atol=1e-10)

if not sol_before.success:
    raise RuntimeError(sol_before.message)

# Second integration: steering input applied

sol_after = solve_ivp(vehicle_ode, (t_steer, t_end), sol_before.y[:, -1], t_eval=t_after, max_step=dt, rtol=1e-8, atol=1e-10)

if not sol_after.success:
    raise RuntimeError(sol_after.message)

# Combine results without duplicating t = 1s

t = np.concatenate((sol_before.t[:-1], sol_after.t))

vy = np.concatenate((sol_before.y[0, :-1], sol_after.y[0]))

r = np.concatenate((sol_before.y[1, :-1], sol_after.y[1]))

print("Simulation completed successfully.")


# 
# ## 9. Simulation Outputs
# 
# ### Objective
# 
# The objective of this section is to calculate additional vehicle dynamics quantities from the numerical solution.
# 
# The numerical solver provides the time histories of lateral velocity and yaw rate:
# 
# $$
# v_y(t),\qquad r(t)
# $$
# 
# These results are used to calculate steering angle, CG sideslip, tire slip angles, lateral tire forces and lateral acceleration.
# 
# ### Steering Input History
# 
# The steering angle is evaluated at every recorded simulation time:
# 
# $$
# \delta_i=\delta(t_i)
# $$
# 
# The resulting array contains the steering input history corresponding to the numerical solution.
# 
# ### CG Sideslip Angle
# 
# The vehicle sideslip angle is defined as the angle between the longitudinal axis of the vehicle and the velocity vector of its centre of gravity.
# 
# $$
# \boxed{
# \beta=\arctan\left(\frac{v_y}{V}\right)
# }
# $$
# 
# The angle is calculated using `np.arctan2(vy, V)`.
# 
# The `arctan2()` function accounts for the signs of both velocity components and returns the direction of the velocity vector.
# 
# ### Tire Slip Angles
# 
# Using the AVD sign convention, the front and rear axle slip angles are calculated as:
# 
# $$
# \alpha_f=
# \arctan\left(\frac{v_y+ar}{V}\right)-\delta
# $$
# 
# $$
# \alpha_r=
# \arctan\left(\frac{v_y-br}{V}\right)
# $$
# 
# The slip angles are calculated for every simulation time sample.
# 
# ### Tire Lateral Forces
# 
# The current model uses a linear tire force characteristic:
# 
# $$
# F_{yf}=-C_f\alpha_f
# $$
# 
# $$
# F_{yr}=-C_r\alpha_r
# $$
# 
# The parameters $C_f$ and $C_r$ represent the equivalent cornering stiffness of the front and rear axles.
# 
# The negative signs follow the adopted AVD slip angle convention.
# 
# ### Lateral Acceleration
# 
# The lateral acceleration at the vehicle centre of gravity is calculated using Newton's second law:
# 
# $$
# \boxed{
# a_y=\frac{F_{yf}+F_{yr}}{m}
# }
# $$
# 
# An equivalent expression follows from the lateral equation of motion:
# 
# $$
# \boxed{
# a_y=\dot{v}_y+Vr
# }
# $$
# 
# Both expressions must be consistent for the calculated vehicle state.
# 
# In steady-state cornering:
# 
# $$
# \dot{v}_y=0
# $$
# 
# Therefore:
# 
# $$
# \boxed{
# a_y=Vr
# }
# $$
# 
# This relationship is used to verify the steady-state solution of the vehicle model.
# 
# ### Engineering Units
# 
# The numerical calculations are performed using SI units.
# 
# For result presentation, selected quantities are converted to engineering units:
# 
# **Yaw rate:**
# 
# $$
# r_{\mathrm{deg/s}}=r_{\mathrm{rad/s}}\frac{180}{\pi}
# $$
# 
# **CG sideslip:**
# 
# $$
# \beta_{\mathrm{deg}}=\beta_{\mathrm{rad}}\frac{180}{\pi}
# $$
# 
# **Lateral acceleration:**
# 
# $$
# a_{y,g}=\frac{a_y}{9.81}
# $$
# 
# ### Output Data
# 
# The following time histories are available for subsequent vehicle dynamics analysis:
# 
# | Variable | Description | Unit |
# |---|---|---|
# | t | Simulation time | s |
# | delta | Front wheel steering angle | rad |
# | vy | Lateral velocity at CG | m/s |
# | r | Yaw rate | rad/s |
# | beta | CG sideslip angle | rad |
# | alpha_f | Front axle slip angle | rad |
# | alpha_r | Rear axle slip angle | rad |
# | Fyf | Front axle lateral force | N |
# | Fyr | Rear axle lateral force | N |
# | ay | Lateral acceleration at CG | m/s² |
# 
# These outputs are subsequently used to generate the Step Steer Response plots and evaluate the transient and steady-state behaviour of the vehicle.

# In[9]:


# 9. SIMULATION OUTPUTS

# Steering input history
delta = np.array([steering_input(ti) for ti in t])

# Vehicle sideslip
beta = np.arctan2(vy, V)

# Tire slip angles
alpha_f, alpha_r = calculate_slip_angles(vy, r, delta)

# Tire lateral forces
Fyf, Fyr = calculate_tire_forces(alpha_f, alpha_r)

# Lateral acceleration
ay = (Fyf + Fyr) / m

# Convert seleted outputs to engineering units
yaw_rate_deg = np.degrees(r)

beta_deg = np.degrees(beta)

ay_g = ay / 9.81

import matplotlib.pyplot as plt

# Steering input

plt.figure(figsize=(10,4))

plt.plot(t, np.degrees(delta))

plt.xlabel("Time [s]")
plt.ylabel("Steering Angle [deg]")
plt.title("Step Steer Input")

plt.grid(True)
plt.show()

# Yaw rate response

plt.figure(figsize=(10,4))

plt.plot(t, yaw_rate_deg)

plt.xlabel("Time [s]")
plt.ylabel("Yaw Rate [deg/s]")
plt.title("Yaw Rate Response")

plt.grid(True)
plt.show()

# CG sideslip response
plt.figure(figsize=(10,4))

plt.plot(t, beta_deg)

plt.xlabel("Time [s]")
plt.ylabel("CG Sideslip [deg]")
plt.title("CG Sideslip Response")

plt.grid(True)
plt.show()

# Lateral acceleration response

plt.figure(figsize=(10,4))

plt.plot(t, ay_g)

plt.xlabel("Time [s]")
plt.ylabel("Lateral Acceleration [g]")
plt.title("Lateral Acceleration Response")

plt.grid(True)
plt.show()


# 
# ## 10. Steady-State Validation
# 
# Verification of the numerical solution using
# the lateral and yaw equations of motion.
# 
# In steady-state cornering:
# 
# $$
# \dot v_y = 0
# $$
# 
# $$
# \dot r = 0
# $$
# 
# Therefore:
# 
# $$
# a_y = Vr
# $$
# 
# and:
# 
# $$
# aF_{yf} - bF_{yr} = 0
# $$

# 

# In[10]:


# ==========================================
# 10. STEADY-STATE VALIDATION
# ==========================================

# Final simulation state
vy_final = vy[-1]
r_final = r[-1]

# Final steering angle
delta_final = delta[-1]

# Recalculate slip angles
alpha_f_final, alpha_r_final = calculate_slip_angles(
    vy_final, r_final, delta_final
)

# Recalculate lateral tire forces
Fyf_final, Fyr_final = calculate_tire_forces(
    alpha_f_final, alpha_r_final
)

# Calculate final vehicle dynamics
ay_final, vy_dot_final, r_dot_final = calculate_vehicle_dynamics(
    Fyf_final, Fyr_final, vy_final, r_final
)

# Expected lateral acceleration in steady state
ay_expected = V * r_final

# Yaw moment equilibrium
yaw_moment = a * Fyf_final - b * Fyr_final

# Display results
print("==================================")
print("STEADY-STATE VALIDATION")
print("==================================")

print(f"Final Vy: {vy_final:.6f} m/s")
print(f"Final yaw rate: {np.degrees(r_final):.6f} deg/s")

print("\nLATERAL DYNAMICS")
print(f"Calculated Ay: {ay_final / 9.81:.6f} g")
print(f"Expected Ay (V*r): {ay_expected / 9.81:.6f} g")
print(f"Final Vy derivative: {vy_dot_final:.6f} m/s^2")

print("\nYAW DYNAMICS")
print(f"Final yaw acceleration: {np.degrees(r_dot_final):.6f} deg/s^2")
print(f"Final yaw moment: {yaw_moment:.6f} Nm")


# 
# ## 11. Step Steer — Quantitative Response Analysis
# 
# ### 11.1. Steady-State Yaw Rate and Yaw Rate Gain
# 
# The steady-state yaw rate is determined from the final portion of the simulated response. To reduce the influence of numerical fluctuations, the steady-state value is estimated as the mean yaw rate over the last 0.5 s of the simulation.
# 
# The yaw rate gain is defined as:
# 
# $$
# G_r = \frac{r_{ss}}{\delta}
# $$
# 
# where:
# 
# - $G_r$ — steady-state yaw rate gain $[\mathrm{s}^{-1}]$,
# - $r_{ss}$ — steady-state yaw rate $[\mathrm{rad/s}]$,
# - $\delta$ — front-wheel steering angle $[\mathrm{rad}]$.
# 
# The gain is calculated for the operating point at $V = 15\ \mathrm{m/s}$.
# 
# For the current linear tire model, this ratio also represents the local steady-state gain with respect to steering angle.
# 
# ### 11.2. Rise Time
# 
# Rise time describes how quickly the vehicle's yaw rate responds to a step steering input.
# 
# For this analysis, rise time is defined as the time required for yaw rate to increase from 10% to 90% of the change between its initial and steady-state values:
# 
# $$
# r_{10} = r_0 + 0.1(r_{ss}-r_0)
# $$
# 
# $$
# r_{90} = r_0 + 0.9(r_{ss}-r_0)
# $$
# 
# $$
# t_r = t_{90} - t_{10}
# $$
# 
# where:
# 
# - $r_0$ — yaw rate immediately before the steering input,
# - $r_{ss}$ — steady-state yaw rate,
# - $t_{10}$ — first crossing of the 10% threshold after the steering input,
# - $t_{90}$ — first crossing of the 90% threshold after the steering input,
# - $t_r$ — yaw rate rise time.
# 
# Linear interpolation between adjacent simulation samples is used to estimate the threshold-crossing times.
# 
# Rise time characterizes the transient response and is distinct from steady-state yaw rate gain.
# 
# ### 11.3. Yaw Rate Overshoot
# 
# Overshoot quantifies how far the transient yaw rate response exceeds its steady-state value following a step steering input.
# 
# For a response from an initial value $r_0$ to a steady-state value $r_{ss}$, the percentage overshoot is defined as:
# 
# $$
# M_p =
# \max\left(
# 0,\,
# \frac{r_{\mathrm{peak}}-r_{ss}}{r_{ss}-r_0}
# \right)\cdot100\%
# $$
# 
# For a positive response, $r_{\mathrm{peak}}$ is the maximum yaw rate after the steering step. For a negative response, the corresponding peak is the minimum yaw rate.
# 
# The peak time is measured relative to the instant at which the steering step is applied.
# 
# Overshoot characterizes the transient response and does not, by itself, determine vehicle stability or handling performance.
# 
# ### 11.4. Yaw Rate Settling Time
# 
# Settling time describes how long the transient response takes to enter and remain within a specified tolerance band around the steady-state value.
# 
# For this analysis, a ±2% tolerance band is used:
# 
# $$
# r_{\mathrm{lower}} =
# r_{ss} - 0.02|r_{ss}-r_0|
# $$
# 
# $$
# r_{\mathrm{upper}} =
# r_{ss} + 0.02|r_{ss}-r_0|
# $$
# 
# The settling time is defined as the time elapsed from the steering step until the response enters this band and does not leave it again.
# 
# Unlike rise time, settling time accounts for the complete transient response, including overshoot and oscillation.
# 
# ### 11.5. Steady-State Verification
# 
# The steady-state yaw rate used in the previous calculations should only be considered valid if the vehicle response has effectively stopped changing.
# 
# For steady-state cornering:
# 
# $$
# \dot v_y \approx 0
# $$
# 
# $$
# \dot r \approx 0
# $$
# 
# Additionally, the variation of yaw rate over the final portion of the simulation should be very small.
# 
# This verification ensures that the estimated steady-state response is not taken from an unfinished transient.
# 
# ### 11.6. Step Steer Response Summary
# 
# The following plot summarizes the main yaw-rate response metrics obtained from the step-steer simulation:
# 
# - steady-state yaw rate $r_{ss}$,
# - 10% and 90% rise-time thresholds,
# - ±2% settling band,
# - peak yaw rate,
# - $t_{10}$ and $t_{90}$,
# - settling time.
# 
# This visualization provides a compact overview of both the steady-state and transient response of the current vehicle model.

# In[11]:


# 11.1 STEADY-STATE YAW RATE AND YAW RATE GAIN

# Time interval used to estimate steady-state response
steady_state_window = 0.5 #[s]

# Select the final 0.5s of the simulation
steady_state_mask = t >= (t[-1] - steady_state_window)

# Mean yaw rate over the selected interval
r_ss = np.mean(r[steady_state_mask]) # [rad/s]

# Steering angle applied during the step
delta_step = np.deg2rad(0.5) # [rad]

# Steady-state yaw rate gain
yaw_rate_gain = r_ss / delta_step # [1/s]

# Convert yaw rate to degrees per second for presentation
r_ss_deg = np.rad2deg(r_ss)

print("STEP STEER - STEADY-STATE RESPONSE")
print("----------------------------------")
print(f"Vehicle speed:         {V:.2f} m/s")
print(f"Steering angle:        {np.rad2deg(delta_step):.3f} deg")
print(f"Steady-state yaw rate: {r_ss:.6f} rad/s")
print(f"Steady-state yaw rate: {r_ss_deg:.4f} deg/s")
print(f"Yaw rate gain:         {yaw_rate_gain:.4f} 1/s")
print(f"")

# 11.2 YAW RATE RISE TIME (10-90%)

# Time at which the steering step is applied
t_step = 1.0 # [s]

# Initial yaw rate immediately before the step
r_0 = 0.0 # [rad/s], initial condition of the current simulation

# Thresholds corresponding to 10% and 90% of the response
r_10 = r_0 + 0.10 * (r_ss - r_0)
r_90 = r_0 + 0.90 * (r_ss - r_0)

# Select the response starting at the steering step
mask_after_step = t >= t_step

t_response = t[mask_after_step]
r_response = r[mask_after_step]

def first_crossing_time(t_data, y_data, threshold, direction):
    """
    Find the first crossing of a threshold.

    Linear interpolation is used between the two samples
    surrounding the crossing.

    direction:
        +1 -> increasing response
        -1 -> decreasing response
    """

    # Transform the signal so that the crossing is always upward
    y = direction * (y_data - threshold)

    # Find the first sample at or beyond the threshold
    crossing_indices = np.where(y >= 0.0)[0]

    if len(crossing_indices) == 0:
        raise ValueError("The response does not reach the specified threshold.")

    i = crossing_indices[0]

    # Threshold already reached at the beginning of the interval
    if i == 0:
        return t_data[0]

    # Two samples surrounding the threshold crossing
    t1 = t_data[i - 1]
    t2 = t_data[i]

    y1 = y_data[i - 1]
    y2 = y_data[i]

    # Linear interpolation
    crossing_time = t1 + (threshold - y1) * (t2 - t1) / (y2 - y1)

    return crossing_time

# Determine whether the final response is positive or negative
response_direction = np.sign(r_ss - r_0)

if response_direction == 0:
    raise ValueError("No yaw rate response detected")

# Calculate threshold-crossing times
t_10 = first_crossing_time(t_response, r_response, r_10, response_direction)

t_90 = first_crossing_time(t_response, r_response, r_90, response_direction)

# Calculate rise time
rise_time = t_90 - t_10

print("STEP STEER - YAW RATE RISE TIME")
print("-------------------------------")
print(f"Steering step time: {t_step:.3f} s")
print(f"Initial yaw rate:   {r_0:.6f} rad/s")
print(f"Steady-state value:   {r_ss:.6f} rad/s")
print(f"10% threshold: {r_10:.6f} rad/s")
print(f"90% threshold: {r_90:.6f} rad/s")
print(f"t_10:               {t_10:.4f} s")
print(f"t_90:               {t_90:.4f} s")
print(f"Rise time:          {rise_time:.4f} s")
print(f"")

# 11.3 YAW RATE OVERSHOOT

# Find the response peak in the direction of the steering input
if response_direction > 0:
    peak_index = np.argmax(r_response)
else:
    peak_index = np.argmin(r_response)

# Peak yaw rate and its absolute time
r_peak = r_response[peak_index] # [rad/s]
t_peak = t_response[peak_index] # [s]

# Time between steering step and response peak
peak_time = t_peak - t_step # [s]

# Calculate percentage overshoot
overshoot = ((r_peak - r_ss)/(r_ss - r_0)) * 100.00

overshoot = max(0.0, overshoot)

# Convert yaw rate values to degrees per second
r_peak_deg = np.rad2deg(r_peak)
r_ss_deg = np.rad2deg(r_ss)

# Display
print("STEP STEER - YAW RATE OVERSHOOT")
print("----------------------------------")
print(f"Steady-state yaw rate: {r_ss_deg:.4f} deg/s")
print(f"Peak yaw rate: {r_peak_deg:.4f} deg/s")
print(f"Peak time: {t_peak:4f} s")
print(f"Time from step to peak: {peak_time:.4f} s")
print(f"Overshoot: {overshoot:.2f} %")
print(f"")

# 11.4 YAW RATE SETTLING TIME

# Settling band as a fraction of the total response change
settling_tolerance = 0.02   # 2%

# Total yaw rate response magnitude
response_amplitude = abs(r_ss - r_0)

# Settling band limits
r_lower = r_ss - settling_tolerance * response_amplitude
r_upper = r_ss + settling_tolerance * response_amplitude

# Check which sample lie inside the settling band
inside_band = (
    (r_response >= r_lower) &
    (r_response <= r_upper)
)

settling_index = None

# Find the first sample after which all remaining samples stay inside the band
for i in range(len(r_response)):
    if np.all(inside_band[i:]):
        settling_index = i
        break

if settling_index is None:
    raise ValueError("The response does not settle within the simulation time.")

# Absolute settling time
t_settle = t_response[settling_index]

# Settling time measured from stering step
settling_time = t_settle - t_step

# Convert tolerance limits to deg/s for presentation
r_lower_deg = np.rad2deg(r_lower)
r_upper_deg = np.rad2deg(r_upper)

print("STEP STEER - YAW RATE SETTLING TIME")
print("----------------------------------")
print(f"Settling tolerance:  ±{settling_tolerance * 100:.1f} %")
print(f"Lower limit:         {r_lower_deg:.4f} deg/s")
print(f"Upper limit:         {r_upper_deg:.4f} deg/s")
print(f"Settling time:       {settling_time:.4f} s")
print(f"Absolute time:       {t_settle:.4f} s")
print(f"")

# 11.5 STEADY-STATE VERIFICATION

# Final vehicle state
vy_final = vy[-1]
r_final = r[-1]

# Evaluate state derivatives a final simulation time
state_final = [vy_final, r_final]

derivatives_final = vehicle_ode(t[-1], state_final)

vy_dot_final = derivatives_final[0]
r_dot_final = derivatives_final[1]

# Yaw rate variation over steady-state window
r_ss_window = r[steady_state_mask]

r_ss_range = np.max(r_ss_window) - np.min(r_ss_window)

# Convert selected values for presentation
r_dot_final_deg = np.rad2deg(r_dot_final)
r_ss_range_deg = np.rad2deg(r_ss_range)

print("STEP STEER - STEADY-STATE VERIFICATION")
print("---------------------------------------")
print(f"Final lateral velocity: {vy_final:.6f} m/s")
print(f"Final yaw rate:         {np.rad2deg(r_final):.4f} deg/s")
print(f"Final vy_dot:           {vy_dot_final:.8f} m/s^2")
print(f"Final yaw acceleration: {r_dot_final_deg:.8f} deg/s^2")
print(f"Yaw rate range in final 0.5 s: {r_ss_range_deg:.8f} deg/s")
print(f"")

# 11.6 STEP STEER RESPONSE SUMMARY PLOT

# Convert yaw rate signals to deg/s for presentation
r_deg = np.rad2deg(r)
r_ss_deg = np.rad2deg(r_ss)
r_10_deg = np.rad2deg(r_10)
r_90_deg = np.rad2deg(r_90)
r_lower_deg = np.rad2deg(r_lower)
r_upper_deg = np.rad2deg(r_upper)
r_peak_deg = np.rad2deg(r_peak)

plt.figure(figsize=(10, 6))

# Main yaw rate response
plt.plot(t, r_deg, label="Yaw rate response")

# Steering step time
plt.axvline(t_step, linestyle="--", label="Steering step")

# Steady-state yaw rate
plt.axhline(r_ss_deg, linestyle="--", label="Steady-state yaw rate")

# 10% and 90% thresholds
plt.axhline(r_10_deg, linestyle=":", label="10% threshold")
plt.axhline(r_90_deg, linestyle=":", label="90% threshold")
plt.fill_between(t, r_lower_deg, r_upper_deg, alpha=0.2, label="±2% settling band")

# Mark t10
plt.scatter(t_10, r_10_deg, zorder=5)
plt.annotate(f"t10 = {t_10 - t_step:.4f} s", xy=(t_10, r_10_deg), xytext=(t_10 + 0.15, r_10_deg + 0.2), arrowprops=dict(arrowstyle="->"))

# Mark t90
plt.scatter(t_90, r_90_deg, zorder=5)
plt.annotate(f"t90 = {t_90 - t_step:.4f} s", xy=(t_90, r_90_deg), xytext=(t_90 + 0.15, r_90_deg - 0.5), arrowprops=dict(arrowstyle="->"))

# Mark peak
plt.scatter(t_peak, r_peak_deg, zorder=5)
plt.annotate(f"Peak = {r_peak_deg:.4f} deg/s", xy=(t_peak, r_peak_deg), xytext=(t_peak + 0.25, r_peak_deg + 0.25), arrowprops=dict(arrowstyle="->"))

# Mark settling time
plt.axvline(t_settle, linestyle='-.', label=f"Settling time = {settling_time:.4f} s")

# Plot labels
plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Step Steer - Yaw Rate Response Summary")

plt.grid(True)
plt.legend()
plt.tight_layout()
plt.xlim(0.95, 1.40)
plt.show()

print("STEP STEER - SUMMARY")
print("--------------------")
print(f"Yaw Rate Gain:   {yaw_rate_gain:.4f} 1/s")
print(f"Rise Time:       {rise_time:.4f} s")
print(f"Overshoot:       {overshoot:.2f} %")
print(f"Settling Time:   {settling_time:.4f} s")


# ## 12. Steady-State Handling Analysis
# 
# ### 12.1. Yaw Rate Gain vs Vehicle Speed
# 
# The steady-state yaw rate gain is evaluated over a range of vehicle speeds in order to investigate how the directional response of the linear bicycle model changes with speed.
# 
# For each vehicle speed, the same step steering input is applied and the steady-state yaw rate is estimated from the final portion of the simulation.
# 
# The yaw rate gain is defined as:
# 
# $$
# G_r(V)=\frac{r_{ss}}{\delta}
# $$
# 
# where:
# 
# - $G_r$ — steady-state yaw rate gain $[\mathrm{s}^{-1}]$,
# - $r_{ss}$ — steady-state yaw rate $[\mathrm{rad/s}]$,
# - $\delta$ — front-wheel steering angle $[\mathrm{rad}]$.
# 
# The resulting gain will later be compared with the neutral-steer reference:
# 
# $$
# G_{r,\mathrm{neutral}}=\frac{V}{L}
# $$

# In[12]:


# 12.1 YAW RATE GAIN VS VEHICLE SPEED

# Vehicle speeds to analyse
speed_values = np.arange(5.0, 35.1, 2.5)  # [m/s]

# Steering step
delta_step = np.deg2rad(0.5)  # [rad]

# Simulation parameters
step_time = 1.0          # [s]
simulation_end = 5.0     # [s]
dt = 0.01                # [s]

steady_state_window = 0.5  # [s]

rtol = 1e-8
atol = 1e-10

t_eval_before = np.linspace(
    0.0,
    step_time,
    int(step_time / dt) + 1
)

t_eval_after = np.linspace(
    step_time,
    simulation_end,
    int((simulation_end - step_time) / dt) + 1
)

# Vehicle equations of motion for a given test speed
def vehicle_ode_speed_sweep(t, state, V_test):
    vy, r = state

    delta = steering_input(t)

    # Tire slip angles
    alpha_f = np.arctan2(vy + a * r, V_test) - delta
    alpha_r = np.arctan2(vy - b * r, V_test)

    # Linear tire forces
    Fyf = -Cf * alpha_f
    Fyr = -Cr * alpha_r

    # Vehicle equations of motion
    ay = (Fyf + Fyr) / m
    vy_dot = ay - V_test * r
    r_dot = (a * Fyf - b * Fyr) / Iz

    return [vy_dot, r_dot]

def run_step_steer_simulation(V_test):
    # Simulate before steering step
    sol_before = solve_ivp(
        vehicle_ode_speed_sweep,
        [0.0, step_time],
        [0.0, 0.0],
        t_eval=t_eval_before,
        args=(V_test,),
        rtol=rtol,
        atol=atol,
        max_step=dt
    )

    # State at the end of the first interval
    initial_state_after_step = sol_before.y[:, -1]

    # Simulate after steering step
    sol_after = solve_ivp(
        vehicle_ode_speed_sweep,
        [step_time, simulation_end],
        initial_state_after_step,
        t_eval=t_eval_after,
        args=(V_test,),
        rtol=rtol,
        atol=atol,
        max_step=dt
    )

    # Combine simulation results
    t_test = np.concatenate(
        (sol_before.t[:-1], sol_after.t)
    )

    vy_test = np.concatenate(
        (sol_before.y[0, :-1], sol_after.y[0])
    )

    r_test = np.concatenate(
        (sol_before.y[1, :-1], sol_after.y[1])
    )

    return t_test, vy_test, r_test

# Storage for results
yaw_rate_gain_values = []
r_ss_values = []
beta_ss_values = []
beta_gain_values = []

for V_test in speed_values:
    # Run step-steer simulation for current speed
    t_test, vy_test, r_test = run_step_steer_simulation(V_test)

    # Estimate steady-state yaw rate from final 0.5 s
    steady_state_mask_test = (t_test >= (t_test[-1] - steady_state_window))
    vy_ss_test = np.mean(vy_test[steady_state_mask_test])
    r_ss_test = np.mean(r_test[steady_state_mask_test])

    # Calculate beta
    beta_ss_test = np.arctan2(vy_ss_test, V_test)

    # Calculate yaw rate gain
    yaw_rate_gain_test = r_ss_test / delta_step

    # Calculate beta gain
    beta_gain_test = beta_ss_test / delta_step

    # Store results
    r_ss_values.append(r_ss_test)
    yaw_rate_gain_values.append(yaw_rate_gain_test)
    beta_ss_values.append(beta_ss_test)
    beta_gain_values.append(beta_gain_test)

# Convert lists to NumPy arrays
r_ss_values = np.array(r_ss_values)
yaw_rate_gain_values = np.array(yaw_rate_gain_values)
beta_ss_values = np.array(beta_ss_values)
beta_gain_values = np.array(beta_gain_values)

# Print results
print("YAW RATE GAIN VS VEHICLE SPEED")
print("------------------------------")

for V_test, gain in zip(speed_values, yaw_rate_gain_values):
    print(
        f"V = {V_test:5.1f} m/s | "
        f"Yaw Rate Gain = {gain:8.4f} 1/s"
    )


# ### 12.2. Yaw Rate Gain Comparison with Neutral Steer
# 
# For a neutral-steer vehicle, the steady-state yaw rate gain is:
# 
# $$
# \frac{r}{\delta} = \frac{V}{L}
# $$
# 
# where:
# 
# - $r$ — yaw rate,
# - $\delta$ — steering angle,
# - $V$ — vehicle speed,
# - $L$ — wheelbase.
# 
# The numerical yaw rate gain obtained from the vehicle model is compared with this neutral-steer reference.
# 
# If the vehicle-model curve lies below the neutral-steer line, the vehicle exhibits understeer characteristics.  
# If it lies above the neutral-steer line, the vehicle exhibits oversteer characteristics.

# In[13]:


# 12.2 YAW RATE GAIN VS SPEED COMPARISON WITH NEUTRAL STEER

# Wheelbase
L = a + b # [m]

# Neutral steer yaw rate gain
yaw_rate_gain_neutral = speed_values / L

plt.figure(figsize=(9,6))

plt.plot(speed_values, yaw_rate_gain_values, marker="o", label="Vehicle model")

plt.plot(speed_values, yaw_rate_gain_neutral, linestyle="--", label="Neutral steer")

plt.xlabel("Vehicle speed [m/s]")
plt.ylabel("Yaw rate gain [1/s]")
plt.title("Yaw Rate Gain vs Vehicle Speed")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 12.3. Understeer Gradient
# 
# The understeer gradient quantifies how the steering angle required to maintain a given turn changes with lateral acceleration.
# 
# For the linear bicycle model:
# 
# $$
# \delta = \frac{L}{R} + K_u a_y
# $$
# 
# where:
# 
# - $\delta$ — front-wheel steering angle,
# - $L$ — wheelbase,
# - $R$ — turn radius,
# - $a_y$ — lateral acceleration,
# - $K_u$ — understeer gradient.
# 
# For the current bicycle model:
# 
# $$
# K_u =
# \frac{m}{L}
# \left(
# \frac{b}{C_f}
# -
# \frac{a}{C_r}
# \right)
# $$
# 
# The sign of $K_u$ determines the steady-state handling characteristic:
# 
# - $K_u > 0$ — understeer,
# - $K_u = 0$ — neutral steer,
# - $K_u < 0$ — oversteer.
# 

# In[14]:


# 12.3 UNDERSTEER GRADIENT

# Understeer gradient
K_u = (m / L) * ((b / Cf) - (a / Cr))

# Convert to deg/g for easier interpretation
K_u_deg_per_g = np.rad2deg(K_u * 9.81)

print("UNDERSTEER GRADIENT")
print("-------------------")
print(f"Wheelbase: {L:.3f} m")
print(f"Understeer gradient:    {K_u:.6f} rad/(m/s^2)")
print(f"Understeer gradient:    {K_u_deg_per_g:.4f} deg/g")


# ### 12.4. Analytical vs Numerical Yaw Rate Gain
# 
# For the linear bicycle model, the steady-state yaw rate gain can be expressed analytically as:
# 
# $$
# G_r(V)=\frac{V}{L+K_uV^2}
# $$
# 
# where:
# 
# - $V$ — vehicle speed,
# - $L$ — wheelbase,
# - $K_u$ — understeer gradient.
# 
# The analytical solution is compared with the numerical results obtained from the time-domain simulation using `solve_ivp`.
# 
# Agreement between both approaches provides a validation of the numerical model implementation.

# In[15]:


# 12.4 ANALYTICAL VS NUMERICAL YAW RATE GAIN

# Analytical yaw rate gain
yaw_rate_gain_analytical = (
    speed_values /
    (L + K_u * speed_values**2)
)

# Difference between numerical and analitical results
gain_error = (
    yaw_rate_gain_values -
    yaw_rate_gain_analytical
)

# Relative error [%]
gain_error_percent = (
    gain_error / 
    yaw_rate_gain_analytical
) * 100.0

# Plot comparison
plt.figure(figsize=(9,6))

plt.plot(
    speed_values,
    yaw_rate_gain_values,
    marker="o",
    label="Numerical - solve_ivp"
)

plt.plot(
    speed_values,
    yaw_rate_gain_analytical,
    linestyle="--",
    label="Analytical"
)

plt.xlabel("Vehicle speed [m/s]")
plt.ylabel("Yaw rate gain [1/s]")
plt.title("Yaw Rate Gain - Numerical vs Analytical")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

# Print comparison
print("NUMERICAL VS ANALYTICAL YAW RATE GAIN")
print("-------------------------------------")

for V_test, numerical, analytical, error in zip(
    speed_values,
    yaw_rate_gain_values,
    yaw_rate_gain_analytical,
    gain_error_percent
):
    print(
        f"V = {V_test:5.1f} m/s | "
        f"Numerical = {numerical:8.4f} 1/s | "
        f"Analytical = {analytical:8.4f} 1/s | "
        f"Error = {error:7.4f} %"
    )


# ### 12.5. Characteristic Speed
# 
# For an understeering vehicle ($K_u > 0$), the steady-state yaw rate gain reaches a maximum at the characteristic speed.
# 
# The yaw rate gain is:
# 
# $$
# G_r(V)=\frac{V}{L+K_uV^2}
# $$
# 
# The characteristic speed is obtained by finding the speed at which:
# 
# $$
# \frac{dG_r}{dV}=0
# $$
# 
# which gives:
# 
# $$
# V_{char}=\sqrt{\frac{L}{K_u}}
# $$
# 
# At the characteristic speed, the yaw rate gain reaches its maximum value:
# 
# $$
# G_{r,\max}=
# \frac{V_{char}}
# {L+K_uV_{char}^2}
# $$
# 
# Since:
# 
# $$
# K_uV_{char}^2=L
# $$
# 
# the maximum gain can also be written as:
# 
# $$
# G_{r,\max}=
# \frac{V_{char}}{2L}
# $$
# 
# The characteristic speed exists for an understeering vehicle with $K_u>0$.

# In[16]:


# 12.5 CHARACTERISTIC SPEED

if K_u > 0:

    # Characteristic speed
    V_char = np.sqrt(L / K_u) # [m/s]

    # Convert to km/h
    V_char_kmh = V_char * 3.6

    # Maximum yaw rate gain
    yaw_rate_gain_max = (
        V_char / 
        (L + K_u * V_char**2)
    )

    # Equivalent simplified expression
    yaw_rate_gain_max_simplified = V_char / (2 * L)

    print("CHARACTERISTIC SPEED")
    print("--------------------")
    print(f"Characteristic speed:      {V_char:.3f} m/s")
    print(f"Characteristic speed:      {V_char_kmh:.1f} km/h")
    print(f"Maximum yaw rate gain:     {yaw_rate_gain_max:.4f} 1/s")
    print(
        f"Maximum gain - simplified: "
        f"{yaw_rate_gain_max_simplified:.4f} 1/s"
    )

else:
    print(
        "Characteristic speed is not defined "
        "for K_u <= 0 using this formulation."
    )


speed_extended = np.linspace(5.0, 70.0, 200)

yaw_rate_gain_extended = (
    speed_extended /
    (L + K_u * speed_extended**2)
)

plt.figure(figsize=(9, 6))

plt.plot(
    speed_extended,
    yaw_rate_gain_extended,
    label="Analytical yaw rate gain"
)

plt.axvline(
    V_char,
    linestyle="--",
    label=f"Characteristic speed = {V_char:.1f} m/s"
)

plt.scatter(
    V_char,
    yaw_rate_gain_max,
    zorder=5,
    label="Maximum yaw rate gain"
)

plt.xlabel("Vehicle speed [m/s]")
plt.ylabel("Yaw rate gain [1/s]")
plt.title("Yaw Rate Gain and Characteristic Speed")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 12.6. Sideslip Angle Gain vs Vehicle Speed
# 
# The vehicle sideslip angle at the center of gravity is defined as:
# 
# $$
# \beta = \arctan\left(\frac{v_y}{V}\right)
# $$
# 
# For small angles:
# 
# $$
# \beta \approx \frac{v_y}{V}
# $$
# 
# The steady-state sideslip gain is defined as:
# 
# $$
# G_\beta(V)=\frac{\beta_{ss}}{\delta}
# $$
# 
# where:
# 
# - $\beta_{ss}$ — steady-state vehicle sideslip angle,
# - $\delta$ — front-wheel steering angle.
# 
# The sideslip gain describes how the orientation of the vehicle velocity vector relative to the vehicle body changes with steering input and vehicle speed.

# In[17]:


# 12.6 SIDESLIP ANGLE GAIN VS VEHICLE SPEED

beta_ss_deg = np.rad2deg(beta_ss_values)

V_beta_zero = np.sqrt(
    (b * L * Cr) /
    (a * m)
)

V_beta_zero_kmh = V_beta_zero * 3.6

plt.figure(figsize=(9, 6))

plt.plot(
    speed_values,
    beta_gain_values,
    marker="o"
)

plt.axhline(
    0.0,
    linestyle="--",
    label="Zero sideslip"
)

plt.axvline(
    V_beta_zero,
    linestyle="--",
    label=f"β = 0 at {V_beta_zero:.2f} m/s"
)

plt.scatter(
    V_beta_zero,
    0.0,
    zorder=5
)

plt.xlabel("Vehicle speed [m/s]")
plt.ylabel("Sideslip angle gain [-]")
plt.title("Sideslip Angle Gain vs Vehicle Speed")

plt.grid(True)
plt.tight_layout()

plt.show()

print("STEADY-STATE SIDESLIP VS VEHICLE SPEED")
print("--------------------------------------")

for V_test, beta_deg, gain in zip(
    speed_values,
    beta_ss_deg,
    beta_gain_values
):
    print(
        f"V = {V_test:5.1f} m/s | "
        f"beta_ss = {beta_deg:8.4f} deg | "
        f"beta gain = {gain:8.4f}"
    )

print("ZERO-SIDESLIP SPEED")
print("-------------------")
print(f"V_beta=0: {V_beta_zero:.3f} m/s")
print(f"V_beta=0: {V_beta_zero_kmh:.1f} km/h")


# ### 12.7. Lateral Acceleration Gain vs Vehicle Speed
# 
# In steady-state cornering:
# 
# $$
# a_y = Vr
# $$
# 
# Since the yaw rate gain is:
# 
# $$
# G_r = \frac{r}{\delta}
# $$
# 
# the lateral acceleration gain can be written as:
# 
# $$
# G_{a_y}
# =
# \frac{a_y}{\delta}
# =
# V G_r
# $$
# 
# The lateral acceleration gain describes how much steady-state lateral acceleration is generated per unit steering angle.

# In[18]:


# 12.7 LATERAL ACCELERATION GAIN

# Lateral acceleration gain
lateral_accel_gain = (
    speed_values *
    yaw_rate_gain_values
)

# Convert from (m/s²)/rad to g/deg
lateral_accel_gain_g_per_deg = (
    lateral_accel_gain *
    np.deg2rad(1.0) / 
    9.81
)

plt.figure(figsize=(9, 6))

plt.plot(
    speed_values,
    lateral_accel_gain,
    marker="o"
)

plt.xlabel("Vehicle speed [m/s]")
plt.ylabel("Lateral acceleration gain [m/s²/rad]")
plt.title("Lateral Acceleration Gain vs Vehicle Speed")

plt.grid(True)
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    speed_values,
    lateral_accel_gain_g_per_deg,
    marker="o"
)

plt.xlabel("Vehicle speed [m/s]")
plt.ylabel("Lateral acceleration gain [g/deg]")
plt.title("Lateral Acceleration Gain vs Vehicle Speed")

plt.grid(True)
plt.tight_layout()

plt.show()


# ### 12.8. Lateral Acceleration Gain — Analytical Curve and Asymptote
# 
# The steady-state lateral acceleration gain can be written as:
# 
# $$
# G_{a_y}(V)
# =
# \frac{a_y}{\delta}
# =
# \frac{V^2}{L+K_uV^2}
# $$
# 
# For an understeering vehicle with $K_u>0$, the gain approaches a finite asymptotic value as vehicle speed increases:
# 
# $$
# \lim_{V\to\infty} G_{a_y}(V)
# =
# \frac{1}{K_u}
# $$
# 
# This asymptote is a property of the linear bicycle model and should not be interpreted as the physical lateral acceleration limit of the real vehicle.

# In[19]:


# 12.8 LATERAL ACCELERATION GAIN ANALYTICAL CURVE AND ASYMPTODE

# Extended speed range
speed_extended = np.linspace(5.0, 100.0, 300)

# Analytical lateral acceleration gain
lateral_accel_gain_analytical = (
    speed_extended**2 /
    (L + K_u * speed_extended**2)
)

# Asymptotic gain
lateral_accel_gain_asymptote = 1.0 / K_u

# Convert to g/deg
lateral_accel_gain_analytical_g_per_deg = (
    lateral_accel_gain_analytical
    * np.deg2rad(1.0)
    / 9.81
)

lateral_accel_gain_asymptote_g_per_deg = (
    lateral_accel_gain_asymptote
    * np.deg2rad(1.0)
    / 9.81
)

plt.figure(figsize=(9, 6))

plt.plot(
    speed_extended,
    lateral_accel_gain_analytical_g_per_deg,
    label="Analytical lateral acceleration gain"
)

plt.axhline(
    lateral_accel_gain_asymptote_g_per_deg,
    linestyle="--",
    label=(
        f"Asymptote = "
        f"{lateral_accel_gain_asymptote_g_per_deg:.3f} g/deg"
    )
)

plt.scatter(
    speed_values,
    lateral_accel_gain_g_per_deg,
    zorder=5,
    label="Numerical results"
)

plt.xlabel("Vehicle speed [m/s]")
plt.ylabel("Lateral acceleration gain [g/deg]")
plt.title("Lateral Acceleration Gain and Asymptote")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

print("LATERAL ACCELERATION GAIN ASYMPTOTE")
print("-----------------------------------")
print(
    f"Asymptotic gain: "
    f"{lateral_accel_gain_asymptote:.2f} (m/s²)/rad"
)
print(
    f"Asymptotic gain: "
    f"{lateral_accel_gain_asymptote_g_per_deg:.3f} g/deg"
)


# ### 12.9. Front and Rear Tire Slip Angles vs Vehicle Speed
# 
# The steady-state front and rear axle slip angles are evaluated over the vehicle-speed sweep.
# 
# For the bicycle model:
# 
# $$
# \alpha_f =
# \arctan\left(
# \frac{v_y + ar}{V}
# \right)
# -\delta
# $$
# 
# $$
# \alpha_r =
# \arctan\left(
# \frac{v_y - br}{V}
# \right)
# $$
# 
# The comparison between front and rear slip angles helps describe how the required lateral force is distributed between the two axles and how the steady-state handling balance changes with vehicle speed.
# 

# In[20]:


# 12.9 FRONT AND REAR SLIP ANGLES VS SPEED

# Recover steady-state lateral velocity
vy_ss_values = (
    speed_values *
    np.tan(beta_ss_values)
)

# Steady-state front axle slip angle
alpha_f_ss = np.arctan2(
    vy_ss_values + a * r_ss_values,
    speed_values
) - delta_step

# Steady-state rear axle slip angle
alpha_r_ss = np.arctan2(
    vy_ss_values - b * r_ss_values,
    speed_values
)

# Convert to degrees for presentation
alpha_f_ss_deg = np.rad2deg(alpha_f_ss)
alpha_r_ss_deg = np.rad2deg(alpha_r_ss)

plt.figure(figsize=(9,6))

plt.plot(
    speed_values,
    alpha_f_ss_deg,
    marker="o",
    label="Front axle"
)

plt.plot(
    speed_values,
    alpha_r_ss_deg,
    marker="o",
    label="Rear axle"
)

plt.xlabel("Vehicle speed [m/s]")
plt.ylabel("Slip angle [deg]")
plt.title("Front and Rear Axle Slip Angles vs Vehicle Speed")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

print("STEADY-STATE AXLE SLIP ANGLES")
print("-----------------------------")

for V_test, alpha_f_deg, alpha_r_deg in zip(
    speed_values,
    alpha_f_ss_deg,
    alpha_r_ss_deg
):
    print(
        f"V = {V_test:5.1f} m/s | "
        f"alpha_f = {alpha_f_deg:8.4f} deg | "
        f"alpha_r = {alpha_r_deg:8.4f} deg"
    )


# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# ### 12.10. Steady-State Handling Summary
# 
# The steady-state analysis of the current linear bicycle model shows an understeering vehicle characteristic.
# 
# The main results are:
# 
# - positive understeer gradient,
# - yaw rate gain lower than the neutral-steer reference,
# - finite characteristic speed,
# - decreasing vehicle sideslip angle with increasing speed,
# - a zero-sideslip condition at a specific vehicle speed,
# - increasing front and rear axle slip angles with speed,
# - larger front axle slip-angle magnitude than rear axle slip-angle magnitude.
# 
# These results are consistent with the steady-state response expected from the current set of vehicle parameters.
# 
# The conclusions apply to the current linear bicycle model and should not be interpreted as a prediction of the real vehicle at high lateral acceleration, because tire-force saturation, load sensitivity, load transfer and other nonlinear effects are not yet included.

# In[21]:


# 12.10 STEADY-STATE HANDLING SUMMARY

print("STEADY-STATE HANDLING SUMMARY")
print("-----------------------------")

print(f"Understeer gradient:       {K_u_deg_per_g:.4f} deg/g")
print(f"Characteristic speed:     {V_char:.2f} m/s")
print(f"Characteristic speed:     {V_char_kmh:.1f} km/h")
print(f"Maximum yaw rate gain:    {yaw_rate_gain_max:.4f} 1/s")
print(f"Zero-sideslip speed:      {V_beta_zero:.2f} m/s")
print(f"Zero-sideslip speed:      {V_beta_zero_kmh:.1f} km/h")
print(
    f"Lateral accel asymptote:  "
    f"{lateral_accel_gain_asymptote_g_per_deg:.3f} g/deg"
)

print()
print("HANDLING CHARACTERISTIC")
print("-----------------------")

if K_u > 0:
    print("Vehicle characteristic:   Understeer")
elif K_u < 0:
    print("Vehicle characteristic:   Oversteer")
else:
    print("Vehicle characteristic:   Neutral steer")

if np.all(np.abs(alpha_f_ss) > np.abs(alpha_r_ss)):
    print("Axle slip-angle balance:  |alpha_f| > |alpha_r|")
else:
    print("Axle slip-angle balance:  varies with speed")


# ## 13. Ramp Steer Analysis
# 
# ### 13.1. Ramp Steer Input
# A ramp-steer manoeuvre applies a steering input that increases linearly with time instead of changing instantaneously.
# 
# For a steering ramp beginning at time $t_0$:
# 
# $$
# \delta(t) =
# \begin{cases}
# 0, & t < t_0 \\
# \dot{\delta}(t-t_0), & t_0 \le t < t_1 \\
# \delta_{\max}, & t \ge t_1
# \end{cases}
# $$
# 
# where:
# 
# - $\dot{\delta}$ — steering rate,
# - $t_0$ — ramp start time,
# - $t_1$ — ramp end time,
# - $\delta_{\max}$ — final steering angle.
# 
# Compared with a step-steer input, the ramp-steer manoeuvre excites the vehicle more gradually and allows the response to be analysed as lateral acceleration and yaw rate build up with increasing steering angle.

# In[22]:


# 13.1 RAMP STEER INPUT

# Ramp-steer parameters
ramp_start_time = 1.0               # [s]
ramp_end_time = 2.0                 # [s]
delta_ramp_max = np.deg2rad(0.5)    # [rad]

# Steering rate
steering_rate = (
    delta_ramp_max /
    (ramp_end_time - ramp_start_time)
)

def ramp_steering_input(t):

    if t < ramp_start_time:
        return 0.0

    elif t < ramp_end_time:
        return steering_rate * (
            t - ramp_start_time
        )

    else: 
        return delta_ramp_max


# ### 13.2. Ramp Steer Input Visualization
# 
# Before applying the ramp-steer input to the vehicle model, the steering command is visualized as a function of time.
# 
# This verifies that:
# 
# - the steering angle is zero before the ramp begins,
# - the steering angle increases linearly during the ramp,
# - the steering angle reaches the prescribed maximum value,
# - the steering angle remains constant after the ramp is completed.
# 
# The steering rate during the ramp is constant and equal to:
# 
# $$
# \dot{\delta}
# =
# \frac{\delta_{\max}}
# {t_1 - t_0}
# $$
# 
# For the current manoeuvre:
# 
# $$
# \dot{\delta}
# =
# 0.5^\circ/\mathrm{s}
# $$

# In[23]:


# 13.2 RAMP STEER INPUT VISUALIZATION

# Time vector for input visualization
t_ramp = np.linspace(0.0, 3.0, 301)

# Evaluate steering input
delta_ramp = np.array([
    ramp_steering_input(t)
    for t in t_ramp
])

# Convert to degrees for plotting
delta_ramp_deg = np.rad2deg(delta_ramp)

plt.figure(figsize=(9, 6))

plt.plot(
    t_ramp,
    delta_ramp_deg
)

plt.axvline(
    ramp_start_time,
    linestyle="--",
    label="Ramp start"
)

plt.axvline(
    ramp_end_time,
    linestyle="--",
    label="Ramp end"
)

plt.xlabel("Time [s]")
plt.ylabel("Steering angle [deg]")
plt.title("Ramp Steer Input")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

print("RAMP STEER INPUT")
print("----------------")
print(
    f"Steering rate: "
    f"{np.rad2deg(steering_rate):.3f} deg/s"
)
print(
    f"Maximum steering angle: "
    f"{np.rad2deg(delta_ramp_max):.3f} deg"
)


# ### 13.3. Vehicle Response to Ramp Steer
# 
# The ramp-steer input is now applied to the vehicle model at a constant longitudinal speed.
# 
# The response is evaluated using:
# 
# - yaw rate $r$,
# - vehicle sideslip angle $\beta$,
# - lateral acceleration $a_y$.
# 
# Unlike the step-steer manoeuvre, the steering input increases gradually. Therefore, the vehicle response also develops progressively during the ramp.
# 
# After the ramp is completed and the steering angle becomes constant, the vehicle should converge toward the same steady-state condition corresponding to the final steering angle.

# In[24]:


# 13.3. VEHICLE RESPONSE TO RAMP STEER

V_ramp = 15.0 #[m/s]

def vehicle_ode_ramp(t, state):
    vy, r = state

    delta = ramp_steering_input(t)

    # Tire slip angles
    alpha_f = np.arctan2(vy + a * r, V_ramp) - delta
    alpha_r = np.arctan2(vy - b * r, V_ramp)

    # Linear tire forces
    Fyf = -Cf * alpha_f
    Fyr = -Cr * alpha_r

    # Vehicle equations of motion
    ay = (Fyf + Fyr) / m
    vy_dot = ay - V_ramp * r
    r_dot = (a * Fyf - b * Fyr) / Iz

    return [vy_dot, r_dot]

t_ramp_sim = np.linspace(0.0, 5.0, 501)

sol_ramp = solve_ivp(
    vehicle_ode_ramp,
    [0.0, 5.0],
    [0.0, 0.0],
    t_eval=t_ramp_sim,
    rtol=rtol,
    atol=atol,
    max_step=dt
)

vy_ramp = sol_ramp.y[0]
r_ramp = sol_ramp.y[1]

beta_ramp = np.arctan2(
    vy_ramp, V_ramp
)

delta_ramp_sim = np.array([
    ramp_steering_input(t)
    for t in t_ramp_sim
])

alpha_f_ramp = np.arctan2(
    vy_ramp + a * r_ramp,
    V_ramp
) - delta_ramp_sim

alpha_r_ramp = np.arctan2(
    vy_ramp - b * r_ramp,
    V_ramp
)

Fyf_ramp = -Cf * alpha_f_ramp
Fyr_ramp = -Cr * alpha_r_ramp

ay_ramp = (
    Fyf_ramp + Fyr_ramp
) / m

plt.figure(figsize=(9, 6))

plt.plot(
    t_ramp_sim,
    np.rad2deg(r_ramp),
    label="Yaw rate"
)

plt.axvline(
    ramp_start_time,
    linestyle="--"
)

plt.axvline(
    ramp_end_time,
    linestyle="--"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Response to Ramp Steer")

plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_ramp_sim,
    np.rad2deg(beta_ramp),
    label="Sideslip angle"
)

plt.axvline(
    ramp_start_time,
    linestyle="--"
)

plt.axvline(
    ramp_end_time,
    linestyle="--"
)

plt.xlabel("Time [s]")
plt.ylabel("Sideslip angle [deg]")
plt.title("Sideslip Response to Ramp Steer")

plt.grid(True)
plt.tight_layout()
plt.show()


plt.figure(figsize=(9, 6))

plt.plot(
    t_ramp_sim,
    ay_ramp / 9.81,
    label="Lateral acceleration"
)

plt.axvline(
    ramp_start_time,
    linestyle="--"
)

plt.axvline(
    ramp_end_time,
    linestyle="--"
)

plt.xlabel("Time [s]")
plt.ylabel("Lateral acceleration [g]")
plt.title("Lateral Acceleration Response to Ramp Steer")

plt.grid(True)
plt.tight_layout()
plt.show()


# ### 13.4. Yaw Rate vs Steering Angle
# 
# The ramp-steer manoeuvre allows the yaw-rate response to be evaluated directly as a function of steering angle.
# 
# For the current linear bicycle model, an approximately linear relationship between yaw rate and steering angle is expected during the ramp.
# 
# The slope of the curve represents the effective yaw-rate gain during the manoeuvre:
# 
# $$
# \frac{r}{\delta}
# $$
# 
# Any deviation from a straight-line relationship would indicate transient effects or nonlinear vehicle behaviour.

# In[25]:


# 13.4 YAW RATE VS STEERING ANGLE

delta_ramp_sim_deg = np.rad2deg(delta_ramp_sim)
r_ramp_deg = np.rad2deg(r_ramp)

plt.figure(figsize=(9, 6))

plt.plot(
    delta_ramp_sim_deg,
    r_ramp_deg
)

plt.xlabel("Steering angle [deg]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate vs Steering Angle")

plt.grid(True)
plt.tight_layout()

plt.show()

ramp_mask = (
    (t_ramp_sim >= ramp_start_time) &
    (t_ramp_sim <= ramp_end_time)
)

plt.figure(figsize=(9, 6))

plt.plot(
    delta_ramp_sim_deg[ramp_mask],
    r_ramp_deg[ramp_mask]
)

plt.xlabel("Steering angle [deg]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate vs Steering Angle During Ramp")

plt.grid(True)
plt.tight_layout()

plt.show()


# ### 13.5. Lateral Acceleration and Sideslip vs Steering Angle
# 
# The ramp-steer manoeuvre can also be used to examine how lateral acceleration and vehicle sideslip develop as the steering angle increases.
# 
# For the current linear bicycle model, both responses are expected to vary approximately linearly with steering angle over the analysed range.
# 
# The following relationships are evaluated during the steering ramp:
# 
# $$
# a_y(\delta)
# $$
# 
# and
# 
# $$
# \beta(\delta)
# $$
# 
# These plots help distinguish the build-up of lateral vehicle response from the time-domain behaviour of the manoeuvre.

# In[26]:


# 13.5. LATERAL ACCELERATION AND SIDESLIP VS STEERING ANGLE

beta_ramp_deg = np.rad2deg(beta_ramp)
ay_ramp_g = ay_ramp / 9.81

# Lateral acceleration vs steering angle
plt.figure(figsize=(9, 6))

plt.plot(
    delta_ramp_sim_deg[ramp_mask],
    ay_ramp_g[ramp_mask]
)

plt.xlabel("Steering angle [deg]")
plt.ylabel("Lateral acceleration [g]")
plt.title("Lateral Acceleration vs Steering Angle During Ramp")

plt.grid(True)
plt.tight_layout()

plt.show()

# Sideslip angle vs steering angle
plt.figure(figsize=(9, 6))

plt.plot(
    delta_ramp_sim_deg[ramp_mask],
    beta_ramp_deg[ramp_mask]
)

plt.xlabel("Steering angle [deg]")
plt.ylabel("Sideslip angle [deg]")
plt.title("Sideslip Angle vs Steering Angle During Ramp")

plt.grid(True)
plt.tight_layout()

plt.show()


# ### 13.6. Ramp Steer Summary
# 
# The ramp-steer manoeuvre confirms the expected behaviour of the current linear bicycle model.
# 
# The main observations are:
# 
# - the steering angle increases linearly during the ramp,
# - yaw rate, lateral acceleration and sideslip build up progressively,
# - after the ramp is completed, the vehicle converges to the same steady-state condition obtained with the step-steer input for the same final steering angle,
# - yaw rate is approximately linear with steering angle during most of the ramp,
# - lateral acceleration is approximately linear with steering angle,
# - sideslip also develops approximately linearly after the initial transient.
# 
# The short deviations from perfect linearity at the beginning of the manoeuvre are caused by the transient dynamics of the vehicle states.
# 
# Because the current model uses linear tire forces and small steering angles, the response remains close to linear over the analysed range.

# In[27]:


# 13.6. RAMP STEER SUMMARY

print("RAMP STEER SUMMARY")
print("------------------")

print(
    f"Final steering angle:     "
    f"{np.rad2deg(delta_ramp_sim[-1]):.3f} deg"
)

print(
    f"Final yaw rate:           "
    f"{np.rad2deg(r_ramp[-1]):.4f} deg/s"
)

print(
    f"Final sideslip angle:     "
    f"{np.rad2deg(beta_ramp[-1]):.4f} deg"
)

print(
    f"Final lateral acceleration: "
    f"{ay_ramp[-1] / 9.81:.4f} g"
)


# ## 14. Sinusoidal Steer Analysis
# 
# ### 14.1. Sinusoidal Steering Input
# A sinusoidal steering input is used to evaluate the dynamic response of the vehicle to continuously varying steering commands.
# 
# The steering input is defined as:
# 
# $$
# \delta(t) = \delta_0 \sin(2\pi f t)
# $$
# 
# where:
# 
# - $\delta_0$ — steering-angle amplitude,
# - $f$ — steering frequency,
# - $t$ — time.
# 
# Unlike step-steer and ramp-steer manoeuvres, the sinusoidal input continuously excites the vehicle and allows the frequency-dependent response of the model to be analysed.
# 
# This makes it possible to evaluate quantities such as yaw-rate gain and phase lag as functions of steering frequency.

# In[28]:


# 14.1. SINUSOIDAL STEERING INPUT

# Sinusoidal-steer parameters
delta_sine_amplitude = np.deg2rad(0.5)  # [rad]
sine_frequency = 0.5                    # [Hz]

# Angular frequency
omega_sine = 2.0 * np.pi * sine_frequency

def sinusoidal_steering_input(t):
    return (
        delta_sine_amplitude * 
        np.sin(omega_sine * t)
    )


# ### 14.2. Sinusoidal Input Visualization
# 
# Before applying the sinusoidal steering input to the vehicle model, the steering command is visualized as a function of time.
# 
# This verifies:
# 
# - the steering amplitude,
# - the steering frequency,
# - the oscillation period,
# - the symmetry of the input around zero steering angle.
# 
# For the current parameters:
# 
# $$
# \delta_0 = 0.5^\circ
# $$
# 
# and
# 
# $$
# f = 0.5\ \mathrm{Hz}
# $$
# 
# therefore the oscillation period is:
# 
# $$
# T = \frac{1}{f} = 2.0\ \mathrm{s}
# $$

# In[29]:


# 14.2. SINUSOIDAL INPUT VISUALIZATION

# Time vector
t_sine = np.linspace(
    0.0,
    6.0,
    601
)

# Evaluate steering input
delta_sine = np.array([
    sinusoidal_steering_input(t)
    for t in t_sine
])

# Convert to degrees
delta_sine_deg = np.rad2deg(delta_sine)

plt.figure(figsize=(9, 6))

plt.plot(
    t_sine,
    delta_sine_deg
)

plt.axhline(
    0.0,
    linestyle="--"
)

plt.xlabel("Time [s]")
plt.ylabel("Steering angle [deg]")
plt.title("Sinusoidal Steering Input")

plt.grid(True)
plt.tight_layout()

plt.show()

sine_period = 1.0 / sine_frequency

print("SINUSOIDAL STEERING INPUT")
print("-------------------------")
print(
    f"Steering amplitude: "
    f"{np.rad2deg(delta_sine_amplitude):.3f} deg"
)
print(
    f"Steering frequency: "
    f"{sine_frequency:.3f} Hz"
)
print(
    f"Oscillation period: "
    f"{sine_period:.3f} s"
)


# ### 14.3. Vehicle Response to Sinusoidal Steer
# 
# The sinusoidal steering input is applied to the vehicle model at a constant longitudinal speed.
# 
# The dynamic response is evaluated using:
# 
# - yaw rate $r$,
# - sideslip angle $\beta$,
# - lateral acceleration $a_y$.
# 
# After the initial transient, the vehicle response should approach a periodic steady-state condition with the same frequency as the steering input.
# 
# The amplitudes of the response signals and their phase shift relative to the steering input will be analysed in the following sections.

# In[30]:


# 14.3. VEHICLE RESPONSE TO SINUSOIDAL STEER

V_sine = 15.0   # [m/s]

def vehicle_ode_sine(t, state):
    vy, r = state

    delta = sinusoidal_steering_input(t)

    # Tire slip angles
    alpha_f = np.arctan2(vy + a * r, V_sine) - delta
    alpha_r = np.arctan2(vy - b * r, V_sine)

    # Linear tire forces
    Fyf = -Cf * alpha_f
    Fyr = -Cr * alpha_r

    # Vehicle equations of motion
    ay = (Fyf + Fyr) / m
    vy_dot = ay - V_sine * r
    r_dot = (a * Fyf - b * Fyr) / Iz

    return [vy_dot, r_dot]

t_sine_sim = np.linspace(
    0.0,
    10.0,
    1001
)

sol_sine = solve_ivp(
    vehicle_ode_sine,
    [0.0, 10.0],
    [0.0, 0.0],
    t_eval=t_sine_sim,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

vy_sine = sol_sine.y[0]
r_sine = sol_sine.y[1]

# Steering input over simulation time
delta_sine_sim = np.array([
    sinusoidal_steering_input(t)
    for t in t_sine_sim
])

# Vehicle sideslip angle
beta_sine = np.arctan2(
    vy_sine,
    V_sine
)

# Tire slip angles
alpha_f_sine = np.arctan2(
    vy_sine + a * r_sine,
    V_sine
) - delta_sine_sim

alpha_r_sine = np.arctan2(
    vy_sine - b * r_sine,
    V_sine
)

# Tire forces
Fyf_sine = -Cf * alpha_f_sine
Fyr_sine = -Cr * alpha_r_sine

# Lateral acceleration
ay_sine = (
    Fyf_sine + Fyr_sine
) / m

plt.figure(figsize=(9, 6))

plt.plot(
    t_sine_sim,
    np.rad2deg(r_sine)
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Response to Sinusoidal Steer")

plt.grid(True)
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_sine_sim,
    np.rad2deg(beta_sine)
)

plt.xlabel("Time [s]")
plt.ylabel("Sideslip angle [deg]")
plt.title("Sideslip Response to Sinusoidal Steer")

plt.grid(True)
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_sine_sim,
    ay_sine / 9.81
)

plt.xlabel("Time [s]")
plt.ylabel("Lateral acceleration [g]")
plt.title("Lateral Acceleration Response to Sinusoidal Steer")

plt.grid(True)
plt.tight_layout()

plt.show()

delta_sine_normalized = (
    delta_sine_sim / 
    np.max(np.abs(delta_sine_sim))
)

r_sine_normalized = (
    r_sine / 
    np.max(np.abs(r_sine))
)

plt.figure(figsize=(9, 6))

plt.plot(
    t_sine_sim,
    delta_sine_normalized,
    label="Steering input"
)

plt.plot(
    t_sine_sim,
    r_sine_normalized,
    label="Yaw rate response"
)

plt.xlabel("Time [s]")
plt.ylabel("Normalized amplitude [-]")
plt.title("Steering Input and Yaw Rate Response")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 14.4. Yaw Rate Gain and Phase Lag
# 
# The sinusoidal steering response can be described using two main frequency-domain quantities:
# 
# - yaw-rate gain,
# - phase lag.
# 
# The yaw-rate gain is defined as the ratio between the yaw-rate response amplitude and the steering-input amplitude:
# 
# $$
# G_r =
# \frac{\hat{r}}
# {\hat{\delta}}
# $$
# 
# where:
# 
# - $\hat{r}$ — yaw-rate amplitude,
# - $\hat{\delta}$ — steering-angle amplitude.
# 
# The phase lag describes the time delay between the steering input and the yaw-rate response.
# 
# For a sinusoidal input with frequency $f$, a time delay $\Delta t$ corresponds to a phase shift:
# 
# $$
# \phi = -360^\circ f \Delta t
# $$
# 
# A negative phase angle indicates that the yaw-rate response lags behind the steering input.

# In[31]:


# 14.4. YAW RATE GAIN AND PHASE LAG

analysis_start_time = 6.0    # [s]

analysis_mask = (
    t_sine_sim >= analysis_start_time
)

t_analysis = t_sine_sim[analysis_mask]
delta_analysis = delta_sine_sim[analysis_mask]
r_analysis = r_sine[analysis_mask]

delta_amplitude = (
    np.max(delta_analysis) - 
    np.min(delta_analysis)
) / 2.0

r_amplitude = (
    np.max(r_analysis) -
    np.min(r_analysis)
) / 2.0

yaw_rate_gain_sine = (
    r_amplitude /
    delta_amplitude
)

last_period_start = (
    t_sine_sim[-1] -
    sine_period
)

last_period_mask = (
    t_sine_sim >= last_period_start
)

t_last = t_sine_sim[last_period_mask]
delta_last = delta_sine_sim[last_period_mask]
r_last = r_sine[last_period_mask]

delta_peak_index = np.argmax(delta_last)
r_peak_index = np.argmax(r_last)

t_delta_peak = t_last[delta_peak_index]
t_r_peak = t_last[r_peak_index]

time_delay = (
    t_r_peak -
    t_delta_peak
)

phase_lag_deg = (
    -360.0 *
    sine_frequency *
    time_delay
)

print("SINUSOIDAL YAW RATE RESPONSE")
print("----------------------------")

print(
    f"Yaw rate gain:      "
    f"{yaw_rate_gain_sine:.4f} 1/s"
)

print(
    f"Time delay:         "
    f"{time_delay:.4f} s"
)

print(
    f"Phase lag:          "
    f"{phase_lag_deg:.2f} deg"
)


# ### 14.5. Frequency Sweep
# 
# The sinusoidal steering analysis is repeated over a range of steering frequencies.
# 
# For each frequency, the periodic steady-state yaw-rate response is evaluated in terms of:
# 
# - yaw-rate gain,
# - phase lag.
# 
# This makes it possible to determine how the dynamic response of the vehicle changes as the steering input becomes faster.
# 
# At low frequencies, the vehicle is expected to follow the steering input closely, resulting in:
# 
# - high yaw-rate gain,
# - small phase lag.
# 
# At higher frequencies, the response is expected to become increasingly attenuated and delayed.

# In[32]:


# 14.5. FREQUENCY SWEEP

frequency_values = np.array([
    0.2,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0
])  # [Hz]

def run_sinusoidal_frequency_test(frequency):
    omega = 2.0 * np.pi * frequency
    period = 1.0 / frequency

    def steering_input_frequency(t):
        return(
            delta_sine_amplitude *
            np.sin(omega * t)
        )

    def vehicle_ode_frequency(t, state):
        vy, r = state

        delta = steering_input_frequency(t)

        alpha_f = np.arctan2(
            vy + a * r,
            V_sine
        ) - delta

        alpha_r = np.arctan2(
            vy - b * r,
            V_sine
        )

        Fyf = -Cf * alpha_f
        Fyr = -Cr * alpha_r

        ay = (Fyf + Fyr) / m
        vy_dot = ay - V_sine * r
        r_dot = (a * Fyf - b * Fyr) / Iz

        return [vy_dot, r_dot]

    number_of_periods = 8

    simulation_time = (
        number_of_periods *
        period
    )

    dt_frequency = min(
        0.01,
        period / 100.0
    )

    t_frequency = np.arange(
        0.0,
        simulation_time,
        dt_frequency
    )

    sol_frequency = solve_ivp(
        vehicle_ode_frequency,
        [0.0, simulation_time],
        [0.0, 0.0],
        t_eval=t_frequency,
        rtol=1e-8,
        atol=1e-10,
        max_step=dt_frequency
    )

    t_result = sol_frequency.t
    r_result = sol_frequency.y[1]

    delta_result = np.array([
        steering_input_frequency(t)
        for t in t_result
    ])

    last_period_start = (
        t_result[-1] -
        period
    )

    last_period_mask = (
        t_result >= last_period_start
    )

    t_last = t_result[last_period_mask]
    delta_last = delta_result[last_period_mask]
    r_last = r_result[last_period_mask]

    delta_ampliude = (
        np.max(delta_last) - 
        np.min(delta_last)
    ) / 2.0

    r_amplitude = (
        np.max(r_last) - 
        np.min(r_last)
    ) / 2.0

    yaw_rate_gain = (
        r_amplitude /
        delta_amplitude
    )

    delta_peak_index = np.argmax(delta_last)
    r_peak_index = np.argmax(r_last)

    t_delta_peak = t_last[delta_peak_index]
    t_r_peak = t_last[r_peak_index]

    time_delay = (
        t_r_peak -
        t_delta_peak
    )

    phase_lag = (
        -360.0 * 
        frequency *
        time_delay
    )

    return yaw_rate_gain, phase_lag

yaw_rate_gain_frequency = []
phase_lag_frequency = []

for frequency in frequency_values:

    gain, phase = run_sinusoidal_frequency_test(
        frequency
    )

    yaw_rate_gain_frequency.append(gain)
    phase_lag_frequency.append(phase)

yaw_rate_gain_frequency = np.array(
    yaw_rate_gain_frequency
)

phase_lag_frequency = np.array(
    phase_lag_frequency
)

print("FREQUENCY RESPONSE")
print("------------------")

for frequency, gain, phase in zip(
    frequency_values,
    yaw_rate_gain_frequency,
    phase_lag_frequency
):
    print(
        f"f = {frequency:4.1f} Hz | "
        f"Gain = {gain:8.4f} 1/s | "
        f"Phase = {phase:8.2f} deg"
    )

# Yaw rate gain vs frequency
plt.figure(figsize=(9, 6))

plt.plot(
    frequency_values,
    yaw_rate_gain_frequency,
    marker="o"
)

plt.xlabel("Steering frequency [Hz]")
plt.ylabel("Yaw rate gain [1/s]")
plt.title("Yaw Rate Gain vs Steering Frequency")

plt.grid(True)
plt.tight_layout()

plt.show()

# Phase lag vs frequency
plt.figure(figsize=(9, 6))

plt.plot(
    frequency_values,
    phase_lag_frequency,
    marker="o"
)

plt.axhline(
    0.0,
    linestyle="--"
)

plt.xlabel("Steering frequency [Hz]")
plt.ylabel("Phase lag [deg]")
plt.title("Yaw Rate Phase Lag vs Steering Frequency")

plt.grid(True)
plt.tight_layout()

plt.show()


# ### 14.6. Sinusoidal Steer Summary
# 
# The sinusoidal steering analysis demonstrates the frequency-dependent dynamic response of the current linear bicycle model.
# 
# The main observations are:
# 
# - at low steering frequencies, the yaw-rate response closely follows the quasi-steady-state behaviour,
# - yaw-rate gain decreases as steering frequency increases,
# - phase lag increases in magnitude as steering frequency increases,
# - the vehicle response becomes increasingly attenuated and delayed at higher frequencies,
# - the response remains stable and approximately sinusoidal over the analysed frequency range.
# 
# At low frequency, the response approaches the steady-state yaw-rate gain obtained previously.
# 
# The current frequency range does not yet reach the classical $-3$ dB bandwidth condition, therefore the model bandwidth has not been determined.

# In[33]:


# ==========================================
# 14.6. SINUSOIDAL STEER SUMMARY
# ==========================================

print("SINUSOIDAL STEER SUMMARY")
print("------------------------")

print(
    f"Lowest frequency:        "
    f"{frequency_values[0]:.2f} Hz"
)

print(
    f"Gain at lowest frequency: "
    f"{yaw_rate_gain_frequency[0]:.4f} 1/s"
)

print(
    f"Highest frequency:       "
    f"{frequency_values[-1]:.2f} Hz"
)

print(
    f"Gain at highest frequency: "
    f"{yaw_rate_gain_frequency[-1]:.4f} 1/s"
)

print(
    f"Phase at highest frequency: "
    f"{phase_lag_frequency[-1]:.2f} deg"
)


# ## 15. Linear Bicycle Model Summary and Validation
# 
# The current model represents the first stage of the vehicle-dynamics simulation project.
# 
# It is a planar bicycle model used to study the lateral and yaw response of the vehicle under small steering inputs.
# 
# The model has been analysed using step-steer, steady-state, ramp-steer and sinusoidal-steer manoeuvres.
# 
# ### 15.1. Model Scope and Assumptions
# 
# The current model uses two dynamic states:
# 
# $$
# v_y
# $$
# 
# and
# 
# $$
# r
# $$
# 
# where:
# 
# - $v_y$ — lateral velocity at the vehicle centre of gravity,
# - $r$ — yaw rate.
# 
# The longitudinal vehicle speed $V$ is prescribed and remains constant during each simulation.
# 
# The equations of motion are:
# 
# $$
# \dot{v}_y = a_y - Vr
# $$
# 
# and
# 
# $$
# \dot{r}
# =
# \frac{aF_{yf} - bF_{yr}}
# {I_z}
# $$
# 
# with:
# 
# $$
# a_y =
# \frac{F_{yf}+F_{yr}}{m}
# $$
# 
# The tire slip angles are calculated as:
# 
# $$
# \alpha_f =
# \arctan\left(
# \frac{v_y + ar}{V}
# \right)
# -\delta
# $$
# 
# $$
# \alpha_r =
# \arctan\left(
# \frac{v_y - br}{V}
# \right)
# $$
# 
# The lateral tire forces are represented using a linear cornering-stiffness model:
# 
# $$
# F_{yf} = -C_f\alpha_f
# $$
# 
# $$
# F_{yr} = -C_r\alpha_r
# $$
# 
# The main assumptions of the current model are:
# 
# - constant longitudinal speed,
# - bicycle-model representation of the front and rear axles,
# - linear lateral tire forces,
# - no tire-force saturation,
# - no longitudinal tire forces,
# - no combined slip,
# - no aerodynamic forces,
# - no load transfer,
# - no roll, pitch or heave motion,
# - no suspension dynamics,
# - no individual-wheel dynamics.
# 
# Therefore, the model is primarily intended for studying the fundamental lateral and yaw behaviour of the vehicle in the linear operating range.

# ### 15.2. Validation Summary
# 
# The current linear bicycle model has been validated using both analytical relationships and numerical simulations.
# 
# The main validation steps are summarized below.
# 
# #### Step-Steer Response
# 
# A step-steer manoeuvre was used to evaluate the transient yaw response of the vehicle.
# 
# For:
# 
# $$
# V = 15\ \mathrm{m/s}
# $$
# 
# and:
# 
# $$
# \delta = 0.5^\circ
# $$
# 
# the model converged to approximately:
# 
# $$
# r_{ss} = 4.4498^\circ/\mathrm{s}
# $$
# 
# $$
# \beta_{ss} = 0.0364^\circ
# $$
# 
# $$
# a_y = 0.1188g
# $$
# 
# The transient response showed:
# 
# - yaw-rate gain of approximately $8.90\ \mathrm{s^{-1}}$,
# - rise time of approximately $0.073$ s,
# - negligible overshoot,
# - settling time of approximately $0.13$ s.
# 
# #### Analytical vs Numerical Steady-State Validation
# 
# The numerical yaw-rate gain obtained from the simulation was compared with the analytical linear bicycle-model expression:
# 
# $$
# G_r(V)
# =
# \frac{V}
# {L + K_u V^2}
# $$
# 
# The numerical and analytical results showed very close agreement over the analysed speed range.
# 
# This confirms that the numerical implementation is consistent with the analytical steady-state formulation.
# 
# #### Understeer Characteristic
# 
# The calculated understeer gradient is:
# 
# $$
# K_u = 0.3385^\circ/g
# $$
# 
# which indicates an understeering vehicle characteristic.
# 
# The corresponding characteristic speed is approximately:
# 
# $$
# V_{char} = 50.74\ \mathrm{m/s}
# $$
# 
# or:
# 
# $$
# V_{char} = 182.6\ \mathrm{km/h}
# $$
# 
# #### Sideslip Behaviour
# 
# The steady-state vehicle sideslip angle decreases with increasing vehicle speed and changes sign at approximately:
# 
# $$
# V_{\beta=0}
# =
# 16.30\ \mathrm{m/s}
# $$
# 
# or:
# 
# $$
# 58.7\ \mathrm{km/h}
# $$
# 
# This zero-sideslip condition does not represent a transition between understeer and oversteer. It only indicates a change in the orientation of the vehicle velocity vector relative to the vehicle body axis.
# 
# #### Ramp-Steer Validation
# 
# The ramp-steer manoeuvre produced the same final steady-state condition as the step-steer manoeuvre when the final steering angle and vehicle speed were identical.
# 
# This confirms that the final steady-state response is independent of the path used to reach the final steering angle.
# 
# #### Sinusoidal-Steer Response
# 
# The sinusoidal-steer analysis demonstrated the frequency-dependent dynamic response of the model.
# 
# At low steering frequencies, the yaw-rate gain approaches the steady-state value.
# 
# As steering frequency increases:
# 
# - yaw-rate gain decreases,
# - phase lag increases in magnitude.
# 
# For example:
# 
# $$
# G_r(0.2\ \mathrm{Hz})
# \approx
# 8.893\ \mathrm{s^{-1}}
# $$
# 
# while:
# 
# $$
# G_r(3.0\ \mathrm{Hz})
# \approx
# 7.598\ \mathrm{s^{-1}}
# $$
# 
# with a phase lag of approximately:
# 
# $$
# -32.4^\circ
# $$
# 
# at $3.0$ Hz.
# 
# Overall, the numerical model behaves consistently with the expected response of a stable, understeering linear bicycle model.

# ### 15.3. Key Results
# 
# The main results obtained from the current linear bicycle model are summarized below.
# 
# | Quantity | Result |
# |---|---:|
# | Vehicle speed for reference tests | $15.0\ \mathrm{m/s}$ |
# | Steering angle for reference tests | $0.5^\circ$ |
# | Steady-state yaw rate | $4.4498^\circ/\mathrm{s}$ |
# | Steady-state sideslip angle | $0.0364^\circ$ |
# | Steady-state lateral acceleration | $0.1188g$ |
# | Yaw-rate gain at $15\ \mathrm{m/s}$ | $8.8996\ \mathrm{s^{-1}}$ |
# | Understeer gradient | $0.3385^\circ/g$ |
# | Characteristic speed | $50.74\ \mathrm{m/s}$ |
# | Characteristic speed | $182.6\ \mathrm{km/h}$ |
# | Zero-sideslip speed | $16.30\ \mathrm{m/s}$ |
# | Zero-sideslip speed | $58.7\ \mathrm{km/h}$ |
# | Maximum yaw-rate gain | $16.3663\ \mathrm{s^{-1}}$ |
# | Lateral-acceleration-gain asymptote | $2.955\ g/\mathrm{deg}$ |
# | Step-steer rise time | $0.0726\ \mathrm{s}$ |
# | Step-steer overshoot | $0.12\%$ |
# | Step-steer settling time | $0.1300\ \mathrm{s}$ |
# | Yaw-rate gain at $0.2\ \mathrm{Hz}$ | $8.8933\ \mathrm{s^{-1}}$ |
# | Yaw-rate gain at $3.0\ \mathrm{Hz}$ | $7.5983\ \mathrm{s^{-1}}$ |
# | Phase lag at $3.0\ \mathrm{Hz}$ | $-32.4^\circ$ |
# 
# The current parameter set therefore describes a stable, understeering vehicle within the assumptions of the linear bicycle model.

# ### 15.4. Limitations and Transition to Full 3DOF
# 
# Although the current linear bicycle model reproduces the expected lateral and yaw behaviour within the linear operating range, several important physical effects are not yet represented.
# 
# The main limitations are:
# 
# - longitudinal speed is prescribed and does not evolve dynamically,
# - longitudinal tire forces are not included,
# - tire-force saturation is not represented,
# - combined longitudinal and lateral slip is not included,
# - the vehicle is represented using front and rear bicycle axles rather than four individual wheels,
# - vertical tire loads are not calculated individually,
# - lateral and longitudinal load transfer are neglected,
# - aerodynamic drag and downforce are not included,
# - roll, pitch and heave dynamics are neglected,
# - suspension and wheel rotational dynamics are not represented.
# 
# The next development stage replaces the prescribed longitudinal speed with a dynamic longitudinal-velocity state.
# 
# The vehicle state vector will therefore be extended from:
# 
# $$
# \mathbf{x}
# =
# \begin{bmatrix}
# v \\
# r
# \end{bmatrix}
# $$
# 
# to:
# 
# $$
# \mathbf{x}
# =
# \begin{bmatrix}
# u \\
# v \\
# r
# \end{bmatrix}
# $$
# 
# where:
# 
# - $u$ — longitudinal velocity,
# - $v$ — lateral velocity,
# - $r$ — yaw rate.
# 
# The full planar 3DOF equations of motion are:
# 
# $$
# m(\dot{u} - vr) = \sum F_x
# $$
# 
# $$
# m(\dot{v} + ur) = \sum F_y
# $$
# 
# $$
# I_z \dot{r} = \sum M_z
# $$
# 
# This transition enables longitudinal and lateral vehicle dynamics to be simulated simultaneously and provides the foundation for later additions such as nonlinear tires, four-wheel modelling, load transfer, combined slip and aerodynamic forces.

# ## 16. Full Planar 3DOF Vehicle Model
# 
# ### 16.1. Full Planar 3DOF State Definiion
# The next development stage extends the previous lateral bicycle model into a full planar 3DOF vehicle model.
# 
# The longitudinal vehicle speed is no longer prescribed. Instead, longitudinal velocity becomes a dynamic state together with lateral velocity and yaw rate.
# 
# The vehicle state vector is defined as:
# 
# $$
# \mathbf{x}
# =
# \begin{bmatrix}
# u \\
# v \\
# r
# \end{bmatrix}
# $$
# 
# where:
# 
# - $u$ — longitudinal velocity at the vehicle centre of gravity,
# - $v$ — lateral velocity at the vehicle centre of gravity,
# - $r$ — yaw rate.
# 
# The planar equations of motion are:
# 
# $$
# m(\dot{u} - vr) = \sum F_x
# $$
# 
# $$
# m(\dot{v} + ur) = \sum F_y
# $$
# 
# $$
# I_z \dot{r} = \sum M_z
# $$
# 
# Solving for the state derivatives gives:
# 
# $$
# \dot{u}
# =
# \frac{\sum F_x}{m}
# +
# vr
# $$
# 
# $$
# \dot{v}
# =
# \frac{\sum F_y}{m}
# -
# ur
# $$
# 
# $$
# \dot{r}
# =
# \frac{\sum M_z}{I_z}
# $$
# 
# The terms $vr$ and $ur$ arise because the equations are written in the rotating vehicle-fixed reference frame.
# 
# The new model therefore allows longitudinal and lateral vehicle motion to evolve simultaneously.

# In[34]:


# 16.1 FULL PLANAR 3DOF STATE DEFINITION

# Initial vehicle state
u0 = 15.0       # [m/s]
v0 = 0.0        # [m/s]
r0 = 0.0        # [rad/s]

initial_state_3dof = [
    u0,
    v0,
    r0
]


# ### 16.2. Axle Kinematics and Slip Angles
# 
# In the full planar 3DOF model, the longitudinal velocity is no longer prescribed and must be taken directly from the vehicle state.
# 
# For the bicycle representation, the velocity components at the front and rear axle centres are:
# 
# Front axle:
# 
# $$
# u_f = u
# $$
# 
# $$
# v_f = v + ar
# $$
# 
# Rear axle:
# 
# $$
# u_r = u
# $$
# 
# $$
# v_r = v - br
# $$
# 
# The corresponding axle slip angles are:
# 
# $$
# \alpha_f
# =
# \arctan\left(
# \frac{v + ar}{u}
# \right)
# -\delta
# $$
# 
# $$
# \alpha_r
# =
# \arctan\left(
# \frac{v - br}{u}
# \right)
# $$
# 
# Using `atan2` in the numerical implementation provides more robust angle evaluation than a simple ratio.
# 
# The slip-angle convention remains the same as in the previous model, therefore positive lateral tire force corresponds to a negative slip angle through:
# 
# $$
# F_y = -C_\alpha \alpha
# $$

# In[35]:


# 16.2 AXLE KINEMATICS AND SLIP ANGLES

def calculate_axle_slip_angles(u, v, r, delta):

    # Axle lateral velocities
    v_front = v + a * r
    v_rear = v - b * r

    # Axle slip angles
    alpha_f = np.arctan2(v_front, u) - delta
    alpha_r = np.arctan2(v_rear, u)

    return alpha_f, alpha_r


# ### 16.3. Tire Forces and Force Transformation
# 
# The tire forces are initially calculated in the local wheel coordinate system.
# 
# For the current model, the lateral tire forces remain linear functions of slip angle:
# 
# $$
# F_{yf} = -C_f \alpha_f
# $$
# 
# $$
# F_{yr} = -C_r \alpha_r
# $$
# 
# The rear axle is aligned with the vehicle longitudinal axis, therefore its lateral force acts directly in the vehicle lateral direction.
# 
# The front axle is steered by the angle $\delta$, so the front lateral tire force must be transformed from the wheel coordinate system to the vehicle-fixed coordinate system.
# 
# Assuming no longitudinal tire force at the front axle:
# 
# $$
# F_{xf} = 0
# $$
# 
# the transformed front-axle force components are:
# 
# $$
# F_{xf}^{veh}
# =
# -F_{yf}\sin\delta
# $$
# 
# $$
# F_{yf}^{veh}
# =
# F_{yf}\cos\delta
# $$
# 
# For the rear axle:
# 
# $$
# F_{xr}^{veh}=0
# $$
# 
# $$
# F_{yr}^{veh}=F_{yr}
# $$
# 
# These force components can then be used to calculate the total longitudinal force, total lateral force and yaw moment acting on the vehicle.

# In[36]:


def calculate_vehicle_forces(alpha_f, alpha_r, delta):

    # Tire forces in local wheel coordinates
    Fyf = -Cf * alpha_f
    Fyr = -Cr * alpha_r

    # Front axle force transformed to vehicle coordinates
    Fxf_vehicle = -Fyf * np.sin(delta)
    Fyf_vehicle =  Fyf * np.cos(delta)

    # Rear axle is aligned with vehicle x-axis
    Fxr_vehicle = 0.0
    Fyr_vehicle = Fyr

    return (
        Fxf_vehicle,
        Fyf_vehicle,
        Fxr_vehicle,
        Fyr_vehicle
    )


# ### 16.4. Full 3DOF Equations of Motion
# 
# The transformed tire forces are now used to calculate the total forces and yaw moment acting on the vehicle.
# 
# The total longitudinal force is:
# 
# $$
# \sum F_x
# =
# F_{xf}^{veh}
# +
# F_{xr}^{veh}
# $$
# 
# The total lateral force is:
# 
# $$
# \sum F_y
# =
# F_{yf}^{veh}
# +
# F_{yr}^{veh}
# $$
# 
# The yaw moment about the vehicle centre of gravity is:
# 
# $$
# \sum M_z
# =
# aF_{yf}^{veh}
# -
# bF_{yr}^{veh}
# $$
# 
# The planar 3DOF equations are:
# 
# $$
# \dot{u}
# =
# \frac{\sum F_x}{m}
# +
# vr
# $$
# 
# $$
# \dot{v}
# =
# \frac{\sum F_y}{m}
# -
# ur
# $$
# 
# $$
# \dot{r}
# =
# \frac{\sum M_z}{I_z}
# $$
# 
# These equations allow the longitudinal velocity, lateral velocity and yaw rate to evolve simultaneously.

# In[37]:


# 16.4 FULL 3DOF EQUATIONS OF MOTION

def vehicle_ode_3dof(t, state):
    u, v, r = state

    # Steering input
    delta = steering_input(t)

    # Axle slip angles
    alpha_f, alpha_r = calculate_axle_slip_angles(u, v, r, delta)

    # Tire forces in vehicle coordinates
    (Fxf_vehicle, Fyf_vehicle, Fxr_vehicle, Fyr_vehicle) = calculate_vehicle_forces(alpha_f, alpha_r, delta)

    # Total vehicle forces
    Fx_total = (Fxf_vehicle + Fxr_vehicle)

    Fy_total = (Fyf_vehicle + Fyr_vehicle)

    # Total yaw moment about CG
    Mz_total = (a * Fyf_vehicle - b * Fyr_vehicle)

    # Full planar 3DOF equations
    u_dot = (Fx_total / m + v * r)

    v_dot = (Fy_total / m - u * r)

    r_dot = (Mz_total / Iz)

    return [u_dot, v_dot, r_dot]


# ### 16.5. First 3DOF Simulation and Sanity Check
# 
# The full planar 3DOF model is now simulated using the same step-steer manoeuvre previously applied to the linear bicycle model.
# 
# The purpose of this first simulation is to verify that:
# 
# - the three-state model integrates correctly,
# - the yaw-rate and lateral-velocity response remain physically consistent,
# - the longitudinal velocity is no longer artificially fixed,
# - the new model remains close to the previous constant-speed model for small steering angles.
# 
# The reference test uses:
# 
# $$
# u_0 = 15\ \mathrm{m/s}
# $$
# 
# and:
# 
# $$
# \delta = 0.5^\circ
# $$
# 
# The first full 3DOF simulation is visualized using the three dynamic states:
# 
# - longitudinal velocity $u$,
# - lateral velocity $v$,
# - yaw rate $r$.
# 
# The main objective is to verify that the new model remains close to the previous constant-speed bicycle model for a small steering input while allowing the longitudinal velocity to evolve dynamically.

# In[38]:


# 16.5. FIRST 3DOF SIMULATION

t_3dof = np.linspace(
    0.0,
    5.0,
    501
)

sol_3dof = solve_ivp(
    vehicle_ode_3dof,
    [0.0, 5.0],
    initial_state_3dof,
    t_eval = t_3dof,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

u_3dof = sol_3dof.y[0]
v_3dof = sol_3dof.y[1]
r_3dof = sol_3dof.y[2]

print("FIRST 3DOF SIMULATION")
print("----------------------")

print(
    f"Initial longitudinal velocity: "
    f"{u_3dof[0]:.6f} m/s"
)

print(
    f"Final longitudinal velocity:   "
    f"{u_3dof[-1]:.6f} m/s"
)

print(
    f"Final lateral velocity:        "
    f"{v_3dof[-1]:.6f} m/s"
)

print(
    f"Final yaw rate:                "
    f"{np.rad2deg(r_3dof[-1]):.4f} deg/s"
)

plt.figure(figsize=(9, 6))

plt.plot(
    t_3dof,
    u_3dof
)

plt.xlabel("Time [s]")
plt.ylabel("Longitudinal velocity [m/s]")
plt.title("Longitudinal Velocity - 3DOF Model")

plt.grid(True)
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_3dof,
    v_3dof
)

plt.xlabel("Time [s]")
plt.ylabel("Lateral velocity [m/s]")
plt.title("Lateral Velocity - 3DOF Model")

plt.grid(True)
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_3dof,
    np.rad2deg(r_3dof)
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate - 3DOF Model")

plt.grid(True)
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t,
    np.rad2deg(r),
    label="Previous constant-speed model"
)

plt.plot(
    t_3dof,
    np.rad2deg(r_3dof),
    linestyle="--",
    label="Full 3DOF model"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Comparison")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 16.6. 3DOF Summary and Comparison with Previous Model
# 
# The first full planar 3DOF simulation successfully extends the previous constant-speed bicycle model.
# 
# The main observations are:
# 
# - longitudinal velocity is now a dynamic state,
# - lateral velocity and yaw rate remain consistent with the previous model,
# - the yaw-rate response of the full 3DOF model is almost identical to the constant-speed model for the small steering input used in the reference test,
# - longitudinal velocity decreases slightly during the manoeuvre because the steered front lateral tire force produces a longitudinal force component in the vehicle-fixed coordinate system,
# - the new model therefore preserves the validated lateral dynamics of the previous model while introducing longitudinal dynamics.
# 
# For the reference step-steer test:
# 
# $$
# u_0 = 15.0\ \mathrm{m/s}
# $$
# 
# and after the manoeuvre:
# 
# $$
# u \approx 14.982\ \mathrm{m/s}
# $$
# 
# while the final yaw rate is:
# 
# $$
# r \approx 4.445^\circ/\mathrm{s}
# $$
# 
# which is very close to the value obtained from the previous constant-speed model.
# 
# This provides a successful first validation of the full planar 3DOF formulation.

# In[39]:


# ==========================================
# 16.6. 3DOF SUMMARY
# ==========================================

delta_u = (
    u_3dof[-1] -
    u_3dof[0]
)

print("FULL 3DOF MODEL SUMMARY")
print("------------------------")

print(
    f"Initial longitudinal velocity: "
    f"{u_3dof[0]:.6f} m/s"
)

print(
    f"Final longitudinal velocity:   "
    f"{u_3dof[-1]:.6f} m/s"
)

print(
    f"Longitudinal velocity change:  "
    f"{delta_u:.6f} m/s"
)

print(
    f"Final lateral velocity:        "
    f"{v_3dof[-1]:.6f} m/s"
)

print(
    f"Final yaw rate:                "
    f"{np.rad2deg(r_3dof[-1]):.4f} deg/s"
)


# ## 17. Nonlinear Tire Model
# 
# The previous vehicle model uses a linear relationship between lateral tire force and slip angle:
# 
# $$
# F_y = -C_\alpha \alpha
# $$
# 
# This approximation is valid only for relatively small slip angles.
# 
# If the linear model is extrapolated to large slip angles, the predicted lateral tire force increases indefinitely, which is not physically realistic.
# 
# Real tires exhibit a nonlinear force characteristic:
# 
# - lateral force initially increases approximately linearly with slip angle,
# - the rate of force increase gradually decreases,
# - the tire approaches a maximum lateral-force capability,
# - further increases in slip angle do not produce proportional increases in lateral force.
# 
# Therefore, a nonlinear tire model is required to represent tire-force saturation.
# 
# In this stage, a simple nonlinear saturation model will be introduced before moving to more advanced tire formulations.
# 
# ### 17.1. Limitations of the Linear Tire Model
# 
# For small slip angles:
# 
# $$
# F_y \approx -C_\alpha \alpha
# $$
# 
# provides a useful approximation of tire behaviour.
# 
# However, for increasing slip angle, the linear model predicts:
# 
# $$
# |F_y| \rightarrow \infty
# \quad \text{as} \quad
# |\alpha| \rightarrow \infty
# $$
# 
# which is physically impossible.
# 
# The available lateral tire force is limited by tire-road friction and vertical load.
# 
# A nonlinear saturation function will therefore be used to retain the approximately linear behaviour around:
# 
# $$
# \alpha = 0
# $$
# 
# while limiting the force magnitude at larger slip angles.
# 
# ### 17.2. Simple Nonlinear Tire Model with Saturation
# 
# A simple nonlinear lateral tire-force model can be constructed using a hyperbolic tangent function:
# 
# $$
# F_y
# =
# -F_{y,\max}
# \tanh\left(
# \frac{C_\alpha \alpha}
# {F_{y,\max}}
# \right)
# $$
# 
# where:
# 
# - $C_\alpha$ — cornering stiffness,
# - $\alpha$ — tire slip angle,
# - $F_{y,\max}$ — maximum lateral tire-force magnitude.
# 
# For small slip angles:
# 
# $$
# \tanh(x) \approx x
# $$
# 
# therefore:
# 
# $$
# F_y
# \approx
# -C_\alpha \alpha
# $$
# 
# and the nonlinear model reproduces the linear tire behaviour around zero slip angle.
# 
# For large slip angles:
# 
# $$
# \tanh(x) \rightarrow \pm 1
# $$
# 
# therefore the lateral force approaches:
# 
# $$
# |F_y| \rightarrow F_{y,\max}
# $$
# 
# instead of increasing without limit.

# In[40]:


# 17.2 SIMPLE NONLINEAR TIRE MODEL

# Maximum lateral axle forces
Fyf_max = 4000.0 # [N]
Fyr_max = 4500.0 # [N]

def nonlinear_lateral_force(alpha, C_alpha, Fy_max):

    if Fy_max <= 1e-9:
        return 0.0

    return(-Fy_max * np.tanh(C_alpha * alpha / Fy_max))

Fyf = nonlinear_lateral_force(alpha_f, Cf, Fyf_max)

Fyr = nonlinear_lateral_force(alpha_r, Cr, Fyr_max)


# ### 17.3. Linear vs Nonlinear Tire Force Comparison
# 
# The linear and nonlinear tire models are compared over a range of slip angles.
# 
# The linear model is:
# 
# $$
# F_y = -C_\alpha \alpha
# $$
# 
# while the nonlinear model is:
# 
# $$
# F_y
# =
# -F_{y,\max}
# \tanh\left(
# \frac{C_\alpha \alpha}
# {F_{y,\max}}
# \right)
# $$
# 
# For small slip angles, both models should produce nearly identical lateral forces.
# 
# At larger slip angles, the nonlinear model gradually saturates and approaches the prescribed maximum lateral force.

# In[41]:


# 17.3 LINEAR VS NONLINEAR TIRE FORCE

# Slip-ange range
alpha_range_deg = np.linspace(-15.0, 15.0, 301)

alpha_range = np.deg2rad(alpha_range_deg)

# Front axle forces
Fyf_linear = (-Cf * alpha_range)

Fyf_nonlinear = nonlinear_lateral_force(alpha_range, Cf, Fyf_max)

# Rear axle forces
Fyr_linear = (-Cr * alpha_range)

Fyr_nonlinear = nonlinear_lateral_force(alpha_range, Cr, Fyr_max)

plt.figure(figsize=(9, 6))

plt.plot(
    alpha_range_deg,
    Fyf_linear,
    label="Linear"
)

plt.plot(
    alpha_range_deg,
    Fyf_nonlinear,
    label="Nonlinear"
)

plt.axhline(
    Fyf_max,
    linestyle="--",
    label="Force limit"
)

plt.axhline(
    -Fyf_max,
    linestyle="--"
)

plt.xlabel("Front slip angle [deg]")
plt.ylabel("Front lateral force [N]")
plt.title("Front Axle Lateral Force vs Slip Angle")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    alpha_range_deg,
    Fyr_linear,
    label="Linear"
)

plt.plot(
    alpha_range_deg,
    Fyr_nonlinear,
    label="Nonlinear"
)

plt.axhline(
    Fyr_max,
    linestyle="--",
    label="Force limit"
)

plt.axhline(
    -Fyr_max,
    linestyle="--"
)

plt.xlabel("Rear slip angle [deg]")
plt.ylabel("Rear lateral force [N]")
plt.title("Rear Axle Lateral Force vs Slip Angle")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 17.4. Nonlinear Tire Model in the 3DOF Vehicle
# 
# The nonlinear tire model can now replace the linear lateral-force relation in the full 3DOF vehicle model.
# 
# The vehicle equations of motion remain unchanged.
# 
# Only the tire-force calculation is modified:
# 
# $$
# F_{yf}
# =
# -F_{yf,\max}
# \tanh\left(
# \frac{C_f\alpha_f}
# {F_{yf,\max}}
# \right)
# $$
# 
# $$
# F_{yr}
# =
# -F_{yr,\max}
# \tanh\left(
# \frac{C_r\alpha_r}
# {F_{yr,\max}}
# \right)
# $$
# 
# The calculated tire forces are then transformed into the vehicle-fixed coordinate system in the same way as before.
# 
# For small steering inputs, the nonlinear model should produce a response very similar to the previous linear model.
# 
# For larger steering inputs, differences should become increasingly visible as the tire forces approach saturation.

# In[42]:


# 17.4 NONLINEAR TIRE MODEL IN THE 3DOF VEHICLE

def calculate_vehicle_forces_nonlinear(alpha_f, alpha_r, delta):
    Fyf = nonlinear_lateral_force(alpha_f, Cf, Fyf_max)

    Fyr = nonlinear_lateral_force(alpha_r, Cr, Fyr_max)

    Fxf_vehicle = (-Fyf * np.sin(delta))

    Fyf_vehicle = (Fyf * np.cos(delta))

    Fxr_vehicle = 0.0
    Fyr_vehicle = Fyr

    return(Fxf_vehicle, Fyf_vehicle, Fxr_vehicle, Fyr_vehicle)

def vehicle_ode_3dof_nonlinear(t, state):
    u, v, r = state

    delta = steering_input(t)

    alpha_f, alpha_r = calculate_axle_slip_angles(u, v, r, delta)

    (Fxf_vehicle, Fyf_vehicle, Fxr_vehicle, Fyr_vehicle) = calculate_vehicle_forces_nonlinear(alpha_f, alpha_r, delta)

    Fx_total = (Fxf_vehicle + Fxr_vehicle)

    Fy_total = (Fyf_vehicle + Fyr_vehicle)

    Mz_total = (a * Fyf_vehicle - b * Fyr_vehicle)

    u_dot = (Fx_total / m + v * r)

    v_dot = (Fy_total / m - u * r)

    r_dot = (Mz_total / Iz)

    return [u_dot, v_dot, r_dot]

t_nonlinear = np.linspace(
    0.0,
    5.0,
    501
)

sol_3dof_nonlinear = solve_ivp(
    vehicle_ode_3dof_nonlinear,
    [0.0, 5.0],
    initial_state_3dof,
    t_eval=t_nonlinear,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

u_3dof_nonlinear = sol_3dof_nonlinear.y[0]
v_3dof_nonlinear = sol_3dof_nonlinear.y[1]
r_3dof_nonlinear = sol_3dof_nonlinear.y[2]

plt.figure(figsize=(9, 6))

plt.plot(
    t_3dof,
    np.rad2deg(r_3dof),
    label="Linear tire model"
)

plt.plot(
    t_nonlinear,
    np.rad2deg(r_3dof_nonlinear),
    linestyle="--",
    label="Nonlinear tire model"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Comparison - Small Step Steer")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

print("SMALL STEP STEER COMPARISON")
print("---------------------------")

print(
    f"Linear final yaw rate:     "
    f"{np.rad2deg(r_3dof[-1]):.4f} deg/s"
)

print(
    f"Nonlinear final yaw rate:  "
    f"{np.rad2deg(r_3dof_nonlinear[-1]):.4f} deg/s"
)

def large_step_steering_input(t):
    if t < 1.0:
        return 0.0
    return np.deg2rad(5.0)

def vehicle_ode_3dof_large_step_linear(t, state):
    u, v, r = state

    delta = large_step_steering_input(t)

    alpha_f, alpha_r = calculate_axle_slip_angles(u, v, r, delta)

    (Fxf_vehicle, Fyf_vehicle, Fxr_vehicle, Fyr_vehicle) = calculate_vehicle_forces(alpha_f, alpha_r, delta)

    Fx_total = Fxf_vehicle + Fxr_vehicle
    Fy_total = Fyf_vehicle + Fyr_vehicle

    Mz_total = (a * Fyf_vehicle - b * Fyr_vehicle)

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

def vehicle_ode_3dof_large_step_nonlinear(t, state):
    u, v, r = state

    delta = large_step_steering_input(t)

    alpha_f, alpha_r = calculate_axle_slip_angles(u, v, r, delta)

    (Fxf_vehicle, Fyf_vehicle, Fxr_vehicle, Fyr_vehicle) = calculate_vehicle_forces_nonlinear(alpha_f, alpha_r, delta)

    Fx_total = Fxf_vehicle + Fxr_vehicle
    Fy_total = Fyf_vehicle + Fyr_vehicle

    Mz_total = (a * Fyf_vehicle - b * Fyr_vehicle)

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

t_large_step = np.linspace(0.0, 5.0, 501)

sol_large_linear = solve_ivp(
    vehicle_ode_3dof_large_step_linear,
    [0.0, 5.0],
    initial_state_3dof,
    t_eval=t_large_step,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

sol_large_nonlinear = solve_ivp(
    vehicle_ode_3dof_large_step_nonlinear,
    [0.0, 5.0],
    initial_state_3dof,
    t_eval=t_large_step,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

u_large_linear = sol_large_linear.y[0]
v_large_linear = sol_large_linear.y[1]
r_large_linear = sol_large_linear.y[2]

u_large_nonlinear = sol_large_nonlinear.y[0]
v_large_nonlinear = sol_large_nonlinear.y[1]
r_large_nonlinear = sol_large_nonlinear.y[2]

plt.figure(figsize=(9, 6))

plt.plot(
    t_large_step,
    np.rad2deg(r_large_linear),
    label="Linear tire model"
)

plt.plot(
    t_large_step,
    np.rad2deg(r_large_nonlinear),
    linestyle="--",
    label="Nonlinear tire model"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Comparison - Large Step Steer")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_large_step,
    v_large_linear,
    label="Linear tire model"
)

plt.plot(
    t_large_step,
    v_large_nonlinear,
    linestyle="--",
    label="Nonlinear tire model"
)

plt.xlabel("Time [s]")
plt.ylabel("Lateral velocity [m/s]")
plt.title("Lateral Velocity Comparison - Large Step Steer")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

alpha_f_large = np.zeros_like(t_large_step)
alpha_r_large = np.zeros_like(t_large_step)

for i in range(len(t_large_step)):
    delta = large_step_steering_input(
        t_large_step[i]
    )

    alpha_f_large[i], alpha_r_large[i] = (
        calculate_axle_slip_angles(
            u_large_nonlinear[i],
            v_large_nonlinear[i],
            r_large_nonlinear[i],
            delta
        )
    )

plt.figure(figsize=(9, 6))

plt.plot(
    t_large_step,
    np.rad2deg(alpha_f_large),
    label="Front slip angle"
)

plt.plot(
    t_large_step,
    np.rad2deg(alpha_r_large),
    label="Rear slip angle"
)

plt.xlabel("Time [s]")
plt.ylabel("Slip angle [deg]")
plt.title("Slip Angles - Nonlinear Large Step Steer")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 17.5. Nonlinear Tire Model Summary
# 
# The linear tire model was replaced by a simple nonlinear saturation model:
# 
# $$
# F_y
# =
# -F_{y,\max}
# \tanh\left(
# \frac{C_\alpha \alpha}
# {F_{y,\max}}
# \right)
# $$
# 
# The nonlinear formulation preserves the approximately linear tire behaviour at small slip angles while preventing the lateral force from increasing indefinitely.
# 
# The main observations are:
# 
# - for small steering inputs, the linear and nonlinear vehicle responses are almost identical,
# - larger steering inputs generate larger slip angles and expose the nonlinear tire behaviour,
# - the front axle experiences an immediate slip-angle transient after a step-steer input,
# - tire-force saturation reduces the available lateral force compared with the linear model,
# - the nonlinear model therefore produces a more physically realistic response at larger slip angles.
# 
# For the 5 deg step-steer test, the front slip angle initially reaches approximately:
# 
# $$
# \alpha_f \approx -5^\circ
# $$
# 
# before rapidly decreasing toward approximately:
# 
# $$
# \alpha_f \approx -2.5^\circ
# $$
# 
# The rear slip angle develops more gradually because the rear wheels are not directly steered.
# 
# This nonlinear tire model provides a simple first representation of tire-force saturation while remaining computationally inexpensive and easy to integrate into the 3DOF vehicle model.

# ## 18. Four-Wheel 3DOF Vehicle Model
# 
# The previous 3DOF model represents the front and rear axles using one equivalent tire per axle.
# 
# This bicycle-model approximation is useful for studying basic lateral vehicle dynamics, but it cannot represent differences between the left and right wheels.
# 
# The vehicle model is therefore extended to four individual tire contact points:
# 
# - front-left,
# - front-right,
# - rear-left,
# - rear-right.
# 
# The vehicle body still has three dynamic degrees of freedom:
# 
# $$
# \mathbf{x}
# =
# \begin{bmatrix}
# u \\
# v \\
# r
# \end{bmatrix}
# $$
# 
# but the tire kinematics and forces are now calculated separately for each wheel.
# 
# ### 18.1. Four-Wheel Model Geometry
# 
# The center of gravity is used as the origin of the vehicle-fixed coordinate system.
# 
# The wheel positions relative to the center of gravity are:
# 
# $$
# FL:
# \left(
# a,\,
# +\frac{t_f}{2}
# \right)
# $$
# 
# $$
# FR:
# \left(
# a,\,
# -\frac{t_f}{2}
# \right)
# $$
# 
# $$
# RL:
# \left(
# -b,\,
# +\frac{t_r}{2}
# \right)
# $$
# 
# $$
# RR:
# \left(
# -b,\,
# -\frac{t_r}{2}
# \right)
# $$
# 
# where:
# 
# - $a$ — distance from CG to the front axle,
# - $b$ — distance from CG to the rear axle,
# - $t_f$ — front track width,
# - $t_r$ — rear track width.

# In[43]:


# 18.1 FOUR-WHEEL MODEL GEOMETRY

tf = 1.20   # Front track width [m]
tr = 1.20   # Rear track width [m]


# ### 18.2. Wheel Velocities and Slip Angles
# 
# For a rigid body moving in planar motion, the velocity at any point of the vehicle is:
# 
# $$
# \mathbf{v}_P
# =
# \mathbf{v}_{CG}
# +
# \boldsymbol{\omega}
# \times
# \mathbf{r}_P
# $$
# 
# where:
# 
# $$
# \mathbf{v}_{CG}
# =
# \begin{bmatrix}
# u \\
# v \\
# 0
# \end{bmatrix}
# $$
# 
# and:
# 
# $$
# \boldsymbol{\omega}
# =
# \begin{bmatrix}
# 0 \\
# 0 \\
# r
# \end{bmatrix}
# $$
# 
# For a wheel located at:
# 
# $$
# \mathbf{r}_P
# =
# \begin{bmatrix}
# x_P \\
# y_P \\
# 0
# \end{bmatrix}
# $$
# 
# the local vehicle-fixed velocity components are:
# 
# $$
# u_P = u-r y_P
# $$
# 
# $$
# v_P = v+r x_P
# $$
# 
# Using the wheel positions defined previously:
# 
# For the front-left wheel:
# 
# $$
# u_{FL}
# =
# u-r\frac{t_f}{2}
# $$
# 
# $$
# v_{FL}
# =
# v+ar
# $$
# 
# For the front-right wheel:
# 
# $$
# u_{FR}
# =
# u+r\frac{t_f}{2}
# $$
# 
# $$
# v_{FR}
# =
# v+ar
# $$
# 
# For the rear-left wheel:
# 
# $$
# u_{RL}
# =
# u-r\frac{t_r}{2}
# $$
# 
# $$
# v_{RL}
# =
# v-br
# $$
# 
# For the rear-right wheel:
# 
# $$
# u_{RR}
# =
# u+r\frac{t_r}{2}
# $$
# 
# $$
# v_{RR}
# =
# v-br
# $$
# 
# The individual wheel slip angles are therefore:
# 
# $$
# \alpha_{FL}
# =
# \operatorname{atan2}
# \left(
# v_{FL},
# u_{FL}
# \right)
# -\delta
# $$
# 
# $$
# \alpha_{FR}
# =
# \operatorname{atan2}
# \left(
# v_{FR},
# u_{FR}
# \right)
# -\delta
# $$
# 
# $$
# \alpha_{RL}
# =
# \operatorname{atan2}
# \left(
# v_{RL},
# u_{RL}
# \right)
# $$
# 
# $$
# \alpha_{RR}
# =
# \operatorname{atan2}
# \left(
# v_{RR},
# u_{RR}
# \right)
# $$
# 
# Unlike the bicycle model, the left and right wheels can now develop different slip angles because their local longitudinal velocities are different during yaw motion.

# In[44]:


# 18.2 WHEEL VELOCITIES AND SLIP ANGLES

def calculate_wheel_slip_angles(u, v, r, delta):

    # Front-left wheel
    u_fl = u - r * tf / 2.0
    v_fl = v + a * r

    # Front-right wheel
    u_fr = u + r * tf / 2.0
    v_fr = v + a * r

    # Rear-left wheel
    u_rl = u - r * tr / 2.0
    v_rl = v - b * r

    # Rear-right wheel
    u_rr = u + r * tr / 2.0
    v_rr = v - b * r

    alpha_fl = (np.arctan2(v_fl, u_fl) - delta)

    alpha_fr = (np.arctan2(v_fr, u_fr) - delta)

    alpha_rl = np.arctan2(v_rl, u_rl)

    alpha_rr = np.arctan2(v_rr, u_rr)

    return(alpha_fl, alpha_fr, alpha_rl, alpha_rr)

alpha_fl, alpha_fr, alpha_rl, alpha_rr = (
    calculate_wheel_slip_angles(
            u=15.0,
            v=0.0,
            r=0.0,
            delta=np.deg2rad(5.0)
    )
)

print("FL:", np.rad2deg(alpha_fl))
print("FR:", np.rad2deg(alpha_fr))
print("RL:", np.rad2deg(alpha_rl))
print("RR:", np.rad2deg(alpha_rr))


# ### 18.3. Per-Wheel Tire Forces
# 
# The previous bicycle model used equivalent axle tire properties.
# 
# In the four-wheel model, the front and rear axle properties are distributed between the individual left and right wheels.
# 
# Assuming equal static loading between the left and right wheels:
# 
# $$
# C_{f,wheel}
# =
# \frac{C_f}{2}
# $$
# 
# $$
# C_{r,wheel}
# =
# \frac{C_r}{2}
# $$
# 
# The maximum lateral-force capability is also initially divided equally:
# 
# $$
# F_{yf,\max,wheel}
# =
# \frac{F_{yf,\max}}{2}
# $$
# 
# $$
# F_{yr,\max,wheel}
# =
# \frac{F_{yr,\max}}{2}
# $$
# 
# This is a temporary simplification.
# 
# Later, when load transfer is introduced, each wheel will receive its own vertical load and therefore its own lateral-force capability.

# In[45]:


# 18.3 PER-WHEEL TIRE FORCES

Cf_wheel = Cf / 2.0
Cr_wheel = Cr / 2.0

Fyf_max_wheel = Fyf_max / 2.0
Fyr_max_wheel = Fyr_max / 2.0

def calculate_four_wheel_tire_forces(
    alpha_fl,
    alpha_fr,
    alpha_rl,
    alpha_rr
):
    Fy_fl = nonlinear_lateral_force(
        alpha_fl,
        Cf_wheel,
        Fyf_max_wheel
    )

    Fy_fr = nonlinear_lateral_force(
        alpha_fr,
        Cf_wheel,
        Fyf_max_wheel
    )

    Fy_rl = nonlinear_lateral_force(
        alpha_rl,
        Cr_wheel,
        Fyr_max_wheel
    )

    Fy_rr = nonlinear_lateral_force(
        alpha_rr,
        Cr_wheel,
        Fyr_max_wheel
    )

    return (
        Fy_fl,
        Fy_fr,
        Fy_rl,
        Fy_rr
    )


# ### 18.4. Force Transformation and Yaw Moment
# 
# The tire forces must be expressed in the vehicle-fixed coordinate system before they can be summed.
# 
# For the steered front wheels, the local lateral tire force is transformed as:
# 
# $$
# F_x = -F_y^{wheel}\sin\delta
# $$
# 
# $$
# F_y = F_y^{wheel}\cos\delta
# $$
# 
# For the rear wheels, the wheel coordinate system is aligned with the vehicle coordinate system:
# 
# $$
# F_x = 0
# $$
# 
# $$
# F_y = F_y^{wheel}
# $$
# 
# The total vehicle forces are:
# 
# $$
# F_{x,total}
# =
# \sum_i F_{x,i}
# $$
# 
# $$
# F_{y,total}
# =
# \sum_i F_{y,i}
# $$
# 
# The yaw moment generated by each wheel is calculated from:
# 
# $$
# M_{z,i}
# =
# x_iF_{y,i}
# -
# y_iF_{x,i}
# $$
# 
# Therefore, the total yaw moment is:
# 
# $$
# M_{z,total}
# =
# \sum_i
# \left(
# x_iF_{y,i}
# -
# y_iF_{x,i}
# \right)
# $$

# In[46]:


# 18.4 FORCE TRANSFORMATION AND YAW MOMENT

def transform_four_wheel_forces(Fy_fl, Fy_fr, Fy_rl, Fy_rr, delta):
    # Front-left
    Fx_fl_vehicle = -Fy_fl * np.sin(delta)
    Fy_fl_vehicle = Fy_fl * np.cos(delta)

    # Front-right
    Fx_fr_vehicle = -Fy_fr * np.sin(delta)
    Fy_fr_vehicle = Fy_fr * np.cos(delta)

    # Rear-left
    Fx_rl_vehicle = 0.0
    Fy_rl_vehicle = Fy_rl

    # Rear-right
    Fx_rr_vehicle = 0.0
    Fy_rr_vehicle = Fy_rr

    return (
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    )

def calculate_four_wheel_force_sums(Fx_fl, Fy_fl, Fx_fr, Fy_fr, Fx_rl, Fy_rl, Fx_rr, Fy_rr):
    Fx_total = (Fx_fl + Fx_fr + Fx_rl + Fx_rr)

    Fy_total = (Fy_fl + Fy_fr + Fy_rl + Fy_rr)

    Mz_fl = (a * Fy_fl - (tf / 2.0) * Fx_fl)

    Mz_fr = (a * Fy_fr + (tf / 2.0) * Fx_fr)

    Mz_rl = (-b * Fy_rl - (tr / 2.0) * Fx_rl)

    Mz_rr = (-b * Fy_rr + (tr / 2.0) * Fx_rr)

    Mz_total = (Mz_fl + Mz_fr + Mz_rl + Mz_rr)

    return (Fx_total, Fy_total, Mz_total)


# ### 18.5. Four-Wheel 3DOF Simulation
# 
# The four-wheel vehicle model retains the same three body degrees of freedom:
# 
# $$
# \mathbf{x}
# =
# \begin{bmatrix}
# u \\
# v \\
# r
# \end{bmatrix}
# $$
# 
# However, the tire kinematics and forces are now evaluated separately for all four wheels.
# 
# At each integration step:
# 
# 1. the steering input is calculated,
# 2. the local wheel velocities are determined,
# 3. individual wheel slip angles are calculated,
# 4. nonlinear lateral tire forces are evaluated,
# 5. front-wheel forces are transformed into the vehicle-fixed coordinate system,
# 6. all forces and yaw moments are summed,
# 7. the 3DOF equations of motion are integrated.
# 
# The equations of motion remain:
# 
# $$
# \dot u
# =
# \frac{F_{x,total}}{m}
# +
# vr
# $$
# 
# $$
# \dot v
# =
# \frac{F_{y,total}}{m}
# -
# ur
# $$
# 
# $$
# \dot r
# =
# \frac{M_{z,total}}{I_z}
# $$

# In[47]:


# 18.5. FOUR-WHEEL 3DOF SIMULATION

def vehicle_ode_four_wheel_3dof(t, state):
    u, v, r = state

    delta = steering_input(t)

    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    (Fy_fl, Fy_fr, Fy_rl, Fy_rr) = calculate_four_wheel_tire_forces(alpha_fl, alpha_fr, alpha_rl, alpha_rr)

    (Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle) =  transform_four_wheel_forces(Fy_fl, Fy_fr, Fy_rl, Fy_rr, delta)

    (Fx_total, Fy_total, Mz_total) = calculate_four_wheel_force_sums(Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle)

    u_dot = (Fx_total / m + v * r)
    v_dot = (Fy_total / m - u * r)
    r_dot = (Mz_total / Iz)

    return [u_dot, v_dot, r_dot]

t_four_wheel = np.linspace(0.0, 5.0, 501)

sol_four_wheel = solve_ivp(
    vehicle_ode_four_wheel_3dof,
    [0.0, 5.0],
    initial_state_3dof,
    t_eval=t_four_wheel,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

u_four_wheel = sol_four_wheel.y[0]
v_four_wheel = sol_four_wheel.y[1]
r_four_wheel = sol_four_wheel.y[2]

plt.figure(figsize=(9, 6))

plt.plot(
    t_nonlinear,
    np.rad2deg(r_3dof_nonlinear),
    label="Nonlinear bicycle model"
)

plt.plot(
    t_four_wheel,
    np.rad2deg(r_four_wheel),
    linestyle="--",
    label="Four-wheel 3DOF model"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Comparison - Bicycle vs Four-Wheel")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

print("FOUR-WHEEL 3DOF SUMMARY")
print("-----------------------")

print(
    f"Final longitudinal velocity: "
    f"{u_four_wheel[-1]:.6f} m/s"
)

print(
    f"Final lateral velocity:      "
    f"{v_four_wheel[-1]:.6f} m/s"
)

print(
    f"Final yaw rate:              "
    f"{np.rad2deg(r_four_wheel[-1]):.4f} deg/s"
)


# ### 18.6. Four-Wheel Model Summary
# 
# The nonlinear bicycle model was successfully extended to a four-wheel 3DOF vehicle model.
# 
# The vehicle body still contains three dynamic states:
# 
# $$
# \mathbf{x}
# =
# \begin{bmatrix}
# u \\
# v \\
# r
# \end{bmatrix}
# $$
# 
# but the tire kinematics and forces are now calculated independently for:
# 
# $$
# FL,\quad FR,\quad RL,\quad RR
# $$
# 
# The main improvements are:
# 
# - individual wheel positions are included,
# - each wheel has its own local longitudinal and lateral velocity,
# - individual wheel slip angles are calculated,
# - lateral tire forces are evaluated separately for each wheel,
# - front tire forces are transformed from wheel coordinates to vehicle coordinates,
# - yaw moments are calculated from the actual position of each tire contact point.
# 
# For the small step-steer validation case, the four-wheel model produces almost the same yaw-rate response as the nonlinear bicycle model.
# 
# This is expected because the current four-wheel model uses symmetric left-right tire properties and does not yet include lateral load transfer.
# 
# The four-wheel formulation therefore preserves the previously validated vehicle response while providing the structure required for per-wheel vertical loads and load-transfer effects.

# ## 19. Load Transfer and Per-Wheel Vertical Loads
# 
# ### 19.1. Static Vertical Loads
# The previous four-wheel model assumes identical tire properties on the left and right sides of each axle.
# 
# In reality, tire vertical loads change during vehicle manoeuvres.
# 
# During cornering, lateral acceleration transfers vertical load from the inside wheels to the outside wheels.
# 
# Therefore, the four individual tire vertical loads:
# 
# $$
# F_{z,FL},\quad
# F_{z,FR},\quad
# F_{z,RL},\quad
# F_{z,RR}
# $$
# 
# must be calculated separately.
# 
# The first step is to determine the static vertical load distribution.

# In[48]:


# 19.1 STATIC VERTICAL LOADS

g = 9.81 # [m/s^2]

Fz_front_static = (m * g * b / L)

Fz_rear_static = (m * g * a / L)

Fz_fl_static = (Fz_front_static / 2.0)

Fz_fr_static = (Fz_front_static / 2.0)

Fz_rl_static = (Fz_rear_static / 2.0)

Fz_rr_static = (Fz_rear_static / 2.0)

print("STATIC VERTICAL LOADS")
print("---------------------")

print(
    f"Front axle: "
    f"{Fz_front_static:.2f} N"
)

print(
    f"Rear axle:  "
    f"{Fz_rear_static:.2f} N"
)

print()

print(
    f"FL: {Fz_fl_static:.2f} N"
)

print(
    f"FR: {Fz_fr_static:.2f} N"
)

print(
    f"RL: {Fz_rl_static:.2f} N"
)

print(
    f"RR: {Fz_rr_static:.2f} N"
)

print()

print(
    f"Total: "
    f"{Fz_fl_static + Fz_fr_static + Fz_rl_static + Fz_rr_static:.2f} N"
)

print(
    f"Vehicle weight: "
    f"{m * g:.2f} N"
)



# ### 19.2. Lateral Load Transfer
# 
# During cornering, lateral acceleration produces a roll moment about the vehicle longitudinal axis.
# 
# A simplified total roll moment can be written as:
# 
# $$
# M_{roll}
# =
# m a_y h_{CG}
# $$
# 
# where:
# 
# - $m$ — vehicle mass,
# - $a_y$ — lateral acceleration,
# - $h_{CG}$ — center-of-gravity height.
# 
# The resulting lateral load transfer moves vertical load from the inside wheels to the outside wheels.
# 
# In the present simplified model, the total roll moment is distributed between the front and rear axles in proportion to the static axle load distribution:
# 
# $$
# \lambda_f
# =
# \frac{b}{L}
# $$
# 
# $$
# \lambda_r
# =
# \frac{a}{L}
# $$
# 
# Therefore:
# 
# $$
# M_{roll,f}
# =
# \lambda_f M_{roll}
# $$
# 
# $$
# M_{roll,r}
# =
# \lambda_r M_{roll}
# $$
# 
# The load transferred at each axle is then:
# 
# $$
# \Delta F_{z,f}
# =
# \frac{M_{roll,f}}{t_f}
# $$
# 
# $$
# \Delta F_{z,r}
# =
# \frac{M_{roll,r}}{t_r}
# $$
# 
# For a positive lateral acceleration, corresponding to a left-hand turn in the adopted sign convention, the right-hand wheels are the outside wheels.
# 
# Therefore:
# 
# $$
# F_{z,FL}
# =
# F_{z,FL,0}
# -
# \Delta F_{z,f}
# $$
# 
# $$
# F_{z,FR}
# =
# F_{z,FR,0}
# +
# \Delta F_{z,f}
# $$
# 
# $$
# F_{z,RL}
# =
# F_{z,RL,0}
# -
# \Delta F_{z,r}
# $$
# 
# $$
# F_{z,RR}
# =
# F_{z,RR,0}
# +
# \Delta F_{z,r}
# $$
# 
# For negative lateral acceleration, the signs reverse automatically.

# In[49]:


# 19.2 LATERAL LOAD TRANSFER

h_cg = 0.30     # Center-of-gravity height [m]

front_load_fraction = b / L
rear_load_fraction = a / L

def calculate_lateral_load_transfer(ay):
    roll_moment_total = (m* ay * h_cg)

    roll_moment_front = (front_load_fraction * roll_moment_total)

    roll_moment_rear = (rear_load_fraction * roll_moment_total)

    delta_Fz_front = (roll_moment_front / tf)

    delta_Fz_rear = (roll_moment_rear / tr)

    return (delta_Fz_front, delta_Fz_rear)

delta_Fz_front_1g, delta_Fz_rear_1g = (calculate_lateral_load_transfer(g))

delta_Fz_front_1g, delta_Fz_rear_1g = (
    calculate_lateral_load_transfer(g)
)

print("LATERAL LOAD TRANSFER AT 1g")
print("---------------------------")

print(
    f"Front axle transfer: "
    f"{delta_Fz_front_1g:.2f} N"
)

print(
    f"Rear axle transfer:  "
    f"{delta_Fz_rear_1g:.2f} N"
)


# ### 19.3. Per-Wheel Vertical Loads
# 
# The lateral load-transfer values can now be used to calculate the vertical load acting on each individual tire.
# 
# For positive lateral acceleration, the right-hand wheels are the outside wheels:
# 
# $$
# F_{z,FL}
# =
# F_{z,FL,0}
# -
# \Delta F_{z,f}
# $$
# 
# $$
# F_{z,FR}
# =
# F_{z,FR,0}
# +
# \Delta F_{z,f}
# $$
# 
# $$
# F_{z,RL}
# =
# F_{z,RL,0}
# -
# \Delta F_{z,r}
# $$
# 
# $$
# F_{z,RR}
# =
# F_{z,RR,0}
# +
# \Delta F_{z,r}
# $$
# 
# For negative lateral acceleration, the sign of the calculated load transfer reverses automatically.
# 
# The total vertical load remains equal to the vehicle weight:
# 
# $$
# F_{z,FL}
# +
# F_{z,FR}
# +
# F_{z,RL}
# +
# F_{z,RR}
# =
# mg
# $$

# In[50]:


# 19.3 PER-WHEEL VERTICAL LOADS

def calculate_wheel_vertical_loads(ay):
    (delta_Fz_front, delta_Fz_rear) = calculate_lateral_load_transfer(ay)

    Fz_fl = (Fz_fl_static - delta_Fz_front)
    Fz_fr = (Fz_fr_static + delta_Fz_front)
    Fz_rl = (Fz_rl_static - delta_Fz_rear)
    Fz_rr = (Fz_rr_static + delta_Fz_rear)

    return (Fz_fl, Fz_fr, Fz_rl, Fz_rr)

(Fz_fl_1g, Fz_fr_1g, Fz_rl_1g, Fz_rr_1g) = calculate_wheel_vertical_loads(g)

print("PER-WHEEL VERTICAL LOADS AT 1g")
print("------------------------------")

print(f"FL: {Fz_fl_1g:.2f} N")
print(f"FR: {Fz_fr_1g:.2f} N")
print(f"RL: {Fz_rl_1g:.2f} N")
print(f"RR: {Fz_rr_1g:.2f} N")

print()

print(
    f"Total: "
    f"{Fz_fl_1g + Fz_fr_1g + Fz_rl_1g + Fz_rr_1g:.2f} N"
)


# ### 19.4. Load-Sensitive Tire Force Limits
# 
# The maximum lateral force available at each tire depends on the vertical load acting on that tire.
# 
# A simple friction-based approximation is:
# 
# $$
# F_{y,\max}
# =
# \mu F_z
# $$
# 
# where:
# 
# - $\mu$ — tire-road friction coefficient,
# - $F_z$ — current tire vertical load.
# 
# Therefore, the four tire-force limits become:
# 
# $$
# F_{y,\max,FL}
# =
# \mu F_{z,FL}
# $$
# 
# $$
# F_{y,\max,FR}
# =
# \mu F_{z,FR}
# $$
# 
# $$
# F_{y,\max,RL}
# =
# \mu F_{z,RL}
# $$
# 
# $$
# F_{y,\max,RR}
# =
# \mu F_{z,RR}
# $$
# 
# In the current simplified model, a constant friction coefficient is used.
# 
# This means that the available lateral force changes dynamically with wheel load, while more advanced tire load-sensitivity effects are not yet included.

# In[51]:


# 19.4 LOAD-SENSITIVE TIRE FORCE LIMITS

mu = 1.60

# Static tire-force limits for no-load-transfer baseline

Fy_max_fl_static = mu * Fz_fl_static
Fy_max_fr_static = mu * Fz_fr_static
Fy_max_rl_static = mu * Fz_rl_static
Fy_max_rr_static = mu * Fz_rr_static

def calculate_tire_force_limits(Fz_fl, Fz_fr, Fz_rl, Fz_rr):
    Fy_max_fl = mu * Fz_fl
    Fy_max_fr = mu * Fz_fr
    Fy_max_rl = mu * Fz_rl
    Fy_max_rr = mu * Fz_rr

    return (Fy_max_fl, Fy_max_fr, Fy_max_rl, Fy_max_rr)

(Fy_max_fl_1g, Fy_max_fr_1g, Fy_max_rl_1g, Fy_max_rr_1g) = calculate_tire_force_limits(Fz_fl_1g, Fz_fr_1g, Fz_rl_1g, Fz_rr_1g)

print("TIRE FORCE LIMITS AT 1g")
print("-----------------------")

print(
    f"FL: {Fy_max_fl_1g:.2f} N"
)

print(
    f"FR: {Fy_max_fr_1g:.2f} N"
)

print(
    f"RL: {Fy_max_rl_1g:.2f} N"
)

print(
    f"RR: {Fy_max_rr_1g:.2f} N"
)


# ### 19.5. Four-Wheel 3DOF with Load Transfer
# 
# The per-wheel vertical-load model can now be coupled with the four-wheel 3DOF vehicle model.
# 
# At each integration step:
# 
# 1. lateral acceleration is estimated,
# 2. lateral load transfer is calculated,
# 3. individual wheel vertical loads are determined,
# 4. individual lateral-force limits are calculated,
# 5. nonlinear tire forces are evaluated using the current force limits,
# 6. the resulting vehicle forces and yaw moment are calculated,
# 7. the 3DOF equations of motion are integrated.
# 
# For the first implementation, lateral acceleration is approximated using:
# 
# $$
# a_y \approx ur
# $$
# 
# This corresponds to the quasi-steady component of lateral acceleration.
# 
# A more tightly coupled calculation can later determine lateral acceleration directly from the tire forces.

# In[52]:


# 19.5 FOUR-WHEEL 3DOF WITH LOAD TRANSFER

def calculate_four_wheel_tire_forces_load_transfer(alpha_fl, alpha_fr, alpha_rl, alpha_rr, Fy_max_fl, Fy_max_fr, Fy_max_rl, Fy_max_rr):
    Fy_fl = nonlinear_lateral_force(alpha_fl, Cf_wheel, Fy_max_fl)
    Fy_fr = nonlinear_lateral_force(alpha_fr, Cf_wheel, Fy_max_fr)
    Fy_rl = nonlinear_lateral_force(alpha_rl, Cr_wheel, Fy_max_rl)
    Fy_rr = nonlinear_lateral_force(alpha_rr, Cr_wheel, Fy_max_rr)

    return (Fy_fl, Fy_fr, Fy_rl, Fy_rr)

def calculate_four_wheel_tire_forces_static_limits(alpha_fl, alpha_fr, alpha_rl, alpha_rr):
    Fy_fl = nonlinear_lateral_force(alpha_fl, Cf_wheel, Fy_max_fl_static)

    Fy_fr = nonlinear_lateral_force(alpha_fr, Cf_wheel, Fy_max_fr_static)

    Fy_rl = nonlinear_lateral_force(alpha_rl, Cr_wheel, Fy_max_rl_static)

    Fy_rr = nonlinear_lateral_force(alpha_rr, Cr_wheel, Fy_max_rr_static)

    return (Fy_fl, Fy_fr, Fy_rl, Fy_rr)

def vehicle_ode_four_wheel_static_limits(t, state):
    u, v, r = state

    delta = steering_input(t)

    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    (Fy_fl, Fy_fr, Fy_rl, Fy_rr) = calculate_four_wheel_tire_forces_static_limits(alpha_fl, alpha_fr, alpha_rl, alpha_rr)

    (Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle) = transform_four_wheel_forces(Fy_fl, Fy_fr, Fy_rl, Fy_rr, delta)

    (Fx_total, Fy_total, Mz_total) = calculate_four_wheel_force_sums(Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle)

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

def vehicle_ode_four_wheel_load_transfer(t, state):
    u, v, r = state

    delta = steering_input(t)

    # Approximate lateral acceleration
    ay_estimate = u * r

    # Per-wheel vertical loads
    (Fz_fl, Fz_fr, Fz_rl, Fz_rr) = calculate_wheel_vertical_loads(ay_estimate)

    # Prevent negative vertical loads
    Fz_fl = max(Fz_fl, 0.0)
    Fz_fr = max(Fz_fr, 0.0)
    Fz_rl = max(Fz_rl, 0.0)
    Fz_rr = max(Fz_rr, 0.0)

    # Per-wheel lateral force limits
    (Fy_max_fl, Fy_max_fr, Fy_max_rl, Fy_max_rr) = calculate_tire_force_limits(Fz_fl, Fz_fr, Fz_rl, Fz_rr)

    # Wheel slip angles
    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    # Tire forces
    (Fy_fl, Fy_fr, Fy_rl, Fy_rr) = calculate_four_wheel_tire_forces_load_transfer(alpha_fl, alpha_fr, alpha_rl, alpha_rr, Fy_max_fl, Fy_max_fr, Fy_max_rl, Fy_max_rr)

    # Transform tire forces
    (Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle) = transform_four_wheel_forces(Fy_fl, Fy_fr, Fy_rl, Fy_rr, delta)

    # Total forces and yaw moment
    (Fx_total, Fy_total, Mz_total) = calculate_four_wheel_force_sums(Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle)

    u_dot = (Fx_total / m + v * r)
    v_dot = (Fy_total / m - u * r)
    r_dot = (Mz_total / Iz)

    return [u_dot, v_dot, r_dot]

t_load_transfer = np.linspace(0.0, 5.0, 501)

sol_static_limits = solve_ivp(
    vehicle_ode_four_wheel_static_limits,
    [0.0, 5.0],
    initial_state_3dof,
    t_eval=t_load_transfer,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

u_static_limits = sol_static_limits.y[0]
v_static_limits = sol_static_limits.y[1]
r_static_limits = sol_static_limits.y[2]

sol_load_transfer = solve_ivp(
    vehicle_ode_four_wheel_load_transfer,
    [0.0, 5.0],
    initial_state_3dof,
    t_eval=t_load_transfer,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

u_load_transfer = sol_load_transfer.y[0]
v_load_transfer = sol_load_transfer.y[1]
r_load_transfer = sol_load_transfer.y[2]

plt.figure(figsize=(9, 6))

plt.plot(
    t_load_transfer,
    np.rad2deg(r_static_limits),
    label="Without load transfer"
)

plt.plot(
    t_load_transfer,
    np.rad2deg(r_load_transfer),
    linestyle="--",
    label="Four-wheel with load transfer"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Comparison - Load Transfer Effect")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_load_transfer,
    v_static_limits,
    label="Without load transfer"
)

plt.plot(
    t_load_transfer,
    v_load_transfer,
    linestyle="--",
    label="Four-wheel with load transfer"
)

plt.xlabel("Time [s]")
plt.ylabel("Lateral velocity [m/s]")
plt.title("Lateral Velocity Comparison - Load Transfer Effect")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

def vehicle_ode_four_wheel_large_step(t, state):
    u, v, r = state

    delta = large_step_steering_input(t)

    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    (Fy_fl, Fy_fr, Fy_rl, Fy_rr) = (calculate_four_wheel_tire_forces_static_limits(alpha_fl, alpha_fr, alpha_rl, alpha_rr))

    (Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle) = transform_four_wheel_forces(Fy_fl, Fy_fr, Fy_rl, Fy_rr, delta)

    (Fx_total, Fy_total, Mz_total) = calculate_four_wheel_force_sums(Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle)

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

def vehicle_ode_four_wheel_load_transfer_large_step(t, state):
    u, v, r = state

    delta = large_step_steering_input(t)

    ay_estimate = u * r

    (Fz_fl, Fz_fr, Fz_rl, Fz_rr) = calculate_wheel_vertical_loads(ay_estimate)

    Fz_fl = max(Fz_fl, 0.0)
    Fz_fr = max(Fz_fr, 0.0)
    Fz_rl = max(Fz_rl, 0.0)
    Fz_rr = max(Fz_rr, 0.0)

    (Fy_max_fl, Fy_max_fr, Fy_max_rl, Fy_max_rr) = calculate_tire_force_limits(Fz_fl, Fz_fr, Fz_rl, Fz_rr)

    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    (Fy_fl, Fy_fr, Fy_rl, Fy_rr) = calculate_four_wheel_tire_forces_load_transfer(alpha_fl, alpha_fr, alpha_rl, alpha_rr, Fy_max_fl, Fy_max_fr, Fy_max_rl, Fy_max_rr)

    (Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle) = transform_four_wheel_forces(Fy_fl, Fy_fr, Fy_rl, Fy_rr, delta)

    (Fx_total, Fy_total, Mz_total) = calculate_four_wheel_force_sums(Fx_fl, Fy_fl_vehicle, Fx_fr, Fy_fr_vehicle, Fx_rl, Fy_rl_vehicle, Fx_rr, Fy_rr_vehicle)

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

t_large_load_transfer = np.linspace(0.0, 5.0, 501)

sol_large_no_load_transfer = solve_ivp(
    vehicle_ode_four_wheel_large_step,
    [0.0, 5.0],
    initial_state_3dof,
    t_eval=t_large_load_transfer,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

sol_large_load_transfer = solve_ivp(
    vehicle_ode_four_wheel_load_transfer_large_step,
    [0.0, 5.0],
    initial_state_3dof,
    t_eval=t_large_load_transfer,
    rtol=1e-8,
    atol=1e-10,
    max_step=0.01
)

u_large_no_lt = sol_large_no_load_transfer.y[0]
v_large_no_lt = sol_large_no_load_transfer.y[1]
r_large_no_lt = sol_large_no_load_transfer.y[2]

u_large_lt = sol_large_load_transfer.y[0]
v_large_lt = sol_large_load_transfer.y[1]
r_large_lt = sol_large_load_transfer.y[2]

plt.figure(figsize=(9, 6))

plt.plot(
    t_large_load_transfer,
    np.rad2deg(r_large_no_lt),
    label="Without load transfer"
)

plt.plot(
    t_large_load_transfer,
    np.rad2deg(r_large_lt),
    linestyle="--",
    label="With load transfer"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Comparison - Large Step Steer")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_large_load_transfer,
    v_large_no_lt,
    label="Without load transfer"
)

plt.plot(
    t_large_load_transfer,
    v_large_lt,
    linestyle="--",
    label="With load transfer"
)

plt.xlabel("Time [s]")
plt.ylabel("Lateral velocity [m/s]")
plt.title("Lateral Velocity Comparison - Large Step Steer")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

Fz_fl_history = []
Fz_fr_history = []
Fz_rl_history = []
Fz_rr_history = []

for i in range(len(t_large_load_transfer)):
    ay_estimate = (u_large_lt[i] * r_large_lt[i])

    (Fz_fl, Fz_fr, Fz_rl, Fz_rr) = calculate_wheel_vertical_loads(ay_estimate)

    Fz_fl_history.append(max(Fz_fl, 0.0))

    Fz_fr_history.append(max(Fz_fr, 0.0))

    Fz_rl_history.append(max(Fz_rl, 0.0))

    Fz_rr_history.append(max(Fz_rr, 0.0))

Fz_fl_history = np.array(Fz_fl_history)
Fz_fr_history = np.array(Fz_fr_history)
Fz_rl_history = np.array(Fz_rl_history)
Fz_rr_history = np.array(Fz_rr_history)

plt.figure(figsize=(9, 6))

plt.plot(
    t_large_load_transfer,
    Fz_fl_history,
    label="FL"
)

plt.plot(
    t_large_load_transfer,
    Fz_fr_history,
    label="FR"
)

plt.plot(
    t_large_load_transfer,
    Fz_rl_history,
    label="RL"
)

plt.plot(
    t_large_load_transfer,
    Fz_rr_history,
    label="RR"
)

plt.xlabel("Time [s]")
plt.ylabel("Vertical load [N]")
plt.title("Per-Wheel Vertical Loads - Large Step Steer")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 19.6. Load Transfer Summary
# 
# The four-wheel 3DOF model was extended to include individual wheel vertical loads and lateral load transfer.
# 
# Static axle loads are calculated from the longitudinal CG position:
# 
# $$
# F_{z,f}
# =
# mg\frac{b}{L}
# $$
# 
# $$
# F_{z,r}
# =
# mg\frac{a}{L}
# $$
# 
# A simplified quasi-static lateral load-transfer model is used:
# 
# $$
# M_{roll}
# =
# ma_yh_{CG}
# $$
# 
# with the total roll moment distributed between the front and rear axles.
# 
# The resulting individual wheel loads are used to determine the lateral-force limit of each tire:
# 
# $$
# F_{y,\max,i}
# =
# \mu F_{z,i}
# $$
# 
# The nonlinear tire model then uses the current force limit for each individual wheel.
# 
# For small steering inputs, the effect of load transfer on the vehicle response is small.
# 
# For larger steering inputs, significant differences appear between the inside and outside wheel loads and the resulting vehicle response.
# 
# In the 5 deg step-steer test, the minimum inside-wheel vertical loads remained positive:
# 
# $$
# F_{z,FL,\min}
# \approx
# 310\ \mathrm{N}
# $$
# 
# $$
# F_{z,RL,\min}
# \approx
# 290\ \mathrm{N}
# $$
# 
# Therefore, no wheel lift occurred in the simulated manoeuvre.
# 
# The present load-transfer model remains simplified. In particular:
# 
# - lateral acceleration is approximated using $a_y \approx ur$,
# - front/rear load-transfer distribution is based on static axle load distribution,
# - suspension roll stiffness distribution is not included,
# - roll-center heights are not included,
# - unsprung-mass load transfer is not included,
# - tire friction coefficient is assumed constant with vertical load.
# 
# Despite these simplifications, the model now captures the fundamental redistribution of vertical tire loads during cornering and provides per-wheel force limits for the next stages of development.

# ## 20. Combined Slip, Braking and Traction
# 
# The previous model considers primarily lateral tire forces.
# 
# In real vehicle operation, a tire can generate both:
# 
# $$
# F_x
# $$
# 
# and:
# 
# $$
# F_y
# $$
# 
# at the same time.
# 
# However, the available tire-road friction is limited.
# 
# Therefore, a tire cannot independently generate its maximum longitudinal and maximum lateral force simultaneously.
# 
# The total force capability must satisfy a combined friction constraint.
# 
# ### 20.1. Longitudinal Tire Force and Friction Limit
# 
# For each tire, the maximum total friction force is approximated as:
# 
# $$
# F_{\max}
# =
# \mu F_z
# $$
# 
# The longitudinal force can represent either:
# 
# - braking force,
# - traction force.
# 
# The sign convention used in the model is:
# 
# $$
# F_x > 0
# $$
# 
# for driving force and:
# 
# $$
# F_x < 0
# $$
# 
# for braking force.
# 
# For the first implementation, longitudinal force will be prescribed directly rather than calculated from wheel slip ratio.
# 
# The wheel rotational dynamics and slip ratio will be introduced later in the 7DOF model.

# In[53]:


# ==========================================
# 20.1 LONGITUDINAL TIRE FORCE
# ==========================================

def calculate_longitudinal_force_limit(Fz):
    return mu * Fz


# ### 20.2. Friction Circle and Combined Slip Constraint
# 
# The tire cannot independently generate its maximum longitudinal and lateral force at the same time.
# 
# A simple combined-force constraint can be represented by a friction circle:
# 
# $$
# F_x^2 + F_y^2
# \leq
# (\mu F_z)^2
# $$
# 
# The total available tire force is therefore limited by:
# 
# $$
# F_{\max}
# =
# \mu F_z
# $$
# 
# If a tire is already generating lateral force, the remaining longitudinal-force capability is:
# 
# $$
# |F_x|
# \leq
# \sqrt{
# (\mu F_z)^2
# -
# F_y^2
# }
# $$
# 
# Similarly, if a tire is generating longitudinal force, the remaining lateral-force capability is reduced.
# 
# This represents the basic combined-slip behaviour of a tire.
# 
# The present model uses a friction-circle approximation rather than a full combined-slip tire model.

# In[54]:


# ==========================================
# 20.2. FRICTION CIRCLE
# ==========================================

def calculate_available_longitudinal_force(Fz, Fy):
    F_total_max = (mu * Fz)

    remaining_force_squared = (F_total_max**2 - Fy**2)

    remaining_force_squared = max(remaining_force_squared, 0.0)

    Fx_available = np.sqrt(remaining_force_squared)

    return Fx_available

Fz_test = 1000.0    # [N]

Fy_test_values = [
    0.0,
    800.0,
    1200.0,
    1600.0
]

print("FRICTION CIRCLE SANITY CHECK")
print("----------------------------")

for Fy_test in Fy_test_values:
    Fx_available = (calculate_available_longitudinal_force(Fz_test, Fy_test))

    print(
        f"Fy = {Fy_test:7.1f} N -> "
        f"Fx available = {Fx_available:7.1f} N"
    )


# ### 20.3. Braking and Traction Inputs
# 
# The current 3DOF model does not include wheel rotational dynamics.
# 
# Therefore, longitudinal tire force cannot yet be calculated from wheel slip ratio:
# 
# $$
# \kappa
# $$
# 
# Instead, longitudinal force is prescribed as a requested tire force.
# 
# The requested force can represent:
# 
# - traction:
# 
# $$
# F_{x,request} > 0
# $$
# 
# - braking:
# 
# $$
# F_{x,request} < 0
# $$
# 
# The actual longitudinal force is limited by the remaining tire friction capability.
# 
# For each tire:
# 
# $$
# |F_x|
# \leq
# \sqrt{
# (\mu F_z)^2
# -
# F_y^2
# }
# $$
# 
# The requested force is therefore clipped to the available longitudinal-force range.

# In[55]:


# ==========================================
# 20.3. BRAKING AND TRACTION INPUTS
# ==========================================

def limit_longitudinal_force(Fx_request, Fz, Fy):
    Fx_available = (calculate_available_longitudinal_force(Fz, Fy))

    Fx_actual = np.clip(Fx_request, -Fx_available, Fx_available)

    return Fx_actual

Fz_test = 1000.0
Fy_test = 1200.0

Fx_requests = [
    -1500.0,
    -500.0,
    0.0,
    500.0,
    1500.0
]

print("LONGITUDINAL FORCE LIMITING")
print("---------------------------")

for Fx_request in Fx_requests:
    Fx_actual = limit_longitudinal_force(Fx_request, Fz_test, Fy_test)

    print(
        f"Requested: {Fx_request:8.1f} N -> "
        f"Actual: {Fx_actual:8.1f} N"
    )


# ### 20.4. Per-Wheel Combined Tire Forces
# 
# The friction-circle constraint is now applied independently to each tire.
# 
# For each wheel, the current vertical load and slip angle are used to calculate the lateral tire force:
# 
# $$
# F_{y,i}
# =
# -F_{\max,i}
# \tanh\left(
# \frac{C_{\alpha,i}\alpha_i}
# {F_{\max,i}}
# \right)
# $$
# 
# where:
# 
# $$
# F_{\max,i}
# =
# \mu F_{z,i}
# $$
# 
# The remaining longitudinal-force capability is:
# 
# $$
# F_{x,\mathrm{available},i}
# =
# \sqrt{
# F_{\max,i}^2
# -
# F_{y,i}^2
# }
# $$
# 
# The requested longitudinal force is then limited to:
# 
# $$
# -F_{x,\mathrm{available},i}
# \leq
# F_{x,i}
# \leq
# F_{x,\mathrm{available},i}
# $$
# 
# This calculation is performed independently for all four tires:
# 
# $$
# FL,\quad FR,\quad RL,\quad RR
# $$
# 
# The present implementation gives priority to the lateral tire force. The longitudinal force uses the remaining friction capability.
# 
# A more advanced combined-slip tire model would calculate longitudinal and lateral forces simultaneously.

# In[56]:


# ==========================================
# 20.4. PER-WHEEL COMBINED TIRE FORCES
# ==========================================

def calculate_per_wheel_combined_forces(alpha_fl, alpha_fr, alpha_rl, alpha_rr, Fz_fl, Fz_fr, Fz_rl, Fz_rr, Fx_request_fl, Fx_request_fr, Fx_request_rl, Fx_request_rr):

    # Per-wheel friction limits
    Fy_max_fl = mu * Fz_fl
    Fy_max_fr = mu * Fz_fr
    Fy_max_rl = mu * Fz_rl
    Fy_max_rr = mu * Fz_rr

    # Lateral tire force
    Fy_fl = nonlinear_lateral_force(alpha_fl, Cf_wheel, Fy_max_fl)
    Fy_fr = nonlinear_lateral_force(alpha_fr, Cf_wheel, Fy_max_fr)
    Fy_rl = nonlinear_lateral_force(alpha_rl, Cr_wheel, Fy_max_rl)
    Fy_rr = nonlinear_lateral_force(alpha_rr, Cr_wheel, Fy_max_rr)

    # Longitudinal tire forces limited by friction circle
    Fx_fl = limit_longitudinal_force(Fx_request_fl, Fz_fl, Fy_fl)
    Fx_fr = limit_longitudinal_force(Fx_request_fr, Fz_fr, Fy_fr)
    Fx_rl = limit_longitudinal_force(Fx_request_rl, Fz_rl, Fy_rl)
    Fx_rr = limit_longitudinal_force(Fx_request_rr, Fz_rr, Fy_rr)

    return(Fx_fl, Fy_fl, Fx_fr, Fy_fr, Fx_rl, Fy_rl, Fx_rr, Fy_rr)


alpha_fl_test = 0.0
alpha_fr_test = 0.0
alpha_rl_test = 0.0
alpha_rr_test = 0.0

(
    Fx_fl_test,
    Fy_fl_test,
    Fx_fr_test,
    Fy_fr_test,
    Fx_rl_test,
    Fy_rl_test,
    Fx_rr_test,
    Fy_rr_test
) = calculate_per_wheel_combined_forces(
    alpha_fl_test,
    alpha_fr_test,
    alpha_rl_test,
    alpha_rr_test,
    Fz_fl_static,
    Fz_fr_static,
    Fz_rl_static,
    Fz_rr_static,
    0.0,
    0.0,
    500.0,
    500.0
)

print("PER-WHEEL COMBINED FORCE CHECK")
print("------------------------------")

print(
    f"FL: Fx = {Fx_fl_test:7.1f} N, "
    f"Fy = {Fy_fl_test:7.1f} N"
)

print(
    f"FR: Fx = {Fx_fr_test:7.1f} N, "
    f"Fy = {Fy_fr_test:7.1f} N"
)

print(
    f"RL: Fx = {Fx_rl_test:7.1f} N, "
    f"Fy = {Fy_rl_test:7.1f} N"
)

print(
    f"RR: Fx = {Fx_rr_test:7.1f} N, "
    f"Fy = {Fy_rr_test:7.1f} N"
)


# ### 20.5. Combined Manoeuvre Simulation
# 
# The combined-slip model is now integrated into the four-wheel 3DOF vehicle model.
# 
# The test manoeuvre consists of three phases:
# 
# 1. straight-line driving,
# 2. cornering without braking,
# 3. cornering combined with braking.
# 
# The steering input is applied at:
# 
# $$
# t = 1\ \mathrm{s}
# $$
# 
# and the braking input is applied at:
# 
# $$
# t = 2\ \mathrm{s}
# $$
# 
# During braking, each tire receives a requested longitudinal force.
# 
# The actual longitudinal force is limited by the remaining friction capability after the lateral tire force has been generated.
# 
# Therefore, tires operating close to their lateral-force limit may not be able to generate the full requested braking force.

# In[57]:


# ==========================================
# 20.5. COMBINED MANOEUVRE INPUTS
# ==========================================

def combined_steering_input(t):
    if t < 1.0:
        return 0.0

    return np.deg2rad(5.0)

def braking_force_requests(t):
    if t < 2.0:
        return(0.0, 0.0, 0.0, 0.0)

    return(-500.0, -500.0, -300.0, -300.0)

def transform_combined_tire_forces(Fx_fl, Fy_fl, Fx_fr, Fy_fr, Fx_rl, Fy_rl, Fx_rr, Fy_rr, delta):
    # Front left
    Fx_fl_vehicle = (Fx_fl * np.cos(delta) - Fy_fl * np.sin(delta))
    Fy_fl_vehicle = (Fx_fl * np.sin(delta) + Fy_fl * np.cos(delta))

    # Front right
    Fx_fr_vehicle = (Fx_fr * np.cos(delta) - Fy_fr * np.sin(delta))
    Fy_fr_vehicle = (Fx_fr * np.sin(delta) + Fy_fr * np.cos(delta))

    # Rear wheels are not steered
    Fx_rl_vehicle = Fx_rl
    Fy_rl_vehicle = Fy_rl

    Fx_rr_vehicle = Fx_rr
    Fy_rr_vehicle = Fy_rr

    return(Fx_fl_vehicle, Fy_fl_vehicle, Fx_fr_vehicle, Fy_fr_vehicle, Fx_rl_vehicle, Fy_rl_vehicle, Fx_rr_vehicle, Fy_rr_vehicle)

def vehicle_ode_combined_manoeuvre(t, state):
    u, v, r = state

    delta = combined_steering_input(t)

    # Aprroximate lateral acceleration
    ay_estimate = u * r

    # Per-wheel vertical loads
    (Fz_fl, Fz_fr, Fz_rl, Fz_rr) = calculate_wheel_vertical_loads(ay_estimate)

    Fz_fl = max(Fz_fl, 0.0)
    Fz_fr = max(Fz_fr, 0.0)
    Fz_rl = max(Fz_rl, 0.0)
    Fz_rr = max(Fz_rr, 0.0)

    # Wheel slop angles
    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    # Requested braking force
    (Fx_request_fl, Fx_request_fr, Fx_request_rl, Fx_request_rr) = braking_force_requests(t)

    # Combined tire forces
    (Fx_fl, Fy_fl, Fx_fr, Fy_fr, Fx_rl, Fy_rl, Fx_rr, Fy_rr) = calculate_per_wheel_combined_forces(
        alpha_fl,
        alpha_fr,
        alpha_rl,
        alpha_rr,
        Fz_fl,
        Fz_fr,
        Fz_rl,
        Fz_rr,
        Fx_request_fl,
        Fx_request_fr,
        Fx_request_rl,
        Fx_request_rr
    )

    # Transform forces to vehicle coordinates
    (
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    ) = transform_combined_tire_forces(
        Fx_fl,
        Fy_fl,
        Fx_fr,
        Fy_fr,
        Fx_rl,
        Fy_rl,
        Fx_rr,
        Fy_rr,
        delta
    )

    # Total forces and yaw moment
    (Fx_total, Fy_total, Mz_total) = calculate_four_wheel_force_sums(
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle,
    )

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

t_combined = np.linspace(
    0.0,
    3.0,
    301
)

sol_combined = solve_ivp(
    vehicle_ode_combined_manoeuvre,
    [0.0, 3.0],
    initial_state_3dof,
    t_eval=t_combined,
    rtol=1e-5,
    atol=1e-7,
    max_step=0.05
)

u_combined = sol_combined.y[0]
v_combined = sol_combined.y[1]
r_combined = sol_combined.y[2]

plt.figure(figsize=(9, 6))

plt.plot(t_combined, u_combined)

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.axvline(
    2.0,
    linestyle="--",
    label="Braking input"
)

plt.xlabel("Time [s]")
plt.ylabel("Longitudinal velocity [m/s]")
plt.title("Longitudinal Velocity - Combined Manouvere")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_combined,
    np.rad2deg(r_combined)
)

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.axvline(
    2.0,
    linestyle="--",
    label="Braking input"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate - Combined Manoeuvre")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

Fx_request_fl_history = []
Fx_request_fr_history = []
Fx_request_rl_history = []
Fx_request_rr_history = []

Fx_actual_fl_history = []
Fx_actual_fr_history = []
Fx_actual_rl_history = []
Fx_actual_rr_history = []

for i in range(len(t_combined)):
    t = t_combined[i]

    u = u_combined[i]
    v = v_combined[i]
    r = r_combined[i]

    delta = combined_steering_input(t)

    ay_estimate = u * r

    (
        Fz_fl,
        Fz_fr,
        Fz_rl,
        Fz_rr
    ) = calculate_wheel_vertical_loads(
        ay_estimate
    )

    Fz_fl = max(Fz_fl, 0.0)
    Fz_fr = max(Fz_fr, 0.0)
    Fz_rl = max(Fz_rl, 0.0)
    Fz_rr = max(Fz_rr, 0.0)

    (
        alpha_fl,
        alpha_fr,
        alpha_rl,
        alpha_rr
    ) = calculate_wheel_slip_angles(
        u,
        v,
        r,
        delta
    )

    (
        Fx_request_fl,
        Fx_request_fr,
        Fx_request_rl,
        Fx_request_rr
    ) = braking_force_requests(t)

    (
        Fx_fl,
        Fy_fl,
        Fx_fr,
        Fy_fr,
        Fx_rl,
        Fy_rl,
        Fx_rr,
        Fy_rr
    ) = calculate_per_wheel_combined_forces(
        alpha_fl,
        alpha_fr,
        alpha_rl,
        alpha_rr,
        Fz_fl,
        Fz_fr,
        Fz_rl,
        Fz_rr,
        Fx_request_fl,
        Fx_request_fr,
        Fx_request_rl,
        Fx_request_rr
    )

    Fx_request_fl_history.append(Fx_request_fl)
    Fx_request_fr_history.append(Fx_request_fr)
    Fx_request_rl_history.append(Fx_request_rl)
    Fx_request_rr_history.append(Fx_request_rr)

    Fx_actual_fl_history.append(Fx_fl)
    Fx_actual_fr_history.append(Fx_fr)
    Fx_actual_rl_history.append(Fx_rl)
    Fx_actual_rr_history.append(Fx_rr)

plt.figure(figsize=(9, 6))

plt.plot(
    t_combined,
    Fx_request_fl_history,
    label="FL requested"
)

plt.plot(
    t_combined,
    Fx_actual_fl_history,
    linestyle="--",
    label="FL actual"
)

plt.plot(
    t_combined,
    Fx_request_fr_history,
    label="FR requested"
)

plt.plot(
    t_combined,
    Fx_actual_fr_history,
    linestyle="--",
    label="FR actual"
)

plt.xlabel("Time [s]")
plt.ylabel("Longitudinal tire force [N]")
plt.title("Front Braking Force - Requested vs Actual")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_combined,
    Fx_request_rl_history,
    label="RL requested"
)

plt.plot(
    t_combined,
    Fx_actual_rl_history,
    linestyle="--",
    label="RL actual"
)

plt.plot(
    t_combined,
    Fx_request_rr_history,
    label="RR requested"
)

plt.plot(
    t_combined,
    Fx_actual_rr_history,
    linestyle="--",
    label="RR actual"
)

plt.xlabel("Time [s]")
plt.ylabel("Longitudinal tire force [N]")
plt.title("Rear Braking Force - Requested vs Actual")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 20.6. Combined Slip Summary
# 
# The four-wheel 3DOF model was extended to include prescribed longitudinal tire forces and a friction-circle combined-slip constraint.
# 
# For each tire, the total available friction force is limited by:
# 
# $$
# F_{\max,i}
# =
# \mu F_{z,i}
# $$
# 
# and the combined longitudinal and lateral force must satisfy:
# 
# $$
# F_{x,i}^2
# +
# F_{y,i}^2
# \leq
# F_{\max,i}^2
# $$
# 
# The nonlinear lateral tire force is calculated first, and the remaining friction capability is then used to determine the available longitudinal force:
# 
# $$
# F_{x,\mathrm{available},i}
# =
# \sqrt{
# F_{\max,i}^2
# -
# F_{y,i}^2
# }
# $$
# 
# The requested braking or traction force is limited to this available value.
# 
# The combined manoeuvre simulation demonstrated that:
# 
# - cornering reduces the longitudinal force available for braking or traction,
# - inside and outside tires can have different longitudinal-force capability because of lateral load transfer,
# - identical braking requests can therefore produce different actual tire forces,
# - the effect is strongest on tires operating close to their lateral-force limit,
# - as the vehicle state changes and lateral tire demand decreases, additional longitudinal-force capability becomes available.
# 
# In the braking-in-corner test, the front-left inside tire was initially unable to generate the full requested braking force, while the more heavily loaded front-right tire could generate nearly the full request.
# 
# A similar but smaller effect was observed on the rear axle.
# 
# The present combined-slip model gives priority to lateral force and assigns the remaining friction capability to longitudinal force.
# 
# This is a simplified representation. A future 7DOF model will introduce wheel rotational dynamics, slip ratio, and a more complete combined-slip tire formulation.

# ## 21. Aero and Combined Manoeuvres
# 
# The four-wheel 3DOF model is now extended with aerodynamic forces.
# 
# The first aerodynamic effect introduced is aerodynamic drag.
# 
# ---
# 
# ### 21.1. Aerodynamic Drag
# 
# Aerodynamic drag acts opposite to the longitudinal direction of vehicle motion.
# 
# Its magnitude is described by:
# 
# $$
# F_{drag}
# =
# \frac{1}{2}
# \rho C_D A u^2
# $$
# 
# where:
# 
# - $\rho$ — air density,
# - $C_D$ — drag coefficient,
# - $A$ — reference frontal area,
# - $u$ — vehicle longitudinal velocity.
# 
# It is convenient to combine the drag coefficient and reference area into:
# 
# $$
# C_DA = C_D A
# $$
# 
# so that:
# 
# $$
# F_{drag}
# =
# \frac{1}{2}
# \rho C_DA u^2
# $$
# 
# For positive longitudinal velocity, drag acts in the negative vehicle
# longitudinal direction.
# 
# The longitudinal equation of motion therefore becomes:
# 
# $$
# \dot{u}
# =
# \frac{F_{x,total}-F_{drag}}{m}
# +
# vr
# $$
# 
# #### Coast-Down Test
# 
# To validate the aerodynamic drag implementation, a simple coast-down
# simulation is performed.
# 
# No drive or braking force is applied:
# 
# $$
# F_{x,total}=0
# $$
# 
# Therefore, the longitudinal equation of motion becomes:
# 
# $$
# \dot{u}
# =
# -\frac{F_{drag}}{m}
# $$
# 
# with:
# 
# $$
# F_{drag}
# =
# \frac{1}{2}\rho C_DA u^2
# $$
# 
# Because aerodynamic drag decreases with vehicle speed, the longitudinal
# deceleration also decreases during the coast-down manoeuvre.

# In[58]:


# ==========================================
# 21.1. AERODYNAMIC DRAG
# ==========================================

rho = 1.225         # Air density [kg/m^3]
CdA = 1.0           # Drag area [m^2]

def calculate_aerodynamic_drag(u):
    F_drag = 0.5 * rho * CdA * u**2
    return F_drag

u_test = 15.0

F_drag_test = calculate_aerodynamic_drag(u_test)

print(f"Velocity: {u_test:.1f} m/s")
print(f"Aerodynamic drag: {F_drag_test:.2f} N")

u_aero = np.linspace(0, 40, 200)

F_drag_aero = calculate_aerodynamic_drag(u_aero)

plt.figure(figsize=(9, 6))

plt.plot(u_aero, F_drag_aero)

plt.xlabel("Longitudinal velocity [m/s]")
plt.ylabel("Aerodynamic drag [N]")
plt.title("Aerodynamic Drag vs Vehicle Speed")

plt.grid("True")
plt.tight_layout()

plt.show()

def coast_down_ode(t,state):
    u = state[0]

    F_drag = calculate_aerodynamic_drag(u)
    u_dot = -F_drag / m

    return [u_dot]

u0_coast = 30.0

t_coast = np.linspace(0, 10, 500)

solution_coast = solve_ivp(
    coast_down_ode,
    [0, 10],
    [u0_coast],
    t_eval=t_coast
)

u_coast = solution_coast.y[0]

plt.figure(figsize=(9, 6))

plt.plot(t_coast, u_coast)

plt.xlabel("Time [s]")
plt.ylabel("Longitudinal velocity [m/s]")
plt.title("Aerodynamic Coast-Down")

plt.grid(True)
plt.tight_layout()

plt.show()
plt.close()

F_drag_initial = calculate_aerodynamic_drag(u0_coast)
ax_drag_initial = -F_drag_initial / m

print(f"Initial velocity: {u0_coast:.1f} m/s")
print(f"Initial aerodynamic drag: {F_drag_initial:.2f} N")
print(f"Initial deceleration: {ax_drag_initial:.3f} m/s^2")


# ### 21.2. Aerodynamic Downforce
# 
# Aerodynamic downforce increases the vertical load acting on the tires.
# 
# Its magnitude is described by:
# 
# $$
# F_{down}
# =
# \frac{1}{2}
# \rho C_LA u^2
# $$
# 
# where:
# 
# - $\rho$ — air density,
# - $C_LA$ — lift-area product expressed as a positive downforce parameter,
# - $u$ — longitudinal vehicle velocity.
# 
# In this model, $C_LA$ is defined as a positive quantity so that:
# 
# $$
# F_{down} > 0
# $$
# 
# represents additional downward aerodynamic load.
# 
# Because tire force capability depends on vertical load,
# 
# $$
# F_{\max,i}
# =
# \mu F_{z,i},
# $$
# 
# aerodynamic downforce increases the available tire force as vehicle speed increases.

# In[59]:


# ==========================================
# 21.2. AERODYNAMIC DOWNFORCE
# ==========================================

ClA_downforce = 3.0     # Downforce area [m^2]

def calculate_aerodynamic_downforce(u):
    F_down = 0.5 * rho * ClA_downforce * u**2
    return F_down

u_test = 15.0

F_down_test = calculate_aerodynamic_downforce(u_test)

print(f"Velocity: {u_test:.1f} m/s")
print(f"Aerodynamic downforce: {F_down_test:.2f} N")

u_aero = np.linspace(0, 40, 200)

F_down_aero = calculate_aerodynamic_downforce(u_aero)

plt.figure(figsize=(9, 6))

plt.plot(u_aero, F_down_aero)

plt.xlabel("Longitudinal velocity [m/s]")
plt.ylabel("Aerodynamic downforce [N]")
plt.title("Aerodynamic Downforce vs Vehicle Speed")

plt.grid(True)
plt.tight_layout()

plt.show()


# ### 21.3. Aerodynamic Balance
# 
# The total aerodynamic downforce must be distributed between the front and rear axles.
# 
# The aerodynamic balance is defined as the fraction of total downforce acting on the front axle:
# 
# $$
# \lambda_{aero}
# =
# \frac{F_{down,f}}{F_{down}}
# $$
# 
# Therefore:
# 
# $$
# F_{down,f}
# =
# \lambda_{aero}F_{down}
# $$
# 
# and:
# 
# $$
# F_{down,r}
# =
# (1-\lambda_{aero})F_{down}
# $$
# 
# The axle downforce is then divided equally between the left and right wheels:
# 
# $$
# F_{down,FL}
# =
# F_{down,FR}
# =
# \frac{F_{down,f}}{2}
# $$
# 
# $$
# F_{down,RL}
# =
# F_{down,RR}
# =
# \frac{F_{down,r}}{2}
# $$

# In[60]:


# ==========================================
# 21.3. AERODYNAMIC BALANCE
# ==========================================

aero_balance_front = 0.45   # 45% front aerodynamic balance

def calculate_aero_load_distribution(u):
    F_down_total = calculate_aerodynamic_downforce(u)

    F_down_front = aero_balance_front * F_down_total
    F_down_rear = (1.0 - aero_balance_front) * F_down_total

    F_down_fl = F_down_front / 2.0
    F_down_fr = F_down_front / 2.0
    F_down_rl = F_down_rear / 2.0
    F_down_rr = F_down_rear / 2.0

    return (F_down_fl, F_down_fr, F_down_rl, F_down_rr)

u_test = 15.0

(F_down_fl, F_down_fr, F_down_rl, F_down_rr) = calculate_aero_load_distribution(u_test)

print(f"FL aero load: {F_down_fl:.2f} N")
print(f"FR aero load: {F_down_fr:.2f} N")
print(f"RL aero load: {F_down_rl:.2f} N")
print(f"RR aero load: {F_down_rr:.2f} N")

print(f"Total aero load: {F_down_fl + F_down_fr + F_down_rl + F_down_rr:.2f} N")


# ### 21.4. Aero-Adjusted Vertical Loads
# 
# Aerodynamic downforce increases the vertical load acting on each tire.
# 
# The existing vertical tire loads already include:
# 
# - static weight distribution,
# - lateral load transfer.
# 
# Aerodynamic load is now added to the corresponding wheel:
# 
# $$
# F_{z,FL}^{aero}
# =
# F_{z,FL}
# +
# F_{down,FL}
# $$
# 
# $$
# F_{z,FR}^{aero}
# =
# F_{z,FR}
# +
# F_{down,FR}
# $$
# 
# $$
# F_{z,RL}^{aero}
# =
# F_{z,RL}
# +
# F_{down,RL}
# $$
# 
# $$
# F_{z,RR}^{aero}
# =
# F_{z,RR}
# +
# F_{down,RR}
# $$
# 
# The resulting tire force limit becomes:
# 
# $$
# F_{\max,i}
# =
# \mu F_{z,i}^{aero}
# $$
# 
# Therefore, aerodynamic downforce directly increases the available tire force.

# In[61]:


# ==========================================
# 21.4. AERO-ADJUSTED VERTICAL LOADS
# ==========================================

def calculate_wheel_vertical_loads_with_aero(u, ay):
    (Fz_fl, Fz_fr, Fz_rl, Fz_rr) = calculate_wheel_vertical_loads(ay)

    (F_down_fl, F_down_fr, F_down_rl, F_down_rr) = calculate_aero_load_distribution(u)

    Fz_fl_aero = Fz_fl + F_down_fl
    Fz_fr_aero = Fz_fr + F_down_fr
    Fz_rl_aero = Fz_rl + F_down_rl
    Fz_rr_aero = Fz_rr + F_down_rr

    return (Fz_fl_aero, Fz_fr_aero, Fz_rl_aero, Fz_rr_aero)

u_test = 15.0
ay_test = 0.0

(Fz_fl_test, Fz_fr_test, Fz_rl_test, Fz_rr_test) = calculate_wheel_vertical_loads_with_aero(u_test, ay_test)

print(f"FL vertical load with aero: {Fz_fl_test:.2f} N")
print(f"FR vertical load with aero: {Fz_fr_test:.2f} N")
print(f"RL vertical load with aero: {Fz_rl_test:.2f} N")
print(f"RR vertical load with aero: {Fz_rr_test:.2f} N")

print(
    f"Total vertical load: "
    f"{Fz_fl_test + Fz_fr_test + Fz_rl_test + Fz_rr_test:.2f} N"
)

ay_test = 9.81

(Fz_fl_test, Fz_fr_test, Fz_rl_test, Fz_rr_test) = calculate_wheel_vertical_loads_with_aero(u_test, ay_test)

print(f"FL vertical load with aero: {Fz_fl_test:.2f} N")
print(f"FR vertical load with aero: {Fz_fr_test:.2f} N")
print(f"RL vertical load with aero: {Fz_rl_test:.2f} N")
print(f"RR vertical load with aero: {Fz_rr_test:.2f} N")


# ### 21.5. Aero in the Four-Wheel 3DOF Model
# 
# Aerodynamic drag and downforce are now integrated into the full four-wheel 3DOF model.
# 
# Aerodynamic drag reduces the total longitudinal force:
# 
# $$
# \dot{u}
# =
# \frac{F_{x,total}-F_{drag}}{m}
# +
# vr
# $$
# 
# Aerodynamic downforce increases the vertical load acting on each tire:
# 
# $$
# F_{z,i}
# =
# F_{z,i}^{static+load\ transfer}
# +
# F_{down,i}
# $$
# 
# The tire force limit therefore becomes:
# 
# $$
# F_{\max,i}
# =
# \mu F_{z,i}
# $$
# 
# As vehicle speed increases, aerodynamic drag increases longitudinal resistance while aerodynamic downforce increases available tire force.

# In[62]:


# ==========================================
# 21.5. AERO IN THE FOUR-WHEEL 3DOF MODEL
# ==========================================

def four_wheel_3dof_with_aero_ode(t, state):

    u, v, r = state

    delta = combined_steering_input(t)

    # Simplified lateral acceleration estimate
    ay_estimate = u * r

    # Vertical loads including lateral load transfer and aero downforce
    (Fz_fl, Fz_fr, Fz_rl, Fz_rr) = calculate_wheel_vertical_loads_with_aero(u, ay_estimate)

    # Prevent negative vertical loads
    Fz_fl = max(Fz_fl, 0.0)
    Fz_fr = max(Fz_fr, 0.0)
    Fz_rl = max(Fz_rl, 0.0)
    Fz_rr = max(Fz_rr, 0.0)

    # Slip angles
    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    # Braking / traction requests
    (Fx_request_fl, Fx_request_fr, Fx_request_rl, Fx_request_rr) = braking_force_requests(t)

    # Combined tire force in wheel coordinates
    (Fx_fl, Fy_fl, Fx_fr, Fy_fr, Fx_rl, Fy_rl, Fx_rr, Fy_rr) = calculate_per_wheel_combined_forces(
        alpha_fl,
        alpha_fr,
        alpha_rl,
        alpha_rr,
        Fz_fl,
        Fz_fr,
        Fz_rl,
        Fz_rr,
        Fx_request_fl,
        Fx_request_fr,
        Fx_request_rl,
        Fx_request_rr
    )

    # Transform front-wheel forces to vehicle coordinates
    (Fx_fl_vehicle, Fy_fl_vehicle, Fx_fr_vehicle, Fy_fr_vehicle, Fx_rl_vehicle, Fy_rl_vehicle, Fx_rr_vehicle, Fy_rr_vehicle) = transform_combined_tire_forces(
        Fx_fl,
        Fy_fl,
        Fx_fr,
        Fy_fr,
        Fx_rl,
        Fy_rl,
        Fx_rr,
        Fy_rr,
        delta
    )

    # Sum forces and yaw moment
    (Fx_total, Fy_total, Mz_total) = calculate_four_wheel_force_sums(Fx_fl_vehicle, Fy_fl_vehicle, Fx_fr_vehicle, Fy_fr_vehicle, Fx_rl_vehicle, Fy_rl_vehicle, Fx_rr_vehicle, Fy_rr_vehicle)

    # Aerodynamic drag
    F_drag = calculate_aerodynamic_drag(u)

    # Vehicle equations of motion
    u_dot = (Fx_total - F_drag) / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

t_aero = np.linspace(0, 3, 301)

initial_state = [
    15.0,   # u [m/s]
    0.0,    # v [m/s]
    0.0     # r [rad/s]
]

solution_aero = solve_ivp(
    four_wheel_3dof_with_aero_ode,
    [0, 3],
    initial_state,
    t_eval=t_aero,
    rtol=1e-5,
    atol=1e-7,
    max_step=0.05
)

u_aero = solution_aero.y[0]
v_aero = solution_aero.y[1]
r_aero = solution_aero.y[2]

plt.figure(figsize=(9, 6))

plt.plot(
    t_aero,
    u_aero
)

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.axvline(
    2.0,
    linestyle="--",
    label="Braking input"
)

plt.xlabel("Time [s]")
plt.ylabel("Longitudinal velocity [m/s]")
plt.title("Longitudinal Velocity - Combined Manoeuvre with Aero")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_aero,
    np.rad2deg(r_aero)
)

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.axvline(
    2.0,
    linestyle="--",
    label="Braking input"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate - Combined Manoeuvre with Aero")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 21.6. Aero vs No-Aero Comparison
# 
# The aerodynamic model is now compared directly against the previous
# four-wheel 3DOF model without aerodynamic forces.
# 
# The same steering and braking inputs are applied to both simulations so that
# the influence of aerodynamic drag and downforce can be isolated.
# 
# Aerodynamic drag reduces longitudinal velocity according to:
# 
# $$
# F_{drag}
# =
# \frac{1}{2}\rho C_DA u^2
# $$
# 
# while aerodynamic downforce increases tire vertical load:
# 
# $$
# F_{z,i}^{aero}
# =
# F_{z,i}
# +
# F_{down,i}
# $$
# 
# and therefore increases the available tire force:
# 
# $$
# F_{\max,i}
# =
# \mu F_{z,i}^{aero}
# $$
# 
# The comparison focuses on:
# 
# - longitudinal velocity,
# - yaw rate,
# - the combined effect of drag and increased tire force capability.
# 
# Because drag reduces vehicle speed while downforce increases available grip,
# the aerodynamic model does not necessarily produce a uniformly higher yaw
# rate. The final response results from the interaction between both effects.
# 
# To isolate the influence of individual aerodynamic effects, four simulation
# cases are compared:
# 
# 1. No aerodynamic forces
# 2. Aerodynamic drag only
# 3. Aerodynamic downforce only
# 4. Combined drag and downforce
# 
# This allows the influence of drag and downforce to be evaluated separately.
# 
# Aerodynamic drag affects the longitudinal equation of motion:
# 
# $$
# \dot{u}
# =
# \frac{F_{x,total}-F_{drag}}{m}
# +
# vr
# $$
# 
# Aerodynamic downforce affects tire vertical loads:
# 
# $$
# F_{z,i}^{aero}
# =
# F_{z,i}
# +
# F_{down,i}
# $$
# 
# and therefore modifies the available tire force:
# 
# $$
# F_{\max,i}
# =
# \mu F_{z,i}^{aero}
# $$
# 
# By comparing all four cases, the contribution of each aerodynamic effect can
# be separated from the combined response.

# In[63]:


# ==========================================
# 21.6. AERO VS NO-AERO COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

plt.plot(
    t_combined,
    u_combined,
    label="Without aero"
)

plt.plot(
    t_aero,
    u_aero,
    linestyle="--",
    label="With aero"
)

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.axvline(
    2.0,
    linestyle="--",
    label="Braking input"
)

plt.xlabel("Time [s]")
plt.ylabel("Longitudinal velocity [m/s]")
plt.title("Longitudinal Velocity - Aero Comparison")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_combined,
    np.rad2deg(r_combined),
    label="Without aero"
)

plt.plot(
    t_aero,
    np.rad2deg(r_aero),
    linestyle="--",
    label="With aero"
)

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.axvline(
    2.0,
    linestyle="--",
    label="Braking input"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate - Aero Comparison")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

delta_u_final = u_aero[-1] - u_combined[-1]
delta_r_final = (np.rad2deg(r_aero[-1]) - np.rad2deg(r_combined[-1]))

print(
    f"Final velocity difference: "
    f"{delta_u_final:.3f} m/s"
)

print(
    f"Final yaw rate difference: "
    f"{delta_r_final:.3f} deg/s"
)

def four_wheel_3dof_aero_case_ode(t, state, use_drag=False, use_downforce=False):

    u, v, r = state

    delta = combined_steering_input(t)

    # Simplified lateral acceleration estimate
    ay_estimate = u * r

    # Vertical loads
    if use_downforce:

        (Fz_fl, Fz_fr, Fz_rl, Fz_rr) = calculate_wheel_vertical_loads_with_aero(u, ay_estimate)
    else:
        (Fz_fl, Fz_fr, Fz_rl, Fz_rr) = calculate_wheel_vertical_loads(ay_estimate)

    # Prevent negative vertical loads
    Fz_fl = max(Fz_fl, 0.0)
    Fz_fr = max(Fz_fr, 0.0)
    Fz_rl = max(Fz_rl, 0.0)
    Fz_rr = max(Fz_rr, 0.0)

    # Slip angles
    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    # Braking / traction requests
    (Fx_request_fl, Fx_request_fr, Fx_request_rl, Fx_request_rr) = braking_force_requests(t)

    # Combined tire forces
    (Fx_fl, Fy_fl, Fx_fr, Fy_fr, Fx_rl, Fy_rl, Fx_rr, Fy_rr) = calculate_per_wheel_combined_forces(
        alpha_fl,
        alpha_fr,
        alpha_rl,
        alpha_rr,
        Fz_fl,
        Fz_fr,
        Fz_rl,
        Fz_rr,
        Fx_request_fl,
        Fx_request_fr,
        Fx_request_rl,
        Fx_request_rr
    )

    # Wheel -> vehicle coordinates
    (
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    ) = transform_combined_tire_forces(
        Fx_fl,
        Fy_fl,
        Fx_fr,
        Fy_fr,
        Fx_rl,
        Fy_rl,
        Fx_rr,
        Fy_rr,
        delta
    )

    # Total forces and yaw moment
    (Fx_total, Fy_total, Mz_total) = calculate_four_wheel_force_sums(
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    )

    # Aerodynamic drag
    if use_drag:
        F_drag = calculate_aerodynamic_drag(u)
    else:
        F_drag = 0.0

    # Equations of motion
    u_dot = (Fx_total - F_drag) / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]


def simulate_aero_case(use_drag, use_downforce):

    solution = solve_ivp(
        lambda t, state: four_wheel_3dof_aero_case_ode(
            t,
            state,
            use_drag=use_drag,
            use_downforce=use_downforce
        ),
        [0, 3],
        initial_state,
        t_eval=t_aero,
        rtol=1e-5,
        atol=1e-7,
        max_step=0.05
    )

    return solution.y

state_no_aero = simulate_aero_case(use_drag=False, use_downforce=False)
state_drag_only = simulate_aero_case(use_drag=True, use_downforce=False)
state_downforce_only = simulate_aero_case(use_drag=False, use_downforce=True)
state_full_aero = simulate_aero_case(use_drag=True, use_downforce=True)

u_no_aero = state_no_aero[0]
r_no_aero = state_no_aero[2]

u_drag_only = state_drag_only[0]
r_drag_only = state_drag_only[2]

u_downforce_only = state_downforce_only[0]
r_downforce_only = state_downforce_only[2]

u_full_aero = state_full_aero[0]
r_full_aero = state_full_aero[2]

plt.figure(figsize=(9, 6))

plt.plot(
    t_aero,
    u_no_aero,
    label="No aero"
)

plt.plot(
    t_aero,
    u_drag_only,
    label="Drag only"
)

plt.plot(
    t_aero,
    u_downforce_only,
    label="Downforce only"
)

plt.plot(
    t_aero,
    u_full_aero,
    linestyle="--",
    label="Drag + downforce"
)

plt.axvline(1.0, linestyle="--")
plt.axvline(2.0, linestyle="--")

plt.xlabel("Time [s]")
plt.ylabel("Longitudinal velocity [m/s]")
plt.title("Longitudinal Velocity - Aerodynamic Effect Decomposition")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 6))

plt.plot(
    t_aero,
    np.rad2deg(r_no_aero),
    label="No aero"
)

plt.plot(
    t_aero,
    np.rad2deg(r_drag_only),
    label="Drag only"
)

plt.plot(
    t_aero,
    np.rad2deg(r_downforce_only),
    label="Downforce only"
)

plt.plot(
    t_aero,
    np.rad2deg(r_full_aero),
    linestyle="--",
    label="Drag + downforce"
)

plt.axvline(1.0, linestyle="--")
plt.axvline(2.0, linestyle="--")

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate - Aerodynamic Effect Decomposition")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 21.7. Aerodynamic Speed Sensitivity
# 
# Aerodynamic forces increase with the square of vehicle speed:
# 
# $$
# F_{drag}
# =
# \frac{1}{2}\rho C_DA u^2
# $$
# 
# $$
# F_{down}
# =
# \frac{1}{2}\rho C_LA u^2
# $$
# 
# Therefore, the influence of aerodynamics is strongly speed-dependent.
# 
# At low speed, aerodynamic forces are relatively small compared with vehicle weight and tire forces.
# 
# At high speed, aerodynamic downforce can significantly increase tire vertical loads and available tire force, while aerodynamic drag increasingly reduces longitudinal performance.
# 
# The following analysis compares the aerodynamic model at several initial vehicle speeds.

# In[64]:


# ==========================================
# 21.7. AERODYNAMIC SPEED SENSITIVITY
# ==========================================

speed_cases = np.array([
    10.0,
    15.0,
    20.0,
    25.0,
    30.0
])

drag_cases = calculate_aerodynamic_drag(speed_cases)
downforce_cases = calculate_aerodynamic_downforce(speed_cases)

for speed, drag, downforce in zip(
    speed_cases,
    drag_cases,
    downforce_cases
):
    print(
        f"u = {speed:4.1f} m/s | "
        f"Drag = {drag:7.2f} N | "
        f"Downforce = {downforce:7.2f} N"
    )

total_vertical_load_cases = m * g + downforce_cases

plt.figure(figsize=(9, 6))

plt.plot(
    speed_cases,
    total_vertical_load_cases,
    marker="o"
)

plt.xlabel("Vehicle speed [m/s]")
plt.ylabel("Total vertical load [N]")
plt.title("Total Vertical Load vs Vehicle Speed")

plt.grid(True)
plt.tight_layout()

plt.show()

vertical_load_increase_percent = (
    downforce_cases / (m * g)
) * 100.0

for speed, increase in zip(
    speed_cases,
    vertical_load_increase_percent
):
    print(
        f"u = {speed:4.1f} m/s | "
        f"Vertical load increase = {increase:6.2f}%"
    )

speed_cases_dynamic = [10.0, 15.0, 20.0, 25.0, 30.0]

yaw_rate_cases = {}

for u0 in speed_cases_dynamic:

    initial_state_speed = [
        u0,
        0.0,
        0.0
    ]

    solution = solve_ivp(
        four_wheel_3dof_aero_case_ode,
        [0, 2],
        initial_state_speed,
        t_eval=np.linspace(0, 2, 201),
        args=(True, True),
        rtol=1e-5,
        atol=1e-7,
        max_step=0.05
    )

    yaw_rate_cases[u0] = np.rad2deg(solution.y[2])

t_speed_sensitivity = np.linspace(0, 2, 201)

plt.figure(figsize=(9, 6))

for u0 in speed_cases_dynamic:
    plt.plot(
        t_speed_sensitivity,
        yaw_rate_cases[u0],
        label=f"{u0:.0f} m/s"
    )

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate - Speed Sensitivity with Aero")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# ### 21.8. Aerodynamic Model Summary
# 
# The four-wheel 3DOF model was extended with aerodynamic drag and aerodynamic
# downforce.
# 
# Aerodynamic drag is described by:
# 
# $$
# F_{drag}
# =
# \frac{1}{2}\rho C_DA u^2
# $$
# 
# and acts opposite to the vehicle longitudinal motion.
# 
# Aerodynamic downforce is described by:
# 
# $$
# F_{down}
# =
# \frac{1}{2}\rho C_LA u^2
# $$
# 
# and increases the vertical load acting on the tires.
# 
# The total downforce is distributed between the front and rear axles according
# to a prescribed aerodynamic balance.
# 
# The resulting tire vertical loads are used to update the available tire force:
# 
# $$
# F_{\max,i}
# =
# \mu F_{z,i}
# $$
# 
# The aerodynamic effect decomposition demonstrated that:
# 
# - aerodynamic drag primarily affects longitudinal velocity,
# - aerodynamic downforce primarily affects tire force capability,
# - downforce reduces the severity of per-wheel friction limitations during
#   combined cornering and braking,
# - the influence of aerodynamic forces increases strongly with vehicle speed,
# - the complete vehicle response results from the interaction between drag,
#   downforce, nonlinear tire forces and load transfer.
# 
# The speed sensitivity analysis demonstrated increasingly nonlinear transient
# yaw response at higher vehicle speeds.
# 
# The current aerodynamic model is simplified and assumes:
# 
# - constant $C_DA$,
# - constant $C_LA$,
# - constant aerodynamic balance,
# - no ride-height sensitivity,
# - no pitch sensitivity,
# - no yaw sensitivity,
# - no aerodynamic map,
# - no ground-effect variation.
# 
# The current lateral load-transfer model also uses the approximation:
# 
# $$
# a_y \approx ur
# $$
# 
# which is most appropriate for quasi-steady conditions and may reduce the
# accuracy of high-speed transient simulations.
# 
# Despite these limitations, the model captures the main first-order influence
# of aerodynamic drag and downforce on vehicle dynamics.

# ## 22. Validation, Motorsport Analysis and Model Assessment
# 
# The validation hierarchy used in this project is:
# 
# $$
# \boxed{
# \text{Equations}
# \rightarrow
# \text{Analytical Validation}
# \rightarrow
# \text{Numerical Consistency}
# \rightarrow
# \text{Physical Plausibility}
# \rightarrow
# \text{Telemetry Validation}
# }
# $$
# 
# The final stage of the 3DOF project focuses on model validation, sensitivity
# analysis, motorsport interpretation and preparation for comparison with
# telemetry data.
# 
# The goal is not only to confirm that the model runs without numerical errors,
# but also to determine whether its response is physically plausible and
# consistent with vehicle dynamics theory.
# 
# ---
# 
# ### 22.1. Validation Strategy
# 
# The model is validated at several levels.
# 
# #### 1. Mathematical sanity checks
# 
# The equations and sign conventions are checked for consistency.
# 
# Examples include:
# 
# - positive steering input produces the expected yaw direction,
# - tire force signs are consistent with slip angle convention,
# - total vertical load is conserved,
# - aerodynamic load is correctly distributed,
# - friction limits are respected.
# 
# #### 2. Analytical validation
# 
# Where analytical solutions are available, numerical simulation results are
# compared directly against theoretical predictions.
# 
# This is particularly important for the linear bicycle model.
# 
# Examples include:
# 
# - steady-state yaw rate gain,
# - understeer gradient,
# - characteristic speed,
# - steady-state sideslip behaviour.
# 
# #### 3. Numerical consistency
# 
# Different implementations of the same physical behaviour are compared.
# 
# For example:
# 
# - linear bicycle model vs full 3DOF at small steering angles,
# - bicycle model vs four-wheel model,
# - static tire limits vs load-transfer-dependent tire limits.
# 
# If the additional nonlinear effects are weak, the more complex model should
# approach the simpler model.
# 
# #### 4. Physical plausibility
# 
# Simulation results are checked against expected vehicle behaviour.
# 
# Examples include:
# 
# - increasing speed changes yaw response,
# - increasing tire grip increases cornering capability,
# - load transfer changes inside/outside tire forces,
# - braking in a corner creates combined-slip effects,
# - aerodynamic downforce increases tire force capability.
# 
# #### 5. Experimental or telemetry validation
# 
# The final validation level compares simulation outputs with measured or
# simulated telemetry data.
# 
# Typical comparison channels include:
# 
# $$
# u(t), \quad r(t), \quad a_y(t), \quad \delta(t)
# $$
# 
# and later also distance-based signals:
# 
# $$
# u(s), \quad r(s), \quad a_y(s)
# $$
# 
# The objective is to quantify the difference between model predictions and
# reference data rather than relying only on visual comparison.
# 
# 

# ### 22.2. Standard Manoeuvre Validation
# 
# | Manoeuvre | Main Validation Objective | Expected Behaviour |
# |---|---|---|
# | Step Steer | Linear transient response | Stable yaw response and correct steady-state value |
# | Ramp Steer | Smooth nonlinear transition | Continuous response without discontinuities |
# | Sine Steer | Dynamic response and phase behaviour | Stable, symmetric response |
# | Large Step Steer | Tire force saturation | Nonlinear model departs from linear prediction |
# | Braking in Turn | Combined slip | Per-wheel force limitation and yaw moment changes |
# | Aero Combined Manoeuvre | Aero interaction | Drag reduces speed and downforce increases tire capability |
# 
# The 3DOF model is evaluated using a set of standard manoeuvres that test
# different aspects of vehicle response.
# 
# Each manoeuvre is used to verify a specific part of the model rather than
# serving only as a visualization.
# 
# #### Step Steer
# 
# A step steer input is used to evaluate the transient yaw response of the vehicle.
# 
# The main quantities of interest are:
# 
# $$
# r(t), \quad v(t), \quad \beta(t), \quad a_y(t)
# $$
# 
# The response is checked for:
# 
# - correct yaw direction,
# - stable convergence,
# - steady-state yaw rate,
# - overshoot,
# - rise time,
# - settling time.
# 
# For small steering inputs, the steady-state response should agree closely with
# the analytical linear bicycle model.
# 
# ---
# 
# #### Ramp Steer
# 
# A ramp steer input introduces steering gradually and is useful for evaluating
# how the model transitions from the linear region toward nonlinear tire behaviour.
# 
# The response should remain smooth and free from non-physical discontinuities.
# 
# ---
# 
# #### Sine Steer
# 
# A sine steer input evaluates the dynamic response of the vehicle to continuously
# changing steering input.
# 
# This test is useful for checking:
# 
# - response symmetry,
# - phase lag,
# - transient stability,
# - numerical robustness.
# 
# ---
# 
# #### Large Step Steer
# 
# A larger steering input is used to move the tire model into the nonlinear
# operating range.
# 
# This manoeuvre demonstrates the difference between:
# 
# $$
# F_y = -C_\alpha \alpha
# $$
# 
# and the nonlinear tire model with force saturation.
# 
# The nonlinear model should deviate increasingly from the linear prediction as
# the tire slip angles increase.
# 
# ---
# 
# #### Braking in a Turn
# 
# The combined steering and braking manoeuvre is used to validate the interaction
# between lateral and longitudinal tire forces.
# 
# This test checks:
# 
# - per-wheel friction limits,
# - left-right force asymmetry,
# - braking-induced yaw moment,
# - combined-slip behaviour.
# 
# ---
# 
# #### Aero Combined Manoeuvre
# 
# The same combined manoeuvre is repeated with aerodynamic drag and downforce.
# 
# This verifies that:
# 
# - drag reduces longitudinal velocity,
# - downforce increases tire vertical loads,
# - tire force capability increases with speed,
# - the vehicle response changes consistently with aerodynamic loading.

# In[65]:


# ==========================================
# 22.2. STANDARD MANOEUVRE VALIDATION
# ==========================================

print("Standard Manoeuvre Validation")

print(
    f"Step steer steady-state yaw rate: "
    f"{np.rad2deg(r_ss):.4f} deg/s"
)

print(
    f"Step steer yaw rate gain: "
    f"{yaw_rate_gain:.4f} 1/s"
)

print(
    f"Rise time: "
    f"{rise_time:.4f} s"
)

print(
    f"Settling time: "
    f"{settling_time:.4f} s"
)

print(
    f"Overshoot: "
    f"{overshoot:.2f} %"
)


# The standard manoeuvre tests confirm that the model behaves consistently
# across linear, nonlinear, transient and combined operating conditions.
# 
# The next validation step compares the different model formulations directly,
# starting with the linear bicycle model and the nonlinear 3DOF model.

# ### 22.3. Linear vs Nonlinear Model Validation
# 
# The nonlinear 3DOF model should converge toward the linear model in the
# small-slip-angle region.
# 
# For small tire slip angles:
# 
# $$
# F_y \approx -C_\alpha \alpha
# $$
# 
# therefore the linear and nonlinear tire models should produce nearly identical
# vehicle response.
# 
# At larger steering inputs, tire saturation becomes important and the nonlinear
# model should increasingly deviate from the linear prediction.
# 
# Two steering cases are compared:
# 
# - small step steer: $\delta = 0.5^\circ$,
# - large step steer: $\delta = 5^\circ$.
# 
# The expected behaviour is:
# 
# $$
# \delta \rightarrow 0
# \quad \Rightarrow \quad
# \text{linear model} \approx \text{nonlinear model}
# $$
# 
# while for larger steering inputs:
# 
# $$
# |\alpha| \uparrow
# \quad \Rightarrow \quad
# \text{nonlinear tire saturation becomes significant}
# $$

# In[66]:


# ==========================================
# 22.3. LINEAR VS NONLINEAR MODEL VALIDATION
# ==========================================

r_small_linear_final = np.rad2deg(r_3dof[-1])
r_small_nonlinear_final = np.rad2deg(r_3dof_nonlinear[-1])

small_step_difference = (r_small_nonlinear_final - r_small_linear_final)
small_step_difference_percent = (small_step_difference / r_small_linear_final) * 100.00

print("SMALL STEP STEER - LINEAR VS NONLINEAR")
print("--------------------------------------")

print(
    f"Linear final yaw rate:     "
    f"{r_small_linear_final:.4f} deg/s"
)

print(
    f"Nonlinear final yaw rate:  "
    f"{r_small_nonlinear_final:.4f} deg/s"
)

print(
    f"Difference:                "
    f"{small_step_difference:.4f} deg/s"
)

print(
    f"Relative difference:       "
    f"{small_step_difference_percent:.4f} %"
)

plt.figure(figsize=(9, 6))

plt.plot(
    t_3dof,
    np.rad2deg(r_3dof),
    label="Linear tire model"
)

plt.plot(
    t_nonlinear,
    np.rad2deg(r_3dof_nonlinear),
    linestyle="--",
    label="Nonlinear tire model"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Linear vs Nonlinear Model - Small Step Steer")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

r_large_linear_final = np.rad2deg(r_large_linear[-1])
r_large_nonlinear_final = np.rad2deg(r_large_nonlinear[-1])

large_step_difference = (r_large_nonlinear_final - r_large_linear_final)
large_step_difference_percent = (large_step_difference / r_large_linear_final) * 100.00

print("LARGE STEP STEER - LINEAR VS NONLINEAR")
print("--------------------------------------")

print(
    f"Linear final yaw rate:     "
    f"{r_large_linear_final:.4f} deg/s"
)

print(
    f"Nonlinear final yaw rate:  "
    f"{r_large_nonlinear_final:.4f} deg/s"
)

print(
    f"Difference:                "
    f"{large_step_difference:.4f} deg/s"
)

print(
    f"Relative difference:       "
    f"{large_step_difference_percent:.2f} %"
)

plt.figure(figsize=(9, 6))

plt.plot(
    t_large_step,
    np.rad2deg(r_large_linear),
    label="Linear tire model"
)

plt.plot(
    t_large_step,
    np.rad2deg(r_large_nonlinear),
    linestyle="--",
    label="Nonlinear tire model"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Linear vs Nonlinear Model - Large Step Steer")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# #### Linear vs Nonlinear Validation Results
# 
# For the small $0.5^\circ$ step steer, the two models produced:
# 
# $$
# r_{\mathrm{linear}} = 4.4453^\circ/s
# $$
# 
# $$
# r_{\mathrm{nonlinear}} = 4.4447^\circ/s
# $$
# 
# with a relative difference of only:
# 
# $$
# -0.012\%
# $$
# 
# This confirms that the nonlinear tire formulation correctly approaches the
# linear tire model in the small-slip-angle region.
# 
# For the larger $5^\circ$ step steer:
# 
# $$
# r_{\mathrm{linear}} = 40.6753^\circ/s
# $$
# 
# $$
# r_{\mathrm{nonlinear}} = 40.3046^\circ/s
# $$
# 
# resulting in a relative difference of:
# 
# $$
# -0.91\%
# $$
# 
# The nonlinear model therefore predicts a slightly lower yaw response as tire
# slip angles increase.
# 
# The difference remains moderate because the tires are entering the nonlinear
# region gradually rather than operating in deep saturation.
# 
# The comparison confirms two important properties of the model:
# 
# $$
# \boxed{
# \text{Small slip angles}
# \Rightarrow
# \text{Linear and nonlinear models converge}
# }
# $$
# 
# $$
# \boxed{
# \text{Increasing slip angles}
# \Rightarrow
# \text{Nonlinear tire behaviour becomes increasingly important}
# }
# $$

# ### 22.4. Sensitivity Analysis
# 
# Sensitivity analysis is used to determine how changes in key vehicle parameters
# influence the dynamic response of the 3DOF model.
# 
# Only one parameter is changed at a time while all remaining parameters are kept
# constant.
# 
# This allows the influence of each parameter to be isolated.
# 
# The first parameters investigated are:
# 
# - front cornering stiffness $C_f$,
# - rear cornering stiffness $C_r$,
# - yaw moment of inertia $I_z$,
# - tire-road friction coefficient $\mu$.
# 
# The analysis focuses mainly on:
# 
# $$
# r(t)
# $$
# 
# and selected response metrics such as:
# 
# $$
# r_{ss}, \quad r_{peak}
# $$
# 
# The objective is not only to identify numerical changes, but also to interpret
# them from a vehicle dynamics and motorsport perspective.

# In[67]:


# ==========================================
# 22.4. SENSITIVITY ANALYSIS
# ==========================================

def sensitivity_steering_input(t):
    if t < 1.0:
        return 0.0

    return np.deg2rad(0.5)

def sensitivity_ode_cornering_stiffness(t, state, Cf_test, Cr_test):
    u, v, r = state

    delta = sensitivity_steering_input(t)

    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    Cf_wheel_test = Cf_test / 2.0
    Cr_wheel_test = Cr_test / 2.0

    # Static vertical loads for a clean sensitivity comparison
    Fy_max_fl = mu * Fz_fl_static
    Fy_max_fr = mu * Fz_fr_static
    Fy_max_rl = mu * Fz_rl_static
    Fy_max_rr = mu * Fz_rr_static

    Fy_fl = nonlinear_lateral_force(alpha_fl, Cf_wheel_test, Fy_max_fl)
    Fy_fr = nonlinear_lateral_force(alpha_fr, Cf_wheel_test, Fy_max_fr)
    Fy_rl = nonlinear_lateral_force(alpha_rl, Cr_wheel_test, Fy_max_rl)
    Fy_rr = nonlinear_lateral_force(alpha_rr, Cr_wheel_test, Fy_max_rr)

    Fx_fl = 0.0
    Fx_fr = 0.0
    Fx_rl = 0.0
    Fx_rr = 0.0

    (
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    ) = transform_combined_tire_forces(
        Fx_fl,
        Fy_fl,
        Fx_fr,
        Fy_fr,
        Fx_rl,
        Fy_rl,
        Fx_rr,
        Fy_rr,
        delta
    )

    (
        Fx_total,
        Fy_total,
        Mz_total
    ) = calculate_four_wheel_force_sums(
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    )

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

Cf_cases = [
    0.8 * Cf,
    1.0 * Cf,
    1.2 * Cf
]

t_sensitivity = np.linspace(0, 3, 301)

yaw_rate_Cf_cases = {}

for Cf_test in Cf_cases:

    solution = solve_ivp(
        sensitivity_ode_cornering_stiffness,
        [0, 3],
        [15.0, 0.0, 0.0],
        t_eval=t_sensitivity,
        args=(Cf_test, Cr),
        rtol=1e-6,
        atol=1e-8,
        max_step=0.02
    )

    yaw_rate_Cf_cases[Cf_test] = np.rad2deg(solution.y[2])


plt.figure(figsize=(9, 6))

for Cf_test in Cf_cases:

    percentage = 100.0 * Cf_test / Cf

    plt.plot(
        t_sensitivity,
        yaw_rate_Cf_cases[Cf_test],
        label=f"Cf = {percentage:.0f}%"
    )

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Sensitivity to Front Cornering Stiffness")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# Increasing front cornering stiffness increases the yaw-rate response for the same steering input.
# 
# A higher $C_f$ allows the front axle to generate larger lateral force for a given slip angle, which increases the yaw moment acting on the vehicle.
# 
# For the tested $0.5^\circ$ step steer:
# 
# $$
# C_f \uparrow
# \Rightarrow
# r_{ss} \uparrow
# $$
# 
# while reducing front cornering stiffness produces a lower steady-state yaw rate.
# 
# This demonstrates the sensitivity of vehicle balance and yaw response to front-axle tire characteristics.

# In[68]:


Cr_cases = [
    0.8 * Cr,
    1.0 * Cr,
    1.2 * Cr
]

yaw_rate_Cr_cases = {}

for Cr_test in Cr_cases:

    solution = solve_ivp(
        sensitivity_ode_cornering_stiffness,
        [0, 3],
        [15.0, 0.0, 0.0],
        t_eval=t_sensitivity,
        args=(Cf, Cr_test),
        rtol=1e-6,
        atol=1e-8,
        max_step=0.02
    )

    yaw_rate_Cr_cases[Cr_test] = np.rad2deg(
        solution.y[2]
    )

plt.figure(figsize=(9, 6))

for Cr_test in Cr_cases:

    percentage = 100.0 * Cr_test / Cr

    plt.plot(
        t_sensitivity,
        yaw_rate_Cr_cases[Cr_test],
        label=f"Cr = {percentage:.0f}%"
    )

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Sensitivity to Rear Cornering Stiffness")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()
plt.close()


# Increasing rear cornering stiffness reduces the steady-state yaw-rate response
# for the same steering input.
# 
# A higher $C_r$ allows the rear axle to generate greater lateral force for a
# given rear slip angle. Because this force acts behind the centre of gravity,
# it produces a larger stabilizing yaw moment.
# 
# Therefore:
# 
# $$
# C_r \uparrow
# \Rightarrow
# r_{ss} \downarrow
# $$
# 
# while reducing rear cornering stiffness increases yaw response and shifts the
# vehicle balance toward a more responsive, less stable condition.

# In[69]:


def sensitivity_ode_yaw_inertia(t, state, Iz_test):

    u, v, r = state

    delta = sensitivity_steering_input(t)

    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    Fy_max_fl = mu * Fz_fl_static
    Fy_max_fr = mu * Fz_fr_static
    Fy_max_rl = mu * Fz_rl_static
    Fy_max_rr = mu * Fz_rr_static

    Fy_fl = nonlinear_lateral_force(alpha_fl, Cf / 2.0, Fy_max_fl)
    Fy_fr = nonlinear_lateral_force(alpha_fr, Cf / 2.0, Fy_max_fr)
    Fy_rl = nonlinear_lateral_force(alpha_rl, Cr / 2.0, Fy_max_rl)
    Fy_rr = nonlinear_lateral_force(alpha_rr, Cr / 2.0, Fy_max_rr)

    Fx_fl = 0.0
    Fx_fr = 0.0
    Fx_rl = 0.0
    Fx_rr = 0.0

    (
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    ) = transform_combined_tire_forces(
        Fx_fl,
        Fy_fl,
        Fx_fr,
        Fy_fr,
        Fx_rl,
        Fy_rl,
        Fx_rr,
        Fy_rr,
        delta
    )

    (
        Fx_total,
        Fy_total,
        Mz_total
    ) = calculate_four_wheel_force_sums(
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    )

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz_test

    return [u_dot, v_dot, r_dot]

Iz_cases = [
    0.8 * Iz,
    1.0 * Iz,
    1.2 * Iz
]

yaw_rate_Iz_cases = {}

for Iz_test in Iz_cases:

    solution = solve_ivp(
        sensitivity_ode_yaw_inertia,
        [0, 3],
        [15.0, 0.0, 0.0],
        t_eval=t_sensitivity,
        args=(Iz_test,),
        rtol=1e-6,
        atol=1e-8,
        max_step=0.02
    )

    yaw_rate_Iz_cases[Iz_test] = np.rad2deg(
        solution.y[2]
    )

plt.figure(figsize=(9, 6))

for Iz_test in Iz_cases:

    percentage = 100.0 * Iz_test / Iz

    plt.plot(
        t_sensitivity,
        yaw_rate_Iz_cases[Iz_test],
        label=f"Iz = {percentage:.0f}%"
    )

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Sensitivity to Yaw Moment of Inertia")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# Increasing yaw moment of inertia slows the transient yaw response of the vehicle.
# 
# From the yaw equation:
# 
# $$
# \dot{r}
# =
# \frac{M_z}{I_z}
# $$
# 
# a lower yaw inertia produces a larger yaw acceleration for the same applied
# yaw moment.
# 
# Therefore:
# 
# $$
# I_z \downarrow
# \Rightarrow
# \text{faster yaw response}
# $$
# 
# while:
# 
# $$
# I_z \uparrow
# \Rightarrow
# \text{slower yaw response}
# $$
# 
# The steady-state yaw rate remains nearly unchanged because, at steady state:
# 
# $$
# \dot{r}=0
# $$
# 
# and the yaw inertia no longer affects the moment equilibrium.
# 
# This demonstrates that yaw inertia primarily influences transient vehicle
# response rather than steady-state handling balance.

# In[70]:


def sensitivity_ode_mu_small_steer(t, state, mu_test):

    u, v, r = state

    delta = sensitivity_steering_input(t)

    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    Fy_max_fl = mu_test * Fz_fl_static
    Fy_max_fr = mu_test * Fz_fr_static
    Fy_max_rl = mu_test * Fz_rl_static
    Fy_max_rr = mu_test * Fz_rr_static

    Fy_fl = nonlinear_lateral_force(
        alpha_fl,
        Cf / 2.0,
        Fy_max_fl
    )

    Fy_fr = nonlinear_lateral_force(
        alpha_fr,
        Cf / 2.0,
        Fy_max_fr
    )

    Fy_rl = nonlinear_lateral_force(
        alpha_rl,
        Cr / 2.0,
        Fy_max_rl
    )

    Fy_rr = nonlinear_lateral_force(
        alpha_rr,
        Cr / 2.0,
        Fy_max_rr
    )

    Fx_fl = 0.0
    Fx_fr = 0.0
    Fx_rl = 0.0
    Fx_rr = 0.0

    (
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    ) = transform_combined_tire_forces(
        Fx_fl,
        Fy_fl,
        Fx_fr,
        Fy_fr,
        Fx_rl,
        Fy_rl,
        Fx_rr,
        Fy_rr,
        delta
    )

    (
        Fx_total,
        Fy_total,
        Mz_total
    ) = calculate_four_wheel_force_sums(
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    )

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

mu_cases = [
    0.8 * mu,
    1.0 * mu,
    1.2 * mu
]

yaw_rate_mu_cases = {}

for mu_test in mu_cases:

    solution = solve_ivp(
        sensitivity_ode_mu_small_steer,
        [0, 3],
        [15.0, 0.0, 0.0],
        t_eval=t_sensitivity,
        args=(mu_test,),
        rtol=1e-6,
        atol=1e-8,
        max_step=0.02
    )

    yaw_rate_mu_cases[mu_test] = np.rad2deg(
        solution.y[2]
    )

plt.figure(figsize=(9, 6))

for mu_test in mu_cases:

    percentage = 100.0 * mu_test / mu

    plt.plot(
        t_sensitivity,
        yaw_rate_mu_cases[mu_test],
        label=f"mu = {percentage:.0f}%"
    )

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Sensitivity to Tire-Road Friction Coefficient")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# At the small $0.5^\circ$ steering input, changing the tire-road friction
# coefficient produces almost no visible change in yaw-rate response.
# 
# This occurs because the tires operate in the approximately linear region of
# the nonlinear tire model.
# 
# For small slip angles:
# 
# $$
# \tanh(x) \approx x
# $$
# 
# therefore:
# 
# $$
# F_y
# =
# -F_{y,\max}
# \tanh
# \left(
# \frac{C_\alpha \alpha}{F_{y,\max}}
# \right)
# \approx
# -C_\alpha \alpha
# $$
# 
# As a result, the friction limit:
# 
# $$
# F_{y,\max} = \mu F_z
# $$
# 
# has little influence until the tire approaches saturation.
# 
# This demonstrates that cornering stiffness primarily governs small-slip-angle
# response, while the friction coefficient becomes increasingly important near
# the tire force limit.

# In[71]:


def sensitivity_large_steering_input(t):

    if t < 1.0:
        return 0.0

    return np.deg2rad(5.0)

def sensitivity_ode_mu_large_steer(t, state, mu_test):

    u, v, r = state

    delta = sensitivity_large_steering_input(t)

    (alpha_fl, alpha_fr, alpha_rl, alpha_rr) = calculate_wheel_slip_angles(u, v, r, delta)

    Fy_max_fl = mu_test * Fz_fl_static
    Fy_max_fr = mu_test * Fz_fr_static
    Fy_max_rl = mu_test * Fz_rl_static
    Fy_max_rr = mu_test * Fz_rr_static

    Fy_fl = nonlinear_lateral_force(
        alpha_fl,
        Cf / 2.0,
        Fy_max_fl
    )

    Fy_fr = nonlinear_lateral_force(
        alpha_fr,
        Cf / 2.0,
        Fy_max_fr
    )

    Fy_rl = nonlinear_lateral_force(
        alpha_rl,
        Cr / 2.0,
        Fy_max_rl
    )

    Fy_rr = nonlinear_lateral_force(
        alpha_rr,
        Cr / 2.0,
        Fy_max_rr
    )

    Fx_fl = 0.0
    Fx_fr = 0.0
    Fx_rl = 0.0
    Fx_rr = 0.0

    (
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    ) = transform_combined_tire_forces(
        Fx_fl,
        Fy_fl,
        Fx_fr,
        Fy_fr,
        Fx_rl,
        Fy_rl,
        Fx_rr,
        Fy_rr,
        delta
    )

    (
        Fx_total,
        Fy_total,
        Mz_total
    ) = calculate_four_wheel_force_sums(
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    )

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [u_dot, v_dot, r_dot]

mu_cases = [
    0.8 * mu,
    1.0 * mu,
    1.2 * mu
]

yaw_rate_mu_cases = {}

for mu_test in mu_cases:

    solution = solve_ivp(
        sensitivity_ode_mu_large_steer,
        [0, 3],
        [15.0, 0.0, 0.0],
        t_eval=t_sensitivity,
        args=(mu_test,),
        rtol=1e-6,
        atol=1e-8,
        max_step=0.02
    )

    yaw_rate_mu_cases[mu_test] = np.rad2deg(
        solution.y[2]
    )

plt.figure(figsize=(9, 6))

for mu_test in mu_cases:

    percentage = 100.0 * mu_test / mu

    plt.plot(
        t_sensitivity,
        yaw_rate_mu_cases[mu_test],
        label=f"mu = {percentage:.0f}%"
    )

plt.axvline(
    1.0,
    linestyle="--",
    label="Steering input"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Yaw Rate Sensitivity to Tire-Road Friction Coefficient")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()


# For the larger $5^\circ$ steering input, the influence of the tire-road
# friction coefficient becomes clearly visible.
# 
# As the tire operates closer to its nonlinear force limit:
# 
# $$
# F_{y,\max} = \mu F_z
# $$
# 
# changes in $\mu$ directly affect the available lateral force.
# 
# Therefore:
# 
# $$
# \mu \uparrow
# \Rightarrow
# F_{y,\max} \uparrow
# \Rightarrow
# \text{greater yaw-rate response}
# $$
# 
# while a lower friction coefficient reduces the available lateral force and
# produces a smaller yaw response.
# 
# This confirms that the friction coefficient mainly affects vehicle behaviour
# when the tire operates closer to saturation, while small-slip-angle response is
# governed primarily by cornering stiffness.

# ### 22.5. Motorsport Setup Interpretation
# 
# The sensitivity analysis can be interpreted in terms of vehicle balance and
# motorsport setup philosophy.
# 
# The model parameters should not be treated as direct one-to-one equivalents of
# individual setup changes.
# 
# In a real vehicle, parameters such as tire cornering stiffness, available grip
# and load transfer are influenced simultaneously by:
# 
# - tire pressure,
# - camber,
# - toe,
# - suspension geometry,
# - roll stiffness distribution,
# - tire temperature,
# - vertical load,
# - aerodynamic balance,
# - differential settings.
# 
# The present analysis therefore provides a first-order interpretation of how
# changes in axle capability and vehicle properties affect handling response.
# 
# #### Front Cornering Stiffness
# 
# The sensitivity analysis showed:
# 
# $$
# C_f \uparrow
# \Rightarrow
# r_{ss} \uparrow
# $$
# 
# Increasing front-axle cornering stiffness increases the front axle's lateral
# force response for a given slip angle.
# 
# This increases front axle authority and produces a larger yaw response.
# 
# From a handling perspective, this corresponds to a shift toward a more
# responsive front axle and reduced understeer tendency.
# 
# Conversely:
# 
# $$
# C_f \downarrow
# \Rightarrow
# r_{ss} \downarrow
# $$
# 
# which represents reduced front-end authority and a stronger understeer tendency.
# 
# #### Rear Cornering Stiffness
# 
# The rear axle produces a stabilizing yaw moment because its lateral force acts
# behind the vehicle centre of gravity.
# 
# The sensitivity analysis showed:
# 
# $$
# C_r \uparrow
# \Rightarrow
# r_{ss} \downarrow
# $$
# 
# A stronger rear axle therefore increases vehicle stability and reduces yaw
# response for the same steering input.
# 
# Reducing rear cornering stiffness produces the opposite effect:
# 
# $$
# C_r \downarrow
# \Rightarrow
# r_{ss} \uparrow
# $$
# 
# which shifts the handling balance toward greater rotation and a reduced
# stability margin.
# 
# #### Yaw Moment of Inertia
# 
# Yaw moment of inertia primarily affects the transient response of the vehicle.
# 
# From:
# 
# $$
# \dot{r}
# =
# \frac{M_z}{I_z}
# $$
# 
# a lower yaw inertia produces a faster yaw acceleration:
# 
# $$
# I_z \downarrow
# \Rightarrow
# \text{faster yaw response}
# $$
# 
# while:
# 
# $$
# I_z \uparrow
# \Rightarrow
# \text{slower yaw response}
# $$
# 
# The steady-state handling balance remains nearly unchanged.
# 
# This means that mass distribution can strongly influence how quickly the
# vehicle responds without necessarily changing its steady-state cornering
# balance.
# 
# #### Tire-Road Friction Coefficient
# 
# At small steering inputs, changing the friction coefficient had almost no
# effect on yaw response because the tires remained in the approximately linear
# region.
# 
# At larger steering inputs, the influence became visible because the tires
# approached their force limits:
# 
# $$
# F_{y,\max}
# =
# \mu F_z
# $$
# 
# Therefore:
# 
# $$
# \mu \uparrow
# \Rightarrow
# \text{greater nonlinear cornering capability}
# $$
# 
# The friction coefficient primarily controls the available performance envelope,
# while cornering stiffness governs the local tire response at small slip angles.
# 
# | Parameter change | Main vehicle effect | Motorsport interpretation |
# |---|---|---|
# | $C_f \uparrow$ | Higher yaw response | Stronger front axle / less understeer |
# | $C_f \downarrow$ | Lower yaw response | Weaker front axle / more understeer |
# | $C_r \uparrow$ | Lower yaw response | More rear stability |
# | $C_r \downarrow$ | Higher yaw response | More rotation / lower stability margin |
# | $I_z \uparrow$ | Slower transient response | Less agile vehicle response |
# | $I_z \downarrow$ | Faster transient response | More agile vehicle response |
# | $\mu \uparrow$ | Higher force capability near saturation | Larger performance envelope |
# | $\mu \downarrow$ | Earlier saturation | Reduced available grip |
# 
# The sensitivity study demonstrates an important distinction between vehicle
# balance, transient response and performance capability.
# 
# Cornering stiffness distribution primarily affects handling balance.
# 
# Yaw moment of inertia primarily affects transient response.
# 
# The friction coefficient primarily affects the available performance envelope.
# 
# A professional setup analysis must therefore distinguish between:
# 
# $$
# \boxed{
# \text{Balance}
# \neq
# \text{Response}
# \neq
# \text{Grip Level}
# }
# $$

# ### 22.6. Telemetry Input Preparation
# 
# The 3DOF model is prepared for future use with external telemetry data.
# 
# Instead of relying only on predefined steering functions, the model should be
# able to accept measured time-dependent inputs such as:
# 
# $$
# \delta(t)
# $$
# 
# and, where appropriate:
# 
# $$
# u(t)
# $$
# 
# External telemetry typically requires preprocessing before it can be used as a
# model input.
# 
# The main preprocessing steps include:
# 
# - unit conversion,
# - filtering,
# - time synchronization,
# - resampling,
# - interpolation,
# - channel validation.
# 
# A common time base is required so that measured inputs and simulated outputs
# can be compared directly.
# 
# The general workflow is:
# 
# $$
# \boxed{
# \text{Raw Telemetry}
# \rightarrow
# \text{Preprocessing}
# \rightarrow
# \text{Interpolation}
# \rightarrow
# \text{Model Input}
# \rightarrow
# \text{Simulation}
# }
# $$

# In[72]:


# ==========================================
# 22.6. TELEMETRY INPUT PREPARATION
# ==========================================

def create_telemetry_steering_input(time_data, steering_data):
    def steering_input_from_telemetry(t):
        return np.interp(t, time_data, steering_data)
    return steering_input_from_telemetry

telemetry_time_test = np.array([
    0.0,
    1.0,
    2.0,
    3.0
])

telemetry_steering_test = np.deg2rad(
    np.array([
        0.0,
        0.0,
        0.5,
        0.5
    ])
)

telemetry_steering_input = (
    create_telemetry_steering_input(
        telemetry_time_test,
        telemetry_steering_test
    )
)

test_times = [
    0.5,
    1.5,
    2.5
]

for t_test in test_times:
    delta_test = telemetry_steering_input(t_test)
    print(
        f"t = {t_test:.1f} s | "
        f"delta = {np.rad2deg(delta_test):.3f} deg"
    )

def telemetry_ode(t, state, steering_input):

    u, v, r = state

    # Steering angle obtained from telemetry
    delta = steering_input(t)

    (
        alpha_fl,
        alpha_fr,
        alpha_rl,
        alpha_rr
    ) = calculate_wheel_slip_angles(
        u,
        v,
        r,
        delta
    )

    # Static vertical loads
    Fy_max_fl = mu * Fz_fl_static
    Fy_max_fr = mu * Fz_fr_static
    Fy_max_rl = mu * Fz_rl_static
    Fy_max_rr = mu * Fz_rr_static

    # Nonlinear lateral tire forces
    Fy_fl = nonlinear_lateral_force(
        alpha_fl,
        Cf / 2.0,
        Fy_max_fl
    )

    Fy_fr = nonlinear_lateral_force(
        alpha_fr,
        Cf / 2.0,
        Fy_max_fr
    )

    Fy_rl = nonlinear_lateral_force(
        alpha_rl,
        Cr / 2.0,
        Fy_max_rl
    )

    Fy_rr = nonlinear_lateral_force(
        alpha_rr,
        Cr / 2.0,
        Fy_max_rr
    )

    # No longitudinal tire forces in this validation case
    Fx_fl = 0.0
    Fx_fr = 0.0
    Fx_rl = 0.0
    Fx_rr = 0.0

    (
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    ) = transform_combined_tire_forces(
        Fx_fl,
        Fy_fl,
        Fx_fr,
        Fy_fr,
        Fx_rl,
        Fy_rl,
        Fx_rr,
        Fy_rr,
        delta
    )

    (
        Fx_total,
        Fy_total,
        Mz_total
    ) = calculate_four_wheel_force_sums(
        Fx_fl_vehicle,
        Fy_fl_vehicle,
        Fx_fr_vehicle,
        Fy_fr_vehicle,
        Fx_rl_vehicle,
        Fy_rl_vehicle,
        Fx_rr_vehicle,
        Fy_rr_vehicle
    )

    u_dot = Fx_total / m + v * r
    v_dot = Fy_total / m - u * r
    r_dot = Mz_total / Iz

    return [
        u_dot,
        v_dot,
        r_dot
    ]

t_telemetry_sim = np.linspace(telemetry_time_test[0], telemetry_time_test[-1], 1000)

solution_telemetry = solve_ivp(
    telemetry_ode,
    [
        telemetry_time_test[0],
        telemetry_time_test[-1]
    ],
    [
        15.0,
        0.0,
        0.0
    ],
    t_eval=t_telemetry_sim,
    args=(telemetry_steering_input, ),
    rtol=1e-6,
    atol=1e-8,
    max_step=0.02
)

u_telemetry_sim = solution_telemetry.y[0]
v_telemetry_sim = solution_telemetry.y[1]
r_telemetry_sim = solution_telemetry.y[2]

delta_telemetry_sim = np.array([
    telemetry_steering_input(t)
    for t in t_telemetry_sim
])

plt.figure(figsize=(9, 5))

plt.plot(
    t_telemetry_sim,
    np.rad2deg(delta_telemetry_sim)
)

plt.scatter(
    telemetry_time_test,
    np.rad2deg(telemetry_steering_test),
    label="Telemetry samples"
)

plt.xlabel("Time [s]")
plt.ylabel("Steering angle [deg]")
plt.title("Interpolated Telemetry Steering Input")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 5))

plt.plot(
    t_telemetry_sim,
    np.rad2deg(r_telemetry_sim)
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("3DOF Response to Telemetry Steering Input")

plt.grid(True)
plt.tight_layout()

plt.show()


# The telemetry steering interface was validated using synthetic sampled steering data.
# 
# The sampled input was interpolated into a continuous function:
# 
# $$
# \delta = \delta(t)
# $$
# 
# which was then passed directly to the 3DOF model.
# 
# The resulting yaw-rate response followed the interpolated steering input and
# converged to the expected steady-state value for a $0.5^\circ$ steering angle.
# 
# This confirms that the model can accept externally sampled steering data
# without changing the underlying vehicle dynamics equations.

# ### 22.7. Simulation vs Telemetry Comparison
# 
# The 3DOF model is prepared for direct comparison with measured telemetry data.
# 
# The comparison workflow requires:
# 
# - a common time base,
# - measured steering input,
# - measured vehicle response,
# - simulated vehicle response,
# - consistent units and sign conventions.
# 
# The general validation process is:
# 
# $$
# \boxed{
# \text{Telemetry Input}
# \rightarrow
# \text{3DOF Simulation}
# \rightarrow
# \text{Simulation vs Measurement}
# }
# $$
# 
# Typical output channels that may be compared include:
# 
# $$
# r(t)
# $$
# 
# $$
# a_y(t)
# $$
# 
# $$
# u(t)
# $$
# 
# and, if available:
# 
# $$
# v(t)
# $$
# 
# The present section demonstrates the comparison framework using synthetic
# reference data. Real telemetry validation will be performed once an external
# telemetry dataset is available.

# In[73]:


# ==========================================
# 22.7. SIMULATION VS TELEMETRY COMPARISON
# ==========================================

yaw_rate_sim_deg = np.rad2deg(r_telemetry_sim)

yaw_rate_reference_deg = (
    0.98 * yaw_rate_sim_deg + 0.05 * np.sin(2.0 * np.pi * t_telemetry_sim)
)

plt.figure(figsize=(9, 5))

plt.plot(
    t_telemetry_sim,
    yaw_rate_sim_deg,
    label="3DOF simulation"
)

plt.plot(
    t_telemetry_sim,
    yaw_rate_reference_deg,
    linestyle="--",
    label="Synthetic telemetry"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate [deg/s]")
plt.title("Simulation vs Synthetic Telemetry")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

yaw_rate_error_deg = (yaw_rate_reference_deg - yaw_rate_sim_deg)

plt.figure(figsize=(9, 5))

plt.plot(
    t_telemetry_sim,
    yaw_rate_error_deg
)

plt.axhline(
    0.0,
    linestyle="--"
)

plt.xlabel("Time [s]")
plt.ylabel("Yaw rate error [deg/s]")
plt.title("Yaw Rate Error")

plt.grid(True)
plt.tight_layout()

plt.show()


# The comparison framework was validated using synthetic reference data.
# 
# The synthetic telemetry was intentionally generated with a small systematic
# deviation and a periodic disturbance so that the simulated and reference
# signals were similar but not identical.
# 
# The yaw-rate error was defined as:
# 
# $$
# e_r(t)
# =
# r_{\mathrm{reference}}(t)
# -
# r_{\mathrm{simulation}}(t)
# $$
# 
# This error signal forms the basis for quantitative model validation using
# metrics such as RMSE, MAE and peak error.

# ### 22.8. Error Metrics
# 
# A visual comparison between simulation and telemetry is useful, but quantitative
# metrics are required to evaluate model accuracy objectively.
# 
# For the yaw-rate response, the error is defined as:
# 
# $$
# e_r(t)
# =
# r_{\mathrm{reference}}(t)
# -
# r_{\mathrm{simulation}}(t)
# $$
# 
# Several complementary metrics are used.
# 
# #### Mean Absolute Error
# 
# $$
# MAE
# =
# \frac{1}{N}
# \sum_{i=1}^{N}
# |e_i|
# $$
# 
# MAE represents the average magnitude of the prediction error.
# 
# #### Root Mean Square Error
# 
# $$
# RMSE
# =
# \sqrt{
# \frac{1}{N}
# \sum_{i=1}^{N}
# e_i^2
# }
# $$
# 
# RMSE penalizes larger errors more strongly than MAE.
# 
# #### Peak Absolute Error
# 
# $$
# e_{\max}
# =
# \max |e_i|
# $$
# 
# This metric identifies the largest instantaneous deviation between the model
# and the reference signal.
# 
# #### Mean Error
# 
# $$
# \bar{e}
# =
# \frac{1}{N}
# \sum_{i=1}^{N}
# e_i
# $$
# 
# The mean error indicates whether the model has a systematic bias.

# In[74]:


# ==========================================
# 22.8. ERROR METRICS
# ==========================================

yaw_rate_error_deg = (yaw_rate_reference_deg - yaw_rate_sim_deg)
mae_yaw_rate = np.mean(np.abs(yaw_rate_error_deg))
rmse_yaw_rate = np.sqrt(np.mean(yaw_rate_error_deg**2))
peak_error_yaw_rate = np.max(np.abs(yaw_rate_error_deg))
mean_error_yaw_rate = np.mean(yaw_rate_error_deg)

print("Yaw Rate Validation Metrics")
print("---------------------------")

print(
    f"MAE:        "
    f"{mae_yaw_rate:.4f} deg/s"
)

print(
    f"RMSE:       "
    f"{rmse_yaw_rate:.4f} deg/s"
)

print(
    f"Peak error: "
    f"{peak_error_yaw_rate:.4f} deg/s"
)

print(
    f"Mean error: "
    f"{mean_error_yaw_rate:.4f} deg/s"
)


# The error metrics provide complementary information about model accuracy.
# 
# MAE describes the typical magnitude of the prediction error, while RMSE gives
# greater weight to larger deviations.
# 
# The peak absolute error identifies the largest instantaneous mismatch.
# 
# The mean error indicates systematic model bias.
# 
# Together, these metrics provide a more complete validation assessment than a
# visual comparison alone.
# 
# In future validation with real telemetry, the same methodology can be applied
# to additional channels such as yaw rate, lateral acceleration and vehicle
# speed.
# 
# The synthetic validation case produced:
# 
# - MAE = 0.0597 deg/s
# - RMSE = 0.0718 deg/s
# - Peak absolute error = 0.1390 deg/s
# - Mean error = -0.0435 deg/s
# 
# The negative mean error indicates a small systematic overprediction of yaw rate
# by the simulation relative to the synthetic reference signal.
# 
# The larger RMSE compared with MAE confirms the presence of several larger
# instantaneous deviations, while the overall error level remains small.

# ### 22.9. Model Limitations
# 
# The developed 3DOF model captures the main planar vehicle dynamics effects,
# but several important physical phenomena are simplified or omitted.
# 
# The most important limitations are summarized below.
# 
# #### No Roll, Pitch or Heave Dynamics
# 
# The vehicle body is represented only through the planar states:
# 
# $$
# u,\quad v,\quad r
# $$
# 
# Body roll, pitch and heave are not represented dynamically.
# 
# As a result, the model does not include:
# 
# - suspension motion,
# - roll dynamics,
# - pitch dynamics,
# - ride response,
# - transient load transfer caused by suspension compliance and damping.
# 
# These effects require a higher-order model such as a 14DOF vehicle model.
# 
# #### Simplified Vertical Load Transfer
# 
# Lateral load transfer is estimated using a quasi-static approximation.
# 
# The current implementation uses an estimated lateral acceleration:
# 
# $$
# a_y \approx u r
# $$
# 
# rather than the complete expression:
# 
# $$
# a_y = \dot{v} + u r
# $$
# 
# This approximation is sufficient for first-order analysis but can distort
# transient wheel-load predictions during rapid manoeuvres.
# 
# Wheel loads are additionally constrained to remain non-negative rather than
# explicitly modelling wheel lift dynamics.
# 
# #### No Longitudinal Load Transfer
# 
# The model does not currently include longitudinal load transfer caused by
# acceleration and braking.
# 
# Therefore, braking does not dynamically increase front axle vertical load or
# reduce rear axle vertical load.
# 
# This limits the accuracy of combined braking and cornering simulations.
# 
# #### No Wheel Rotational Dynamics
# 
# Wheel angular velocities are not included as state variables.
# 
# Therefore, the model does not calculate longitudinal slip ratio:
# 
# $$
# \kappa
# $$
# 
# from wheel rotational dynamics.
# 
# Longitudinal tire forces are prescribed directly rather than generated from
# wheel torque and slip ratio.
# 
# A higher-order model is required to represent:
# 
# - drive torque,
# - brake torque,
# - wheel inertia,
# - longitudinal slip,
# - ABS behaviour,
# - traction control.
# 
# #### Simplified Combined Slip
# 
# Combined lateral and longitudinal tire forces are limited using a friction
# circle:
# 
# $$
# F_x^2 + F_y^2
# \le
# (\mu F_z)^2
# $$
# 
# However, the current implementation gives priority to the lateral force.
# 
# The lateral force is calculated first and the remaining friction capacity is
# then assigned to the longitudinal force.
# 
# Therefore, braking does not reduce the calculated lateral force directly.
# 
# A more realistic tire model would calculate longitudinal and lateral forces
# simultaneously as functions of:
# 
# $$
# \alpha,\quad \kappa,\quad F_z
# $$
# 
# #### Simplified Tire Model
# 
# The nonlinear tire model is based on a hyperbolic tangent approximation:
# 
# $$
# F_y
# =
# -F_{y,\max}
# \tanh
# \left(
# \frac{C_\alpha \alpha}{F_{y,\max}}
# \right)
# $$
# 
# with:
# 
# $$
# F_{y,\max}
# =
# \mu F_z
# $$
# 
# This model captures:
# 
# - linear cornering stiffness,
# - smooth transition to saturation,
# - vertical-load-dependent force limits.
# 
# However, it does not capture:
# 
# - detailed Pacejka-type tire behaviour,
# - load sensitivity of friction coefficient,
# - camber thrust,
# - temperature effects,
# - pressure effects,
# - transient tire relaxation,
# - hysteresis.
# 
# The friction coefficient is currently treated as constant:
# 
# $$
# \mu = \text{const.}
# $$
# 
# Therefore, tire load sensitivity is not represented:
# 
# $$
# \mu \ne \mu(F_z)
# $$
# 
# in the current model.
# 
# #### Simplified Aerodynamic Model
# 
# Aerodynamic drag and downforce are modelled using:
# 
# $$
# F_D
# =
# \frac{1}{2}
# \rho C_D A u^2
# $$
# 
# and:
# 
# $$
# F_{DF}
# =
# \frac{1}{2}
# \rho C_L A u^2
# $$
# 
# with constant aerodynamic coefficients and constant aerodynamic balance.
# 
# The model does not include aerodynamic sensitivity to:
# 
# - ride height,
# - pitch,
# - roll,
# - yaw angle,
# - steering angle,
# - ground effect variation.
# 
# Therefore, the aerodynamic model should be interpreted as a first-order
# approximation.
# 
# #### Provisional Vehicle Parameters
# 
# Several parameters used in the current model are provisional or estimated.
# 
# These include quantities such as:
# 
# - yaw moment of inertia,
# - cornering stiffness,
# - track widths,
# - centre-of-gravity height,
# - aerodynamic coefficients,
# - aerodynamic balance.
# 
# Therefore, the model is currently better suited for sensitivity studies and
# vehicle dynamics development than for high-fidelity prediction of a specific
# vehicle.
# 
# #### Limited Experimental Validation
# 
# The model has been validated through:
# 
# - analytical comparison,
# - numerical consistency checks,
# - standard manoeuvre testing,
# - linear vs nonlinear comparison,
# - sensitivity analysis,
# - synthetic telemetry comparison.
# 
# However, it has not yet been validated against a dedicated real-world
# telemetry dataset for the complete model configuration.
# 
# Real telemetry validation remains an important future development step.
# 
# Despite these limitations, the model provides a useful platform for studying:
# 
# - planar vehicle dynamics,
# - understeer behaviour,
# - transient yaw response,
# - nonlinear tire saturation,
# - load transfer effects,
# - combined braking and cornering,
# - aerodynamic sensitivity,
# - parameter sensitivity,
# - telemetry-based validation workflows.
# 
# The model should therefore be interpreted as an intermediate vehicle dynamics
# model between the classical bicycle model and higher-order multi-DOF vehicle
# models.

# ### 22.10. Final 3DOF Model Summary
# 
# The developed model represents the planar dynamics of a four-wheel vehicle
# using three primary states:
# 
# $$
# \mathbf{x}
# =
# \begin{bmatrix}
# u \\
# v \\
# r
# \end{bmatrix}
# $$
# 
# where:
# 
# - $u$ is longitudinal velocity,
# - $v$ is lateral velocity,
# - $r$ is yaw rate.
# 
# The governing equations are:
# 
# $$
# \dot{u}
# =
# \frac{\sum F_x}{m}
# +
# vr
# $$
# 
# $$
# \dot{v}
# =
# \frac{\sum F_y}{m}
# -
# ur
# $$
# 
# $$
# \dot{r}
# =
# \frac{\sum M_z}{I_z}
# $$
# 
# The model has been progressively developed from a classical planar vehicle
# model into a nonlinear four-wheel simulation framework.
# 
# #### Model Features
# 
# The final 3DOF model includes:
# 
# - four-wheel vehicle geometry,
# - individual wheel slip angles,
# - front-wheel steering transformation,
# - nonlinear lateral tire forces,
# - per-wheel vertical loads,
# - lateral load transfer,
# - friction-limited tire forces,
# - simplified combined longitudinal and lateral force capability,
# - braking and traction force inputs,
# - aerodynamic drag,
# - aerodynamic downforce,
# - aerodynamic balance,
# - speed sensitivity analysis,
# - parameter sensitivity analysis,
# - telemetry steering input,
# - simulation-to-telemetry comparison framework,
# - quantitative validation metrics.
# 
# #### Model Development Path
# 
# The model development followed a progressive validation-oriented approach:
# 
# $$
# \text{Linear Bicycle Model}
# $$
# 
# $$
# \downarrow
# $$
# 
# $$
# \text{Full Planar 3DOF Model}
# $$
# 
# $$
# \downarrow
# $$
# 
# $$
# \text{Nonlinear Tire Model}
# $$
# 
# $$
# \downarrow
# $$
# 
# $$
# \text{Four-Wheel Vehicle Model}
# $$
# 
# $$
# \downarrow
# $$
# 
# $$
# \text{Load Transfer}
# $$
# 
# $$
# \downarrow
# $$
# 
# $$
# \text{Combined Tire Forces}
# $$
# 
# $$
# \downarrow
# $$
# 
# $$
# \text{Aerodynamic Model}
# $$
# 
# $$
# \downarrow
# $$
# 
# $$
# \text{Validation and Telemetry Interface}
# $$
# 
# #### Validation Strategy
# 
# The model was validated using several complementary methods:
# 
# 1. analytical comparison with the linear bicycle model,
# 2. numerical comparison between simplified and extended models,
# 3. standard steering manoeuvres,
# 4. small-angle linearity checks,
# 5. nonlinear large-steering manoeuvres,
# 6. sensitivity studies,
# 7. aerodynamic decomposition,
# 8. synthetic telemetry input and output comparison,
# 9. quantitative error metrics.
# 
# This layered validation approach reduces the risk of introducing model errors
# while progressively increasing physical complexity.
# 
# #### Main Vehicle Dynamics Conclusions
# 
# The model reproduced several key vehicle dynamics relationships.
# 
# Increasing front cornering stiffness increased vehicle yaw response:
# 
# $$
# C_f \uparrow
# \Rightarrow
# r_{ss} \uparrow
# $$
# 
# Increasing rear cornering stiffness increased vehicle stability:
# 
# $$
# C_r \uparrow
# \Rightarrow
# r_{ss} \downarrow
# $$
# 
# Yaw moment of inertia primarily affected transient response:
# 
# $$
# I_z \downarrow
# \Rightarrow
# \text{faster yaw response}
# $$
# 
# The friction coefficient primarily affected vehicle behaviour near tire
# saturation:
# 
# $$
# \mu \uparrow
# \Rightarrow
# F_{y,\max} \uparrow
# $$
# 
# Aerodynamic downforce increased available tire force capability through the
# increase in vertical load:
# 
# $$
# F_{y,\max}
# =
# \mu F_z
# $$
# 
# while aerodynamic drag primarily influenced longitudinal velocity.
# 
# #### Tire Model Interpretation
# 
# The nonlinear tire model:
# 
# $$
# F_y
# =
# -F_{y,\max}
# \tanh
# \left(
# \frac{C_\alpha \alpha}{F_{y,\max}}
# \right)
# $$
# 
# captures two important characteristics:
# 
# 1. the initial lateral-force gradient is controlled mainly by cornering stiffness,
# 
# $$
# \left.
# \frac{\partial F_y}{\partial \alpha}
# \right|_{\alpha \approx 0}
# \approx
# -C_\alpha
# $$
# 
# 2. the maximum lateral-force capability is controlled by:
# 
# $$
# F_{y,\max}
# =
# \mu F_z
# $$
# 
# This provides a simple but physically meaningful transition between linear tire
# behaviour and force saturation.
# 
# #### Telemetry Integration
# 
# The model was prepared to accept externally sampled steering data.
# 
# Discrete telemetry samples are converted into a continuous steering input:
# 
# $$
# \delta
# =
# \delta(t)
# $$
# 
# using interpolation.
# 
# This allows recorded steering telemetry to be used directly as an input to the
# vehicle model.
# 
# The same framework can later be extended to compare simulated outputs with
# measured channels such as:
# 
# - yaw rate,
# - lateral acceleration,
# - longitudinal velocity,
# - sideslip-related quantities.
# 
# #### Final Model Position
# 
# The developed model should be interpreted as an intermediate vehicle dynamics
# model.
# 
# It is significantly more capable than a classical bicycle model because it
# includes individual wheel forces, nonlinear tires, load transfer, combined
# force constraints and aerodynamics.
# 
# However, it remains simpler than higher-order models that include wheel
# rotational dynamics, suspension motion and body roll, pitch and heave.
# 
# Therefore, the model occupies the following position:
# 
# $$
# \boxed{
# \text{Bicycle Model}
# <
# \text{3DOF Model}
# <
# \text{7DOF Model}
# <
# \text{14DOF Model}
# }
# $$
# 
# #### Conclusion
# 
# The 3DOF vehicle dynamics model provides a validated foundation for further
# vehicle simulation and performance engineering development.
# 
# The project established a complete workflow involving:
# 
# $$
# \boxed{
# \text{Vehicle Dynamics Theory}
# \rightarrow
# \text{Mathematical Model}
# \rightarrow
# \text{Numerical Simulation}
# \rightarrow
# \text{Validation}
# \rightarrow
# \text{Telemetry Comparison}
# }
# $$
# 
# The next development stages will extend this framework toward lap-time
# simulation, wheel rotational dynamics, combined-slip tire modelling and
# higher-order vehicle models.
