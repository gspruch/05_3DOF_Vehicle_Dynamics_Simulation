import numpy as np

# ==========================================
# WUT VEHICLE DYNAMICS - SIMULATION
# 3DOF VEHICLE MODEL
# ==========================================

# 1. VEHICLE PARAMETERS

m = 280.0       # Vehicle mass with driver [kg]
L = 1.55        # Wheelbase [m]

a = 0.75        # Distance from front axle to CG [m]
b = L - a       # Distance from CG to rear axle [m]

Iz = 120.0      # Yaw moment of inertia [kg*m^2]

# 2. INITIAL CONDITION

V = 15.0        # Longitudinal velocity [m/s]

vy_0 = 0.0      # Initial lateral velocity [m/s]
r_0 = 0.0       # Initial yaw rate [rad/s]

# 3. TIRE PARAMETERS

Cf = 40000.0    # Front axle cornering stiffness [N/rad]
Cr = 45000.0    # Rear axle cornering stiffness [N/rad]

# 4. DISPLAY PARAMETERS

print("======================")
print("WUT VEHICLE DYNAMICS - SIMULATION")
print("======================")

print(f"Vehicle mass: {m} kg")
print(f"Wheelbase: {L} m")
print(f"CG postion: a = {a} m, b = {b} m")
print(f"Longitudinal velocity: {V*3.6:.1f} km/h")

# 5. TIRE SLIP ANGLES - AVD CONVENTION

def calculate_slip_angles(vy, r, delta):

    # Front axle slip angle
    alpha_f = np.arctan2(vy + a * r, V) - delta

    # Rear axle slip angle
    alpha_r = np.arctan2(vy - b * r, V)

    return alpha_f, alpha_r

# 6. TIRE LATERAL FORCES

def calculate_tire_forces(alpha_f, alpha_r):

    # Front axle lateral force
    Fyf = -Cf * alpha_f

    # Rear axle lateral force
    Fyr = -Cr * alpha_r

    return Fyf, Fyr

# 7. TIRE FORCE TEST

# Steering input
delta = np.radians(5.0)

# Calculate slip angles 
alpha_f, alpha_r = calculate_slip_angles(vy_0, r_0, delta)

Fyf, Fyr = calculate_tire_forces(alpha_f, alpha_r)

# Display results
print("\nTIRE SLIP ANGLES")
print(f"Front axle: {np.degrees(alpha_f):.2f} deg")
print(f"Rear axle: {np.degrees(alpha_r):.2f} deg")

# Display results
print("\nTIRE LATERAL FORCES")
print(f"Front axle force: {Fyf:.2f} N")
print(f"Rear axle force: {Fyr:.2f} N")

print(f"Total lateral force: {Fyf + Fyr:.2f} N")

# 8. EQUATIONS OF MOTION

def calculate_vehicle_dynamics(Fyf, Fyr, vy, r):

    # Lateral acceleration at CG
    ay = (Fyf + Fyr) / m

    # Lateral velocity derivative
    vy_dot = ay - V * r

    # Yaw acceleration 
    r_dot = (a * Fyf - b * Fyr) / Iz

    return ay, vy_dot, r_dot

# 9. VEHICLE DYNAMICS TEST

ay, vy_dot, r_dot = calculate_vehicle_dynamics(Fyf, Fyr, vy_0, r_0)

print("\nVEHICLE DYNAMICS")

print(f"Lateral acceleration: {ay:.3f} m/s^2")
print(f"Lateral acceleration: {ay / 9.81:3f} g")

print(f"Lateral velocity derivative: {vy_dot:.3f} m/s^2")

print(f"Yaw acceleration: {r_dot:.3f} rad/s^2")
print(f"Yaw acceleration: {np.degrees(r_dot):.2f} deg/s^2")


