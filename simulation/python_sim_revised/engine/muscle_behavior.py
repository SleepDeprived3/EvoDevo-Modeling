"""
Muscle Behavior: 
Uses the Config to feed information into muscle_actuation.py about how muscles should work

Include Activation dynamics, Hill force-velocity curve, implicit Hill force, and the size-scaled biological torque cap.

KJH
"""


import math
from .AA_sim_config import CONFIG, REFERENCE_MOMENT_ARM, REFERENCE_SIZE


# ---- HILL FORCE ----
# Hill force-velocity: calcualtes velocity depending on either concentric (contracting) force (1-u)/(1+u/k) or 
# eccentric (expanding) force rising to HILL_ECCENTRIC_MAX_FORCE_TO_REST_RATIO where u = speed / HILL_VMAX
# (muscles bonus when lengthening, muscle penalty when contracting, )

# HILL_IMPLICIT=1: the force ceiling solves F = T*g(w_end), w_end = w + dt*(F - L)/I (backward
# Euler), using the joint's effective inertia I and estimated load L.

def muscle_time_constants(
        body_size,                                              # float: size of body
        reference_body_size = 1.0,                              # float: unaltered size of the standard body (no +/- codons)
        muscle_activation_time_constant_reference = 0.030,      # float: how quickly bodies of the reference size switch on (ms)
        muscle_deactivation_time_constant_reference = 0.060,    # float: how quickly bodies of the reference size relaxes (ms)
        activation_size_exponent = 0.5                          # float: exponent used to determine how size slows a muscle
        ):
    """returns (tau_activation, tau_deactivation) in seconds for a muscle of the given size."""
    scale = (body_size / reference_body_size) ** activation_size_exponent
    return (muscle_activation_time_constant_reference * scale), (muscle_deactivation_time_constant_reference * scale)


def activation_step(
        activation,         # float: current muscle activation value [0,1]
        excitation,         # float: muscle controller command [0,1]
        tau_activation,     # float: time constant of muscle activation
        tau_deactivation,   # float: time constant for muscle deactivation
        dt = (1/60)         # float: the time step (defaults to 1/60)
        ):  
    """Uses either activation or deactivation time constant to return a new neuron activation that moves towards a controller's goal across 1 time step; range of [0,1]"""
    tau = tau_activation if (excitation > activation) else tau_deactivation 
    return excitation + ((activation - excitation) * math.exp(-dt / tau))


def hill_force_fraction(
        push_direction,             # int: +1/-1 to indicate direction of movement; 0 for no preferred direction
        current_joint_velocity      # float: current (angular) velocity of a joint in rad/s 
        ):
    """Returns the fraction of the torque cap a muscle can produce given a current velocity and direction."""
    # allows the full force to be used when not using hill force or when push direction is 0
    if not CONFIG.hill.enabled or push_direction == 0:
        return 1.0
    # otherwise calculate the fraction using the hill force calculation
    speeding_or_slowing = push_direction * current_joint_velocity   
    current_velocity_relative_to_max = abs(current_joint_velocity) / CONFIG.hill.vmax
    if speeding_or_slowing >= 0.0:
        if current_velocity_relative_to_max >= 1.0:
            # if speeding up, prevent any additional force if beyond the maximum hill force velocity
            return 0.0 
        # otherwise, return a muscle contraction calculation (concentric)
        return (1.0 - current_velocity_relative_to_max) / (1.0 + current_velocity_relative_to_max / CONFIG.hill.k)
    # if slowing down, use the muscle stretch calculation (eccentric)
    return 1.0 + (CONFIG.hill.eccentric_max_force_to_rest_ratio - 1.0) * current_velocity_relative_to_max / (current_velocity_relative_to_max + CONFIG.hill.eccentric_half_v_ratio)


def hill_force_slope(
        push_direction,         # int: +1/-1 to indicate direction of movement; 0 for no preferred direction
        current_joint_velocity  # float: current (angular) velocity of a joint in rad/s 
        ):
    """Returns the slope (rad/s) produced by hill force - reduces as contraction speed rises, increases as lengthening speed rises."""
    # see comments from hill_force_fraction
    if not CONFIG.hill.enabled or push_direction == 0:
        return 0.0
    speeding_or_slowing = push_direction * current_joint_velocity
    current_velocity_relative_to_max = abs(current_joint_velocity) / CONFIG.hill.vmax
    if speeding_or_slowing >= 0.0:
        if current_velocity_relative_to_max >= 1.0:
            return 0.0
        return -(1.0 + 1.0 / CONFIG.hill.k) / (CONFIG.hill.vmax * (1.0 + current_velocity_relative_to_max / CONFIG.hill.k) ** 2)
    return -(CONFIG.hill.eccentric_max_force_to_rest_ratio - 1.0) * CONFIG.hill.eccentric_half_v_ratio / (CONFIG.hill.vmax * (current_velocity_relative_to_max + CONFIG.hill.eccentric_half_v_ratio) ** 2)


def implicit_hill_force(
        activation_push,                       # float: activation of the pushing muscle returned by activation_step()
        activation_opp,                        # float: activation of the opposing muscle returned by activation_step()
        w0,                                    # float: directional velocity of the muscle at the start of the step
        load,                                  # float: how much forces are effecting the joint (determined by distance the joint moved on the previous step relative to torque)
        inertia,                               # float: effective inertia of the joint 
        torque_cap = CONFIG.base_torque,       # float: max amount of rotational force in 1 time step; defaults to the base torque constant
        dt = (1/60)                            # float: the time step (defaults to 1/60)
        ):
    """Calculates the muscle torque produced during a time step in the range [0, T * a_push * HILL_ECCENTRIC_MAX_FORCE_TO_REST_RATIO] using backwards-euler 
    where [allowed muscle force = Time * net hill force fraction * (velocity at the end of the step)]"""
    # finding out how much torque should effect speed with the current inertia
    k = dt / inertia

    def net_hill_force_fraction(w):
        # calculating net hill force fraction at a given speed (speeding up - slowing down)
        return (activation_push * hill_force_fraction(1, w)) - (activation_opp * hill_force_fraction(-1, w))
    def residual(F):
        # calculates the difference between a guessed force and its hill-force-constrained forward calculation
        # uses the guessed force to estimate the change in velocity --> use change in velocity and hill curve to see the force produced at that speed --> subtract the original guess from that force
        return torque_cap * net_hill_force_fraction(w0 + k * (F - load)) - F

    # calculating the low and upper bounds of the force (the force must be between 0 and the full eccentric force)
    force_low = 0.0
    force_high = (torque_cap * activation_push * CONFIG.hill.eccentric_max_force_to_rest_ratio)
    # return the min or max force bounds if the end-of-step speed produced by the activation push is already enough to overpower inertia-conscious load
    if residual(force_low) <= 0.0:
        return force_low
    if residual(force_high) >= 0.0:
        return force_high

    # bounds the force for the start of step speed 
    F = min(max(torque_cap * net_hill_force_fraction(w0), force_low), force_high)
    # 60 steps of inching closer to the most optimal force value
    for _ in range(60):
        new_residual = residual(F)
        if new_residual > 0.0:
            force_low = F
        else:
            force_high = F
        if force_high - force_low <= 1e-10 * torque_cap:
            break
        w = w0 + k * (F - load)
        new_residual_slope = torque_cap * k * ((activation_push * hill_force_slope(1, w)) + (activation_opp * hill_force_slope(-1, w))) - 1.0
        F_new = F - (new_residual / new_residual_slope)
        F = F_new if (force_low < F_new < force_high) else 0.5 * (force_low + force_high)
    # return the average of the whittled down upper and lower bounds (or just the last working F if the gap is too big)
    return (0.5 * (force_low + force_high)) if (force_high - force_low <= 1e-10 * torque_cap) else F


def biological_torque_cap(size):
    """Returns the max torque for a muscle given it's size relative to the reference; uses muscle torque law (force is approximately a muscle's cross section (r^2 without constant pi) times moment arm"""
    scale = size / REFERENCE_SIZE
    muscle_force = CONFIG.reference_muscle_force * (scale ** 2)
    moment_arm = REFERENCE_MOMENT_ARM * scale
    return muscle_force * moment_arm
