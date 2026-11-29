"""Fixed-step explicit integrators with inputs held over the step.

``f(x)`` returns ``(xdot, outputs)``; each step function returns the new state
and the outputs of the first stage (i.e. at the start of the step), which is
what a Simulink fixed-step solver reports at that major time step.
"""
from __future__ import annotations


def rk4_step(f, x, dt):
    k1, out = f(x)
    k2, _ = f(x + 0.5 * dt * k1)
    k3, _ = f(x + 0.5 * dt * k2)
    k4, _ = f(x + dt * k3)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4), out


def ode3_step(f, x, dt):
    """Bogacki-Shampine (Simulink ``ode3``, the default fixed-step "auto" choice)."""
    k1, out = f(x)
    k2, _ = f(x + 0.5 * dt * k1)
    k3, _ = f(x + 0.75 * dt * k2)
    return x + dt / 9.0 * (2.0 * k1 + 3.0 * k2 + 4.0 * k3), out


def euler_step(f, x, dt):
    k1, out = f(x)
    return x + dt * k1, out


STEPPERS = {"rk4": rk4_step, "ode3": ode3_step, "euler": euler_step}
