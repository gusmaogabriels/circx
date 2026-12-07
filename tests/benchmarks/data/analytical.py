"""Closed-form reference solutions from the reactor-engineering / kinetics
literature. These are EXACT (analytical), so they are unimpeachable oracles.

References
----------
[Fogler]     H.S. Fogler, "Elements of Chemical Reaction Engineering", 5th ed.,
             Prentice Hall, 2016.
[Levenspiel] O. Levenspiel, "Chemical Reaction Engineering", 3rd ed., Wiley, 1999.
[Thiele]     E.W. Thiele, Ind. Eng. Chem. 31 (1939) 916.  Effectiveness factor.
[Aris]       R. Aris, "The Mathematical Theory of Diffusion and Reaction in
             Permeable Catalysts", Oxford, 1975.
[Boudart]    M. Boudart, "Kinetics of Chemical Processes", Butterworth, 1991.
             Langmuir-Hinshelwood coverages.
"""
import numpy as np


def pfr_first_order_conversion(k, tau):
    """Isothermal first-order A->B PFR:  X = 1 - exp(-k*tau).  [Fogler, Ch.5]

    tau = W/F or V/Q is the space time; the plug-flow balance dC/dtau=-kC gives
    C/C0 = exp(-k*tau), hence conversion X = 1 - exp(-k*tau)."""
    return 1.0 - np.exp(-k * tau)


def cstr_first_order_conversion(k, tau):
    """First-order A->B CSTR:  X = k*tau/(1 + k*tau).  [Fogler, Ch.5]

    The CSTR balance  C0 - C = k*C*tau  gives X = k*tau/(1+k*tau)."""
    return (k * tau) / (1.0 + k * tau)


def langmuir_coverage(K, P):
    """Single-site Langmuir adsorption isotherm:  theta = K*P/(1 + K*P).
    [Boudart].  The PSSH root of  k_ads*P*(1-theta) = k_des*theta  with K=k_ads/k_des."""
    return (K * P) / (1.0 + K * P)


def thiele_effectiveness_slab(phi):
    """Isothermal 1st-order reaction-diffusion in a SLAB catalyst pellet:
    eta = tanh(phi)/phi.  [Thiele, Aris]  phi = Thiele modulus = L*sqrt(k/D)."""
    phi = np.asarray(phi, float)
    return np.where(phi > 1e-8, np.tanh(phi) / np.where(phi == 0, 1.0, phi), 1.0)


def thiele_effectiveness_sphere(phi):
    """Isothermal 1st-order reaction-diffusion in a SPHERE:
    eta = (1/phi)*(1/tanh(3*phi) - 1/(3*phi)).  [Aris]  phi = R/3 * sqrt(k/D)
    (the '3 phi' convention; some texts use phi_s = R*sqrt(k/D))."""
    phi = np.asarray(phi, float)
    p3 = 3.0 * phi
    return np.where(phi > 1e-6, (1.0 / phi) * (1.0 / np.tanh(p3) - 1.0 / p3), 1.0)


def arrhenius(A, Ea, T, R=8.314462618):
    """Arrhenius rate constant  k = A*exp(-Ea/(R*T)).  Ea in J/mol."""
    return A * np.exp(-Ea / (R * T))


def eyring_tst(T, dG_act, kB=1.380649e-23, h=6.62607015e-34, R=8.314462618):
    """Eyring transition-state-theory rate  k = (kB*T/h)*exp(-dG_act/(R*T))."""
    return (kB * T / h) * np.exp(-dG_act / (R * T))
