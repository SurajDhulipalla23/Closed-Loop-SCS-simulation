TITLE Axolemma under the myelin of the sensory variant of the MRG fiber

COMMENT
Membrane of the paranodal and internodal compartments of the sensory axon
of Gaines et al. (2018), J Comput Neurosci 45:29-43 (see
axnode_sensory.mod). Where the MRG fiber has a passive membrane, this one
has slow potassium (s), fast potassium (n^4), the hyperpolarization-activated
current Ih (q) and a leak. The conductances differ between compartment types
and are set from mrg/fiber.py.
Written for this repository from the published parameters (ModelDB 243841).
ENDCOMMENT

NEURON {
    SUFFIX axinter_sensory
    NONSPECIFIC_CURRENT ik, ikf, iq, il
    RANGE gkbar, gkf, gq, gl, ek, eq, el
    THREADSAFE
}

UNITS {
    (mA) = (milliamp)
    (mV) = (millivolt)
    (S)  = (siemens)
}

PARAMETER {
    gkbar = 0.001324  (S/cm2)
    gkf   = 0.02737   (S/cm2)
    gq    = 0.003102  (S/cm2)
    gl    = 0.0001716 (S/cm2)
    ek    = -90.0     (mV)
    eq    = -54.9     (mV)
    el    = -90.0     (mV)
}

ASSIGNED {
    v       (mV)
    celsius (degC)
    ik      (mA/cm2)
    ikf     (mA/cm2)
    iq      (mA/cm2)
    il      (mA/cm2)
    s_inf
    n_inf
    q_inf
    tau_s   (ms)
    tau_n   (ms)
    tau_q   (ms)
}

STATE { s n q }

BREAKPOINT {
    SOLVE states METHOD cnexp
    ik  = gkbar * s * (v - ek)
    ikf = gkf * n * n * n * n * (v - ek)
    iq  = gq * q * (v - eq)
    il  = gl * (v - el)
}

INITIAL {
    rates(v)
    s = s_inf
    n = n_inf
    q = q_inf
}

DERIVATIVE states {
    rates(v)
    s' = (s_inf - s) / tau_s
    n' = (n_inf - n) / tau_n
    q' = (q_inf - q) / tau_q
}

PROCEDURE rates(v (mV)) {
    LOCAL a, b, q_k
    q_k = 3.0 ^ ((celsius - 36) / 10)

    a = q_k * 0.3 / (1 + exp(-(v + 53.0) / 5.0))
    b = q_k * 0.03 / (1 + exp(-(v + 90.0) / 1.0))
    tau_s = 1 / (a + b)
    s_inf = a / (a + b)

    a = q_k * 0.0462 * linoid(v + 83.2, 1.1)
    b = q_k * 0.0824 * linoid(-(v + 66.0), 10.5)
    tau_n = 1 / (a + b)
    n_inf = a / (a + b)

    a = q_k * 0.00522 * exp(-(v + 94.2) / 12.2)
    b = q_k * 0.00522 * exp((v + 94.2) / 12.2)
    tau_q = 1 / (a + b)
    q_inf = a / (a + b)
}

FUNCTION linoid(x (mV), k (mV)) (mV) {
    if (fabs(x / k) < 1e-6) {
        linoid = k * (1 + x / (2 * k))
    } else {
        linoid = x / (1 - exp(-x / k))
    }
}
