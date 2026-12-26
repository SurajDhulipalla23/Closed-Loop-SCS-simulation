TITLE Node of Ranvier of the sensory variant of the MRG fiber

COMMENT
Nodal membrane of the sensory axon of

  Gaines JL, Finn KE, Slopsema JP, Heyboer LA, Polasek KH (2018). A model of
  motor and sensory axon activation in the median nerve using surface
  electrical stimulation. J Comput Neurosci 45:29-43.

which modifies the MRG fiber (axnode.mod): the sodium kinetics are slightly
shifted, the slow potassium conductance is halved, and a fast potassium
current (n^4) is added. Rate constants are written at 20 degC (sodium) and
36 degC (potassium), with the Q10 values of the MRG model.
Written for this repository from the published parameters (ModelDB 243841).
ENDCOMMENT

NEURON {
    SUFFIX axnode_sensory
    NONSPECIFIC_CURRENT ina, inap, ik, ikf, il
    RANGE gnabar, gnapbar, gkbar, gkf, gl, ena, ek, el
    THREADSAFE
}

UNITS {
    (mA) = (milliamp)
    (mV) = (millivolt)
    (S)  = (siemens)
}

PARAMETER {
    gnabar  = 3.0      (S/cm2)
    gnapbar = 0.01     (S/cm2)
    gkbar   = 0.04106  (S/cm2)
    gkf     = 0.02737  (S/cm2)
    gl      = 0.006005 (S/cm2)
    ena     = 50.0     (mV)
    ek      = -90.0    (mV)
    el      = -90.0    (mV)
}

ASSIGNED {
    v       (mV)
    celsius (degC)
    ina     (mA/cm2)
    inap    (mA/cm2)
    ik      (mA/cm2)
    ikf     (mA/cm2)
    il      (mA/cm2)
    m_inf
    h_inf
    p_inf
    s_inf
    n_inf
    tau_m   (ms)
    tau_h   (ms)
    tau_p   (ms)
    tau_s   (ms)
    tau_n   (ms)
}

STATE { m h p s n }

BREAKPOINT {
    SOLVE states METHOD cnexp
    ina  = gnabar * m * m * m * h * (v - ena)
    inap = gnapbar * p * p * p * (v - ena)
    ik   = gkbar * s * (v - ek)
    ikf  = gkf * n * n * n * n * (v - ek)
    il   = gl * (v - el)
}

INITIAL {
    rates(v)
    m = m_inf
    h = h_inf
    p = p_inf
    s = s_inf
    n = n_inf
}

DERIVATIVE states {
    rates(v)
    m' = (m_inf - m) / tau_m
    h' = (h_inf - h) / tau_h
    p' = (p_inf - p) / tau_p
    s' = (s_inf - s) / tau_s
    n' = (n_inf - n) / tau_n
}

PROCEDURE rates(v (mV)) {
    LOCAL a, b, q_na, q_h, q_k
    q_na = 2.2 ^ ((celsius - 20) / 10)
    q_h  = 2.9 ^ ((celsius - 20) / 10)
    q_k  = 3.0 ^ ((celsius - 36) / 10)

    a = q_na * 1.77753 * linoid(v + 20.1795, 10.3)
    b = q_na * 0.0823 * linoid(-(v + 25.4746), 9.16)
    tau_m = 1 / (a + b)
    m_inf = a / (a + b)

    a = q_h * 0.075286 * linoid(-(v + 112.7124), 8.3910)
    b = q_h * 2.8083 / (1 + exp(-(v + 30.5435) / 10.2263))
    tau_h = 1 / (a + b)
    h_inf = a / (a + b)

    a = q_na * 0.00957 * linoid(v + 26.852, 10.2)
    b = q_na * 0.0002401 * linoid(-(v + 33.8333), 10.0)
    tau_p = 1 / (a + b)
    p_inf = a / (a + b)

    a = q_k * 0.3 / (1 + exp(-(v + 53.0) / 5.0))
    b = q_k * 0.03 / (1 + exp(-(v + 90.0) / 1.0))
    tau_s = 1 / (a + b)
    s_inf = a / (a + b)

    a = q_k * 0.0462 * linoid(v + 83.2, 1.1)
    b = q_k * 0.0824 * linoid(-(v + 66.0), 10.5)
    tau_n = 1 / (a + b)
    n_inf = a / (a + b)
}

FUNCTION linoid(x (mV), k (mV)) (mV) {
    : x / (1 - exp(-x / k)), finite at x = 0
    if (fabs(x / k) < 1e-6) {
        linoid = k * (1 + x / (2 * k))
    } else {
        linoid = x / (1 - exp(-x / k))
    }
}
