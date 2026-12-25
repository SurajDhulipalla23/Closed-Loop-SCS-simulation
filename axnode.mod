TITLE Node of Ranvier of the MRG mammalian motor fiber

COMMENT
Nodal membrane of the double-cable fiber model of

  McIntyre CC, Richardson AG, Grill WM (2002). Modeling the excitability of
  mammalian nerve fibers: influence of afterpotentials on the recovery
  cycle. J Neurophysiol 87:995-1006.

Fast sodium (m^3 h), persistent sodium (p^3), slow potassium (s) and a leak.
Rate constants are those of the paper, written at 20 degC (sodium) and
36 degC (slow potassium) with the paper's Q10 values, so that at 36 degC
they reduce to the published expressions, e.g.
alpha_m = 6.57 (V + 20.4) / (1 - exp(-(V + 20.4) / 10.3)).
Written for this repository from the published equations.
ENDCOMMENT

NEURON {
    SUFFIX axnode
    NONSPECIFIC_CURRENT ina, inap, ik, il
    RANGE gnabar, gnapbar, gkbar, gl, ena, ek, el
    THREADSAFE
}

UNITS {
    (mA) = (milliamp)
    (mV) = (millivolt)
    (S)  = (siemens)
}

PARAMETER {
    gnabar  = 3.0   (S/cm2)
    gnapbar = 0.01  (S/cm2)
    gkbar   = 0.08  (S/cm2)
    gl      = 0.007 (S/cm2)
    ena     = 50.0  (mV)
    ek      = -90.0 (mV)
    el      = -90.0 (mV)
}

ASSIGNED {
    v       (mV)
    celsius (degC)
    ina     (mA/cm2)
    inap    (mA/cm2)
    ik      (mA/cm2)
    il      (mA/cm2)
    m_inf
    h_inf
    p_inf
    s_inf
    tau_m   (ms)
    tau_h   (ms)
    tau_p   (ms)
    tau_s   (ms)
}

STATE { m h p s }

BREAKPOINT {
    SOLVE states METHOD cnexp
    ina  = gnabar * m * m * m * h * (v - ena)
    inap = gnapbar * p * p * p * (v - ena)
    ik   = gkbar * s * (v - ek)
    il   = gl * (v - el)
}

INITIAL {
    rates(v)
    m = m_inf
    h = h_inf
    p = p_inf
    s = s_inf
}

DERIVATIVE states {
    rates(v)
    m' = (m_inf - m) / tau_m
    h' = (h_inf - h) / tau_h
    p' = (p_inf - p) / tau_p
    s' = (s_inf - s) / tau_s
}

PROCEDURE rates(v (mV)) {
    LOCAL a, b, q_na, q_h, q_k
    q_na = 2.2 ^ ((celsius - 20) / 10)
    q_h  = 2.9 ^ ((celsius - 20) / 10)
    q_k  = 3.0 ^ ((celsius - 36) / 10)

    a = q_na * 1.86 * linoid(v + 21.4, 10.3)
    b = q_na * 0.086 * linoid(-(v + 25.7), 9.16)
    tau_m = 1 / (a + b)
    m_inf = a / (a + b)

    a = q_h * 0.062 * linoid(-(v + 114.0), 11.0)
    b = q_h * 2.3 / (1 + exp(-(v + 31.8) / 13.4))
    tau_h = 1 / (a + b)
    h_inf = a / (a + b)

    a = q_na * 0.01 * linoid(v + 27.0, 10.2)
    b = q_na * 0.00025 * linoid(-(v + 34.0), 10.0)
    tau_p = 1 / (a + b)
    p_inf = a / (a + b)

    a = q_k * 0.3 / (1 + exp(-(v + 53.0) / 5.0))
    b = q_k * 0.03 / (1 + exp(-(v + 90.0) / 1.0))
    tau_s = 1 / (a + b)
    s_inf = a / (a + b)
}

FUNCTION linoid(x (mV), k (mV)) (mV) {
    : x / (1 - exp(-x / k)), finite at x = 0
    if (fabs(x / k) < 1e-6) {
        linoid = k * (1 + x / (2 * k))
    } else {
        linoid = x / (1 - exp(-x / k))
    }
}
