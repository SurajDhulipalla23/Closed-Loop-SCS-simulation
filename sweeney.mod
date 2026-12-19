TITLE Mammalian node of Ranvier (Sweeney, Mortimer & Durand 1987)

COMMENT
Sodium + leak membrane of the rabbit myelinated node (CRRSS model), as given in
Sweeney JD, Mortimer JT, Durand D (1987), "Modeling of mammalian myelinated
nerve for functional neuromuscular electrostimulation", IEEE EMBS 9:1577-1578.

Rate constants are specified at 37 degC, so no temperature scaling is applied.
Use with cm = 2.5 uF/cm2, Ra = 54.7 ohm*cm and a resting potential of -80 mV.
ENDCOMMENT

NEURON {
    SUFFIX sweeney
    NONSPECIFIC_CURRENT ina, il
    RANGE gnabar, gl, ena, el
}

UNITS {
    (mA) = (milliamp)
    (mV) = (millivolt)
    (S)  = (siemens)
}

PARAMETER {
    gnabar = 1.445  (S/cm2)
    gl     = 0.128  (S/cm2)
    ena    = 35.64  (mV)
    el     = -80.01 (mV)
}

ASSIGNED {
    v    (mV)
    ina  (mA/cm2)
    il   (mA/cm2)
    minf
    hinf
    mtau (ms)
    htau (ms)
}

STATE { m h }

BREAKPOINT {
    SOLVE states METHOD cnexp
    ina = gnabar * m * m * h * (v - ena)
    il  = gl * (v - el)
}

INITIAL {
    rates(v)
    m = minf
    h = hinf
}

DERIVATIVE states {
    rates(v)
    m' = (minf - m) / mtau
    h' = (hinf - h) / htau
}

PROCEDURE rates(v (mV)) {
    LOCAL am, bm, ah, bh
    am = (126 + 0.363 * v) / (1 + exp(-(v + 49) / 5.3))
    bm = am / exp((v + 56.2) / 4.17)
    bh = 15.6 / (1 + exp(-(v + 56) / 10))
    ah = bh / exp((v + 74.5) / 5)

    mtau = 1 / (am + bm)
    minf = am / (am + bm)
    htau = 1 / (ah + bh)
    hinf = ah / (ah + bh)
}
