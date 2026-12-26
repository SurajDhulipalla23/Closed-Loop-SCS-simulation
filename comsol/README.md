# COMSOL model

`515Project.mph` is the original COMSOL model of the lower thoracic spinal
cord and the lead. The six CSV files are its exports of the potential along
three fiber paths in two postures (`*_far.csv`: thick dorsal CSF; the others:
thin), for a 1 mA source. `nerve_3D.py --field comsol` reads them.

The finite-element model in `fem/` replaced these exports for everything
after the first ECAP model: it solves the same kind of geometry in Python,
for sixteen postures and every fiber site.

**The exported field cannot activate the fibers.** With `--field comsol` no
fiber fires at 6 mA in either posture; even the most excitable fiber would
need about 1,000 mA. The exported potential varies by only about 0.03 mV per
mA along each 10 mm path. The cause is in the geometry: the model is only
10 mm long and each electrode is a solid metal cylinder running its full
length, so the current spreads evenly along it and the field does not vary
along the cord. `fem/` uses a long domain and short contacts on an
insulating lead. The COMSOL file itself is unchanged.
