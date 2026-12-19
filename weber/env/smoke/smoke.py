import importlib.metadata as im, sys, time
import mitsuba as mi, drjit as dr
mi.set_variant("cuda_ad_mono_polarized")
import sionna.rt as srt
from sionna.rt import load_scene, Transmitter, Receiver, PathSolver
t0=time.time()
scene = load_scene(srt.scene.simple_street_canyon, merge_shapes=False)
scene.add(Transmitter("tx", position=[-50.0, 0.0, 8.0]))
scene.add(Receiver("rx", position=[30.0, 2.0, 1.5]))
scene.tx_array = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
scene.rx_array = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
paths = PathSolver()(scene, max_depth=3, diffraction=True, refraction=False)
valid = paths.valid.numpy()
print("variant", mi.variant())
print("valid_paths", int(valid.sum()))
print("sionna-rt", im.version("sionna-rt"), "mitsuba", im.version("mitsuba"), "drjit", im.version("drjit"))
print("py", sys.version.split()[0], "time %.1fs"%(time.time()-t0))
