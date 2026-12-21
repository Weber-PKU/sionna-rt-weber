"""rtflow core library (sionna-rt-weber; first built for campus_rt): ray tracing with Sionna RT, raw-path storage and offline channel synthesis.

Modules
-------
devices   array, pattern, polarization and orientation specifications
rawpaths  RawPaths: paths of one transmitter to many receivers, free of the array geometry
solver    TraceConfig and GuardedTracer: one base station per call, receiver batching, buffer guard
synth     offline synthesis of channel frequency responses from RawPaths

Conventions (checked by tests/test_synth.py against Sionna's own output):
- coordinates in metres, world frame of the scene (+x about east, +y about north, +z up);
- orientations are Sionna's (yaw, pitch, roll) in radians; a positive pitch tilts the boresight down;
- k_t is the departure unit vector at the transmitter, k_r the unit vector from the receiver towards the
  incoming wave (Sionna's angles of arrival);
- antenna ports follow Sionna's order; for the 4 x 8 panel this equals the pre-training PanelArray order.
"""

__version__ = "0.1.0"
