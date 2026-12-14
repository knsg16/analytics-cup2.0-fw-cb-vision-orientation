"""Run-in-behind profile: a forward's runs in behind the last line, read from the centre-back's side.

Tracking and events say that a forward ran and whether the pass came. Body pose adds the state of the
centre-back at that moment: could he see the forward (120 deg field of view from his head), and could his
body follow (the angle his hips must turn)? Per forward, the profile counts his runs in behind and how many
started central on the last line, outside the centre-back's view, and while the centre-back's hips had to turn
more than 90 deg - whether or not a pass came.

In the matches without body pose the two directions are estimated from tracking (the ``orient`` package).
"""
