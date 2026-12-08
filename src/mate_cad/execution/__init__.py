"""Candidate execution utilities.

The current subprocess runner provides failure containment and secret scrubbing,
not a hostile-code security boundary. Public benchmark services must replace it
with a container or VM sandbox.
"""
