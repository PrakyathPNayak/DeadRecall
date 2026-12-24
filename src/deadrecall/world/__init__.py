"""Simulator, dataset loaders and proprioceptive models. Owner: world agent.

Provides plug-ins on the ``world`` and ``proprio`` axes. A world is called as
``world.generate(seed) -> tuple[SensorLog, GroundTruth]``.
"""
