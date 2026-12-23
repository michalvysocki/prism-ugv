import numpy as np

from prism_ugv.fit import fit_responses
from prism_ugv.motion import Response, delayed_kinematics
from prism_ugv.windows import HISTORY, WINDOW, Windows


def test_recovers_known_responses():
    count = 20
    rng = np.random.default_rng(0)
    # A new random command every 0.5 s excites delay, inertia, and gain.
    command = np.repeat(rng.uniform(-1, 1, (count, WINDOW // 25 + 1, 2)), 25, axis=1)
    pose = np.zeros((count, WINDOW, 3))
    # The model reads its starting speed from the pose two samples before now.
    pose[:, HISTORY - 2, (0, 2)] = rng.uniform(-0.02, 0.02, (count, 2))
    windows = Windows(
        scene=np.full(count, 15),
        time_s=np.tile(0.02 * (np.arange(WINDOW) - HISTORY), (count, 1)),
        pose=pose,
        command=command[:, :WINDOW],
    )
    linear, angular = Response(5, 0.07, 0.96), Response(2, 0.11, 0.85)
    pose[:, HISTORY + 1 :] = delayed_kinematics(windows, linear, angular)

    for fitted, expected in zip(fit_responses(windows), (linear, angular), strict=True):
        assert fitted.delay_steps == expected.delay_steps
        np.testing.assert_allclose(fitted.time_constant_s, expected.time_constant_s)
        np.testing.assert_allclose(fitted.gain, expected.gain)
