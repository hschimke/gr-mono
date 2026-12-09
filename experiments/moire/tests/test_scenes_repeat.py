import numpy as np
from moire.scenes import SCENES, OLD_SCENES, REPEAT_SCENES, ADVERSARIAL_SCENES, TUNE_SCENES


def test_scene_lists():
    assert set(SCENES) == set(OLD_SCENES + REPEAT_SCENES + ADVERSARIAL_SCENES)
    assert not set(TUNE_SCENES) & set(ADVERSARIAL_SCENES)


def test_new_scenes_shape_range_and_seed():
    for name in REPEAT_SCENES + ADVERSARIAL_SCENES:
        a, b = SCENES[name](0), SCENES[name](1)
        assert a.shape == (512, 512, 3) and np.isfinite(a).all() and a.min() >= 0
        assert not np.allclose(a, b)


def test_bricks_period_is_odd_in_photosites():
    # Horizontal autocorrelation of luminance peaks at a period p with p % 2 == 1.
    lum = SCENES["bricks"](0).sum(-1)[200:300]
    ac = [np.mean(lum[:, :-d] * lum[:, d:]) for d in range(8, 80)]
    ac = np.array(ac)
    p = 8 + int(np.argmax(ac >= ac.max() - 1e-3))   # first peak; multiples tie
    assert p % 2 == 1


def test_hue_repeat_same_luminance_different_hue():
    rgb = SCENES["hue_repeat"](0)
    left, right = rgb[:, :256], rgb[:, 256:]
    assert np.abs(left.sum(-1) - right.sum(-1)).mean() < 0.02 * left.sum(-1).mean()
    assert np.abs(left / left.sum(-1, keepdims=True) - right / right.sum(-1, keepdims=True)).mean() > 0.05
