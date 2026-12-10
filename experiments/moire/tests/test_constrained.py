from params import admissible


def test_admissible_floor_and_ratio():
    b = {"a": 0.005, "b": 6.0}
    assert admissible({"a": 0.014, "b": 6.5}, b)        # floor +0.01 applies to a; 6.5 <= 6.6
    assert not admissible({"a": 0.016, "b": 6.0}, b)    # a over the floor
    assert not admissible({"a": 0.005, "b": 6.7}, b)    # b over 1.1x


def test_selection_prefers_admissible_rows(tmp_path):
    from params import apply_tuned
    from moire.selfburst import fuse
    p = tmp_path / "t.csv"
    p.write_text(
        "S_selfburst,\"{'MATCH_SCALE': 9.0, 'COVER_HALF': 0.4}\",40.0,9.0,1,0,9.0\n"
        "S_selfburst,\"{'MATCH_SCALE': 1.5, 'COVER_HALF': 0.1}\",35.0,1.0,1,1,1.0\n")
    old = (fuse.MATCH_SCALE, fuse.COVER_HALF)
    try:
        apply_tuned(p)
        assert (fuse.MATCH_SCALE, fuse.COVER_HALF) == (1.5, 0.1)
    finally:
        fuse.MATCH_SCALE, fuse.COVER_HALF = old


def test_older_tuning_sees_only_the_original_scenes():
    # B, C, D and H were tuned on the original six; re-running their sweeps
    # must not reach the repetitive scenes, nor the held-out adversarial ones.
    import tune
    from moire.scenes import OLD_SCENES
    assert {name for name, *_ in tune.cases((0,), (None,), n=16)} == set(OLD_SCENES)
