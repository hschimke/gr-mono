import verdicts


def test_verdict_from_rows(tmp_path):
    (tmp_path / "gates.csv").write_text("x,palette,0,0.31,0.20,{}\n")
    (tmp_path / "ladder.csv").write_text("t,lights,t1,{},0,glow +0.4 dB,-0.02,0.9,41\nt,lights,t1,{},0,glow +0.6 dB,-0.03,0.9,39\n")
    v = {r["idea"]: r for r in verdicts.table(tmp_path)}
    assert v["palette"]["verdict"] == "killed at gate"
    assert v["lights"]["verdict"] == "parked at T1"
    assert v["lights"]["seconds"] == 80


def test_last_decisive_row_wins(tmp_path):
    (tmp_path / "gates.csv").write_text("x,spectral_tone,1,0.19,0.02,{}\n")
    (tmp_path / "ladder.csv").write_text(
        't,spectral,t1,{},1,ok,0,0,1\nt,spectral,t2,{},0,fd,0,0,150\nt,spectral,t1-home,{},0,x,0,0,1\n')
    v = {r["idea"]: r for r in verdicts.table(tmp_path)}
    assert v["spectral"]["verdict"] == "parked at T2"
    assert "spectral_tone" not in v          # its gate is shown under the ladder idea
    assert v["spectral"]["gate"] == "spectral_tone 0.19 (≥/≤ 0.02)"
