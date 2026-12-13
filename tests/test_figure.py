from src import figure


def test_figure_writes_png(tmp_path, monkeypatch):
    out = tmp_path / "chart.png"
    monkeypatch.setattr(figure, "OUT", out)
    monkeypatch.setattr(figure, "ROOT", tmp_path)  # only used for the printed relative path
    figure.main()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
