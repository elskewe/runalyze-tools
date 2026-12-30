import numpy as np
from click.testing import CliRunner

from perfect_clothing import assumptions, cli, predict


def test_predict_ranks_outfits(monkeypatch):
    class Model:
        def predict_proba(self, inputs):
            assert set(assumptions.INPUT_COLUMNS) <= set(inputs.columns)
            return np.array([[0.2, 0.6, 0.2], [0.1, 0.8, 0.1]])

    outfits = [
        {"upper_body_layer1": 3, "lower_body_layer1": 2, "n_worn": 1, "race_only": False, "last_worn": None},
        {"upper_body_layer1": 5, "lower_body_layer1": 2, "n_worn": 1, "race_only": False, "last_worn": None},
    ]
    monkeypatch.setattr(predict, "load_data", lambda: (Model(), outfits))
    result = CliRunner().invoke(cli.cli, ["predict"], catch_exceptions=False)
    assert result.exit_code == 0
    assert "Best Outfits" in result.output
    first, second = [assumptions.outfit_to_string(outfit, True) for outfit in outfits]
    assert result.output.index(second) < result.output.index(first)
