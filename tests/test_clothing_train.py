import pandas as pd

from perfect_clothing.train import activity_groups


def test_activity_groups_include_every_variant_of_merged_segments():
    data = pd.DataFrame({
        "source_ids": [None, None, None, None, None, (8, 2, 5)],
    }, index=[8, 2, 5, 9, 8, 2])

    assert activity_groups(data).tolist() == [2, 2, 2, 9, 2, 2]
    assert activity_groups(data.drop(columns="source_ids")).equals(data.index)
