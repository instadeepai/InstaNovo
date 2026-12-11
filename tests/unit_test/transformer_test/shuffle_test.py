import copy
from typing import Any
from unittest.mock import patch

import datasets
from omegaconf import DictConfig, open_dict

from instanovo.transformer.train import TransformerTrainer


def _shuffle_kwargs(config: DictConfig) -> dict[str, Any]:
    shuffle = datasets.IterableDataset.shuffle
    with patch.object(datasets.IterableDataset, "shuffle", autospec=True, side_effect=shuffle) as spy:
        TransformerTrainer(config)
    assert spy.call_count == 1, "the training set was not shuffled through IterableDataset.shuffle"
    return dict(spy.call_args.kwargs)


def test_shuffle_buffer_is_fed_from_one_shard_at_a_time(instanovo_config: DictConfig) -> None:
    """Each shard feeding the shuffle buffer keeps a decoded Parquet batch in memory per worker."""
    config = copy.deepcopy(instanovo_config)
    with open_dict(config):
        config["mlflow_enabled"] = False  # Only train() closes the MLflow run.

    assert _shuffle_kwargs(config)["max_buffer_input_shards"] == 1


def test_shuffle_buffer_input_shards_is_configurable(instanovo_config: DictConfig) -> None:
    """``shuffle_buffer_input_shards`` sets how many shards feed the buffer at once."""
    config = copy.deepcopy(instanovo_config)
    with open_dict(config):
        config["mlflow_enabled"] = False
        config["shuffle_buffer_input_shards"] = 4

    assert _shuffle_kwargs(config)["max_buffer_input_shards"] == 4
