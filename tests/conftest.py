import pytest

from pharmaalign.pipeline import prepare, split_gold
from pharmaalign.synthetic import build_world


@pytest.fixture(scope="session")
def world():
    return build_world(seed=0)


@pytest.fixture(scope="session")
def prepared(world):
    med, sno, gold, dm, ds = world
    return prepare(med, sno, gold, dm, ds, k_block=10, use_hierarchy=True)


@pytest.fixture(scope="session")
def splits(world):
    return split_gold(world[2], val_fraction=0.5, seed=1)
