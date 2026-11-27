import pytest
from hypothesis import settings

from shrinkrank.gen import generate
from shrinkrank.outliers import tenant_outliers
from shrinkrank.posterior import cell_posteriors
from shrinkrank.prior import fit_priors

settings.register_profile("shrinkrank", database=None, deadline=None, derandomize=True)
settings.load_profile("shrinkrank")


@pytest.fixture(scope="session")
def generated():
    return generate(19)


@pytest.fixture(scope="session")
def ds(generated):
    return generated[0]


@pytest.fixture(scope="session")
def truth(generated):
    return generated[1]


@pytest.fixture(scope="session")
def priors(ds):
    return fit_priors(ds)


@pytest.fixture(scope="session")
def post(ds, priors):
    return cell_posteriors(ds, priors)


@pytest.fixture(scope="session")
def outlier_rows(ds):
    return tenant_outliers(ds)
