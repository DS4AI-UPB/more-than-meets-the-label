"""Shared fixtures: one synthetic project (planted effects, fast settings), run once per test session."""

from __future__ import annotations

import pytest

from rona_outlets import pipeline
from rona_outlets.analyses.base import Context
from rona_outlets.config import load_settings
from rona_outlets.synthetic import SyntheticDesign, write_project


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    """(settings file, settings) of a synthetic project with planted effects."""
    folder = tmp_path_factory.mktemp("project")
    path = write_project(folder, SyntheticDesign(), fast=True)
    return path, load_settings(path)


@pytest.fixture(scope="session")
def ctx(project):
    return Context.from_settings(project[1])


@pytest.fixture(scope="session")
def ran(project, ctx):
    """The project after `rona-outlets run` (every analysis)."""
    results = pipeline.run(project[1])
    return ctx, results
