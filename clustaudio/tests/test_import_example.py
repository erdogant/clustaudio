import os

import pytest

from clustaudio import import_example


@pytest.mark.parametrize('data', ['atc', 'various'])
def test_import_example_from_any_directory(data, tmp_path, monkeypatch):
    """The example files are found, regardless of the working directory."""
    monkeypatch.chdir(tmp_path)
    paths = import_example(data=data, n=3)
    assert len(paths) == 3
    assert all(os.path.isfile(path) for path in paths)
