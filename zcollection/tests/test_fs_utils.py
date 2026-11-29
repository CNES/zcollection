# Copyright (c) 2023 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""
File system utility tests
=========================
"""
from typing import Any
import ntpath
import pathlib
import platform
from unittest import mock

import fsspec
import fsspec.implementations.local
import pytest

from .. import fs_utils
from .cluster import dask_client, dask_cluster  # noqa: F401

#: Test data
TEXT = '''Lorem ipsum dolor sit amet, consectetur adipiscing elit. Etiam porta
turpis dictum, porta tellus eu, convallis mi. Integer at placerat diam. Donec in
various neque. Morbi sed nisi finibus, mattis velit non, pulvinar metus. Duis
feugiat diam eget augue posuere, nec aliquam dolor tristique. Aliquam a dolor
vel ante sagittis dictum vel at dolor. Suspendisse velit dolor, vestibulum eget
aliquet ut, imperdiet at justo. Nullam sit amet suscipit orci, bibendum sagittis
orci. Aliquam mattis feugiat rutrum. Vivamus fermentum ex non mauris faucibus
vehicula. Donec odio lacus, viverra et hendrerit eu, mollis eget mauris. Duis
suscipit, velit nec finibus ullamcorper, nisi lorem fermentum tellus, ut viverra
nunc lorem ut odio. Duis eget ligula maximus, venenatis nulla a, commodo dolor.
Aenean justo sapien, mollis aliquam vestibulum id, suscipit a ligula. Phasellus
porta arcu erat, elementum faucibus leo auctor vel. Integer vel pharetra leo.'''


def test_join_path() -> None:
    """Test the join_path function."""
    assert fs_utils.join_path('a', 'b', 'c') == 'a/b/c'
    assert fs_utils.join_path('a', 'b', 'c', 'd') == 'a/b/c/d'
    assert fs_utils.join_path('a', 'b', 'c', 'd', 'e') == 'a/b/c/d/e'
    assert fs_utils.join_path('a', 'b', 'c', 'd', 'e', 'f') == 'a/b/c/d/e/f'


def test_get_fs() -> None:
    """Test the get_fs function."""
    fs = fs_utils.get_fs('file')
    assert isinstance(fs, fsspec.implementations.local.LocalFileSystem)
    fs = fs_utils.get_fs()
    assert isinstance(fs, fsspec.implementations.local.LocalFileSystem)


def test_fs_walk(tmp_path) -> None:
    """Test the fs_walk function."""
    item: Any

    for idx, item in enumerate([
        ('year=2014', 'month=5'),
        ('year=2014', 'month=5', 'day=2'),
        ('year=2014', 'month=5', 'day=1'),
        ('year=2014', 'month=5', 'day=3'),
        ('year=2014', 'month=4'),
        ('year=2014', 'month=4', 'day=16'),
        ('year=2014', 'month=4', 'day=24'),
        ('year=2014', 'month=4', 'day=27'),
        ('year=2014', 'month=4', 'day=20'),
        ('year=2014', 'month=4', 'day=29'),
        ('year=2014', 'month=4', 'day=14'),
        ('year=2014', 'month=4', 'day=25'),
        ('year=2014', 'month=4', 'day=19'),
        ('year=2014', 'month=4', 'day=12'),
        ('year=2014', 'month=4', 'day=23'),
        ('year=2014', 'month=4', 'day=17'),
        ('year=2014', 'month=4', 'day=28'),
        ('year=2014', 'month=4', 'day=13'),
        ('year=2014', 'month=4', 'day=21'),
        ('year=2014', 'month=4', 'day=15'),
        ('year=2014', 'month=4', 'day=18'),
        ('year=2014', 'month=4', 'day=26'),
        ('year=2014', 'month=4', 'day=22'),
        ('year=2014', 'month=4', 'day=30'),
    ]):
        path = pathlib.Path(tmp_path).joinpath(*item)
        path.mkdir(parents=True, exist_ok=False)
        if 'day' in item[-1]:
            with path.joinpath(f'file_{idx}.txt').open(mode='w',
                                                       encoding='utf-8'):
                ...

    fs = fs_utils.get_fs()
    listing1 = [
        fs.sep.join([root, item])
        for root, dirs, files in fs_utils.fs_walk(fs, str(tmp_path), sort=True)
        for item in files
    ]

    listing2 = [
        fs.sep.join([root, item]) for root, _dirs, files in fs_utils.fs_walk(
            fs, str(tmp_path), sort=False) for item in files
    ]

    assert listing1 == sorted(listing2)

    assert list(
        fs_utils.fs_walk(fs,
                         str(pathlib.Path(tmp_path).joinpath('inexistent')),
                         sort=True)) == [('', [], [])]


def test_normalize_path() -> None:
    """Test the normalize_path function."""
    fs = fsspec.filesystem('file')
    root = str(pathlib.Path('/').resolve())
    if platform.system() == 'Windows':
        root = root.replace('\\', '/')

    def istrcmp(str1, str2):
        """Compare strings without regard to case."""
        if platform.system() == 'Windows':
            str1 = str1.replace('\\', '/')
            str2 = str2.replace('\\', '/')
            if str1.endswith(':'):
                str1 += '/'
            if str2.endswith(':'):
                str2 += '/'
        return str1.lower() == str2.lower()

    assert istrcmp(fs_utils.normalize_path(fs, '/'), root)
    assert istrcmp(fs_utils.normalize_path(fs, './foo'),
                   str(pathlib.Path('.').resolve() / 'foo'))

    fs = fsspec.filesystem('memory')
    assert fs_utils.normalize_path(fs, '/') == '/'
    assert fs_utils.normalize_path(fs, './foo') == '/foo'

    fs = fsspec.filesystem('s3')
    assert fs_utils.normalize_path(fs, '/') == '/'
    assert fs_utils.normalize_path(fs, './foo') == './foo'


@pytest.mark.parametrize('path', [
    '/memory-path-on-windows',
    r'C:\Users\runner\memory-path-on-windows',
])
def test_memory_paths_remain_readable_on_a_windows_host(path) -> None:
    """Normalizing a memory path preserves its keys on every host OS."""
    fs = fsspec.filesystem('memory')
    fs.pipe_file(fs_utils.join_path(path, 'data'), b'content')
    try:
        with mock.patch.object(fs_utils, 'os') as windows_os:
            windows_os.path = ntpath
            normalized = fs_utils.normalize_path(fs, path)

        assert fs.cat_file(fs_utils.join_path(normalized,
                                              'data')) == b'content'
    finally:
        fs.rm(path, recursive=True)


def test_copy_file(tmp_path) -> None:
    """Test copying a file across file systems."""
    fs_source = fsspec.filesystem('file')
    fs_target = fsspec.filesystem('memory')
    path = str(tmp_path / 'foo.txt')
    with fs_source.open(path, mode='wb', encoding='utf-8') as stream:
        stream.write(TEXT.encode('utf-8'))
    fs_utils.copy_file(path, 'foo.txt', fs_source, fs_target)

    assert fs_target.cat('foo.txt').decode('utf-8') == TEXT


def test_copy_files(tmp_path) -> None:
    """Test copying multiple files across file systems."""
    source = tmp_path / 'source'
    target = tmp_path / 'target'
    fs_source = fsspec.filesystem('file')
    fs_target = fsspec.filesystem('file')
    fs_source.mkdir(source)
    fs_target.mkdir(target)
    paths = [
        str(source / item) for item in (
            'foo.txt',
            'bar.txt',
            'baz.txt',
        )
    ]
    for path in paths:
        with fs_source.open(path, mode='wb', encoding='utf-8') as stream:
            stream.write(TEXT.encode('utf-8'))
    fs_utils.copy_files(paths, str(target), fs_source, fs_target)

    for item in fs_target.ls(str(target)):
        assert fs_target.cat(item).decode('utf-8') == TEXT


def test_copy_tree(tmp_path) -> None:
    """Test copying a directory tree across file systems."""
    item: Any
    fs_source = fsspec.filesystem('file')
    fs_target = fsspec.filesystem('memory')

    for idx, item in enumerate([
        ('year=2014', 'month=5'),
        ('year=2014', 'month=5', 'day=2'),
        ('year=2014', 'month=5', 'day=1'),
        ('year=2014', 'month=5', 'day=3'),
        ('year=2014', 'month=4'),
        ('year=2014', 'month=4', 'day=16'),
        ('year=2014', 'month=4', 'day=24'),
        ('year=2014', 'month=4', 'day=27'),
        ('year=2014', 'month=4', 'day=20'),
        ('year=2014', 'month=4', 'day=29'),
        ('year=2014', 'month=4', 'day=14'),
        ('year=2014', 'month=4', 'day=25'),
        ('year=2014', 'month=4', 'day=19'),
        ('year=2014', 'month=4', 'day=12'),
        ('year=2014', 'month=4', 'day=23'),
        ('year=2014', 'month=4', 'day=17'),
        ('year=2014', 'month=4', 'day=28'),
        ('year=2014', 'month=4', 'day=13'),
        ('year=2014', 'month=4', 'day=21'),
        ('year=2014', 'month=4', 'day=15'),
        ('year=2014', 'month=4', 'day=18'),
        ('year=2014', 'month=4', 'day=26'),
        ('year=2014', 'month=4', 'day=22'),
        ('year=2014', 'month=4', 'day=30'),
    ]):
        path = fs_utils.join_path(str(tmp_path), *item)
        fs_source.makedirs(path, exist_ok=False)
        if 'day' in item[-1]:
            with fs_source.open(fs_utils.join_path(path, f'file_{idx}.txt'),
                                mode='wb',
                                encoding='utf-8') as stream:
                stream.write(TEXT.encode('utf-8'))

    fs_utils.copy_tree(str(tmp_path), '/tree', fs_source, fs_target)

    for root, dirs, files in fs_utils.fs_walk(fs_target, '/tree'):
        for item in files:
            assert fs_target.cat(fs_utils.join_path(
                root, item)).decode('utf-8') == TEXT
        for item in dirs:
            directory_structure = item.replace('\\', '/')
            parts = directory_structure.replace('/tree/',
                                                '').split(fs_target.sep)
            assert parts[0] == 'year=2014'
            if len(parts) > 1:
                assert parts[1] in ['month=4', 'month=5']
            if len(parts) > 2:
                assert 'day=' in parts[2]
            if len(parts) > 3:
                assert 'file_' in parts[3]
                assert parts[3].endswith('.txt')


def test_copy_tree_does_not_create_a_target_for_an_absent_source(
        tmp_path) -> None:
    """An absent source raises before the target directory is created."""
    fs = fsspec.filesystem('file')
    target = str(tmp_path / 'target')

    with pytest.raises(FileNotFoundError):
        fs_utils.copy_tree(str(tmp_path / 'missing'), target, fs, fs)

    assert not fs.exists(target)


def test_copy_tree_raises_a_listing_error(tmp_path, monkeypatch) -> None:
    """An unreadable child directory prevents a partial copy."""
    source = tmp_path / 'source'
    source.joinpath('child').mkdir(parents=True)
    fs = fsspec.filesystem('file')
    listing = fs.ls

    def deny_child(path, *args, **kwargs):
        if str(path).endswith('/child'):
            raise PermissionError('injected listing failure')
        return listing(path, *args, **kwargs)

    monkeypatch.setattr(fs, 'ls', deny_child)
    target = str(tmp_path / 'target')

    with pytest.raises(PermissionError, match='injected listing failure'):
        fs_utils.copy_tree(str(source), target, fs, fs)

    assert not fs.exists(target)


def test_remove_tree_raises_if_the_directory_still_exists(
        tmp_path, monkeypatch) -> None:
    """A missing child does not make a failed directory removal succeed."""
    fs = fsspec.filesystem('file')

    def fail_removal(*args, **kwargs):
        raise FileNotFoundError('injected missing child')

    monkeypatch.setattr(fs, 'rm', fail_removal)

    with pytest.raises(FileNotFoundError, match='injected missing child'):
        fs_utils.remove_tree(fs, str(tmp_path))


@pytest.mark.parametrize('failure', ['write', 'replace'])
def test_replace_file_preserves_local_file_on_failure(tmp_path, monkeypatch,
                                                      failure) -> None:
    """An interrupted write or replacement preserves the previous content."""
    fs = fsspec.filesystem('file')
    path = str(tmp_path / 'config.json')
    fs_utils.replace_file(fs, path, 'first')
    fs_utils.replace_file(fs, path, 'second')
    assert fs.cat_file(path) == b'second'

    if failure == 'write':
        pipe_file = fs.pipe_file

        def interrupt_write(target, value, **kwargs):
            pipe_file(target, value[:3], **kwargs)
            raise OSError('interrupted write')

        monkeypatch.setattr(fs, 'pipe_file', interrupt_write)
    else:

        def refuse_replace(source, destination):
            raise OSError('interrupted replacement')

        monkeypatch.setattr(fs_utils.os, 'replace', refuse_replace)

    with pytest.raises(OSError, match='interrupted'):
        fs_utils.replace_file(fs, path, 'third')

    assert fs.cat_file(path) == b'second'
    assert sorted(item.name for item in tmp_path.iterdir()) == ['config.json']


def test_replace_file_in_directory_filesystem(tmp_path) -> None:
    """Replace a file using a path relative to a directory file system."""
    fs = fsspec.filesystem('dir',
                           path=str(tmp_path),
                           fs=fsspec.filesystem('file'))
    fs_utils.replace_file(fs, 'config.json', 'first')
    fs_utils.replace_file(fs, 'config.json', b'second')
    assert (tmp_path / 'config.json').read_bytes() == b'second'


def test_replace_file_writes_an_object_store_in_one_request(tmp_path) -> None:
    """Write directly to the target path on non-local file systems.

    Renaming an object-store key requires a copy. Writing directly avoids
    that copy and sends the new content in a single request.
    """
    fs = fsspec.filesystem('memory')
    path = '/config.json'
    written: list[str] = []
    held = fs.pipe_file

    def record(target, value, **kwargs):
        written.append(target)
        return held(target, value, **kwargs)

    fs.pipe_file = record
    try:
        fs_utils.replace_file(fs, path, 'first')
    finally:
        fs.pipe_file = held

    assert written == [path]
    assert fs.cat_file(path) == b'first'
    fs.rm(path)
