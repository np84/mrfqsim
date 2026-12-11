#!/usr/bin/env python
"""Build script for ``qugm``.

Undirected-graphical-model inference for quantum-circuit simulation: the
native extension ``qugm_native`` provides the engines (exact, ve, kikuchi,
gibbs, sqm, ais/ais_block) used by the paper's experiments.

Build in place::

    python3 setup.py build_ext --inplace

Requires a C++17 compiler with OpenMP and NumPy >= 1.26. The ``npymath`` /
``npyrandom`` static libraries shipped with NumPy live in version-dependent
locations, so they are located dynamically.
"""
import glob
from os.path import join, dirname
from platform import system

from setuptools import Extension, setup
import numpy

SYSTEM = system()
if SYSTEM == 'Windows':
    C_LINK_FLAGS = []
    C_COMP_FLAGS = ['/O2', '/openmp:experimental']
else:
    C_LINK_FLAGS = ['-fopenmp']
    C_COMP_FLAGS = ['-O3', '-fopenmp', '-march=native']

NP_INCL = numpy.get_include()
NP_ROOT = dirname(numpy.__file__)


def _find_lib_dir(libname):
    """Directory containing ``lib<libname>.{a,so,lib}`` shipped with NumPy."""
    patterns = [
        join(NP_ROOT, '**', 'lib%s.*' % libname),
        join(NP_ROOT, '**', '%s.lib' % libname),
    ]
    for pattern in patterns:
        hits = glob.glob(pattern, recursive=True)
        if hits:
            return dirname(hits[0])
    return join(NP_INCL, '..', 'lib')


LIBRARY_DIRS = sorted({_find_lib_dir('npymath'), _find_lib_dir('npyrandom')})

setup(
    name='qugm',
    version='0.1.0',
    description='Undirected graphical models for quantum-circuit simulation',
    license='PolyForm-Noncommercial-1.0.0',
    packages=['qugm'],
    ext_modules=[
        Extension(
            'qugm_native',
            sources=[join('qugm', 'src', 'native.cpp')],
            libraries=['npymath', 'npyrandom'],
            include_dirs=[NP_INCL, join('qugm', 'src')],
            library_dirs=LIBRARY_DIRS,
            extra_compile_args=C_COMP_FLAGS,
            extra_link_args=C_LINK_FLAGS,
            language='c++',
        ),
    ],
)
