import sys
from setuptools import setup, find_packages
from torch.utils import cpp_extension

# MSVC needs the language standard forced onto every compile line: distutils drops
# `extra_compile_args` for some sub-invocations, and torch >= 2.9's headers use
# designated initializers and default member initializers on bit-fields, both of
# which MSVC only accepts under /std:c++20 (error C7555 / C7582 otherwise). GCC and
MSVC_STD = '/std:c++17'

if sys.platform == 'win32':
    import setuptools._distutils.ccompiler
    old_compile = setuptools._distutils.ccompiler.CCompiler.compile
    def new_compile(self, sources, output_dir=None, macros=None, include_dirs=None, debug=0, extra_preargs=None, extra_postargs=None, depends=None):
        if extra_postargs is None:
            extra_postargs = []
        extra_postargs.append(MSVC_STD)
        return old_compile(self, sources, output_dir, macros, include_dirs, debug, extra_preargs, extra_postargs, depends)
    setuptools._distutils.ccompiler.CCompiler.compile = new_compile

setup(
    name='synapsefs',
    version='0.1.0',
    packages=find_packages(),
    ext_modules=[
        cpp_extension.CppExtension(
            name='synapsefs.core.range_coder_ext',
            sources=['synapsefs/core/csrc/range_coder.cpp'],
            extra_compile_args=['/O2', MSVC_STD] if sys.platform == 'win32' else ['-O3', '-std=c++17'],
        )
    ],
    cmdclass={'build_ext': cpp_extension.BuildExtension.with_options(use_ninja=False)}
)
