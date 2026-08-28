import sys
from setuptools import setup, find_packages
from torch.utils import cpp_extension

extra_compile_args = ['-O3', '-std=c++17'] if sys.platform != 'win32' else {'cxx': ['/O2', '/std:c++17']}

setup(
    name='synapsefs',
    version='0.1.0',
    packages=find_packages(),
    ext_modules=[
        cpp_extension.CppExtension(
            name='synapsefs.core.range_coder_ext',
            sources=['synapsefs/core/csrc/range_coder.cpp'],
            extra_compile_args=extra_compile_args,
        )
    ],
    cmdclass={'build_ext': cpp_extension.BuildExtension}
)
