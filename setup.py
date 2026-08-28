from setuptools import setup, Extension
from torch.utils import cpp_extension

setup(
    ext_modules=[
        cpp_extension.CppExtension(
            name='synapsefs.core.csrc.range_coder_ext',
            sources=['synapsefs/core/csrc/range_coder.cpp'],
            extra_compile_args=['/std:c++17'],
        )
    ],
    cmdclass={'build_ext': cpp_extension.BuildExtension}
)
