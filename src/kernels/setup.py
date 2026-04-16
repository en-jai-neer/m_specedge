from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="fused_int8_quant",
    ext_modules=[
        CUDAExtension(
            name="fused_int8_quant",
            sources=["fused_int8_quant.cu"],
            extra_compile_args={
                "nvcc": [
                    "-O3",
                    "-gencode=arch=compute_87,code=sm_87",  # Jetson Orin
                    "-gencode=arch=compute_80,code=sm_80",  # A100
                    "--use_fast_math",
                ],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
