import os
from setuptools import setup
from Cython.Build import cythonize
from distutils.extension import Extension

# 设置项目名称和源码目录
MODULE_NAME = "my_project"  # 项目名称
SRC_DIR = "/home/litaozhao/Code_tobiopsy"  # 源码目录

# 忽略的文件
IGNORE_FILES = ["__init__.py", "activate_this.py", "setup.py"]

# 遍历目录并找到所有 .py 文件
def get_py_files(directory):
    py_files = []
    for root, _, files in os.walk(directory):
        if ".venv" in root:  # 排除虚拟环境目录
            continue
        for file in files:
            if file.endswith(".py") and file not in IGNORE_FILES:
                py_files.append(os.path.join(root, file))
    return py_files

# 创建 Extension 对象
def get_extensions(py_files):
    extensions = []
    for py_file in py_files:
        # 替换路径分隔符为点号，并移除扩展名
        module_name = py_file.replace(os.path.sep, ".").replace(".py", "")
        # 移除路径中的特殊字符
        module_name = module_name.lstrip(".")
        # 移除绝对路径部分
        module_name = module_name.replace(SRC_DIR + ".", "")
        # module_name = module_name.replace(".", "")
        extensions.append(Extension(module_name, [py_file]))
    return extensions

# 遍历目录并找到所有 .py 文件
def get_py_files_c(directory):
    py_files = []
    for root, _, files in os.walk(directory):
        if ".venv" in root:  # 排除虚拟环境目录
            continue
        for file in files:
            if file.endswith(".c") and file not in IGNORE_FILES:
                os.remove(os.path.join(root, file))
    return py_files

# 获取所有 .py 文件
# py_files = get_py_files_c(SRC_DIR)
py_files = get_py_files(SRC_DIR)
setup(
    name=MODULE_NAME,
    ext_modules=cythonize(get_extensions(py_files), compiler_directives={'language_level': 3}),
    script_args=["build_ext", "--inplace"]
)