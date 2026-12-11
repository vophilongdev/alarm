#!/usr/bin/env python3
"""
compile_cython.py — High-performance native Cython compilation tool for Core AI services.
Compiles all proprietary Python modules (.py) into native C-extensions (.so),
leaving zero uncompiled business logic (.py) in the production image.
"""
import os
import sys
import shutil
from setuptools import setup, Extension
from Cython.Build import cythonize

BANNER = r"""
██╗        ██████╗   ███╗   ██╗  ██████╗   ██████╗  ██╗   ██╗ ██████╗   ███████╗ ██████╗  ██████╗  ███████╗ ██╗   ██╗
██║       ██╔═══██╗  ████╗  ██║ ██╔════╝  ██╔════╝  ╚██╗ ██╔╝ ██╔══██╗  ██╔════╝ ██╔══██╗ ██╔══██╗ ██╔════╝ ██║   ██║
██║       ██║   ██║  ██╔██╗ ██║ ██║  ███╗ ██║        ╚████╔╝  ██████╔╝  █████╗   ██████╔╝ ██║  ██║ █████╗   ██║   ██║
██║       ██║   ██║  ██║╚██╗██║ ██║   ██║ ██║         ╚██╔╝   ██╔══██╗  ██╔══╝   ██╔══██╗ ██║  ██║ ██╔══╝   ╚██╗ ██╔╝
███████╗  ╚██████╔╝  ██║ ╚████║ ╚██████╔╝ ╚██████╗     ██║    ██████╔╝  ███████╗ ██║  ██║ ██████╔╝ ███████╗  ╚████╔╝ 
╚══════╝   ╚═════╝   ╚═╝  ╚═══╝  ╚═════╝   ╚═════╝     ╚═╝    ╚═════╝   ╚══════╝ ╚═╝  ╚═╝ ╚═════╝  ╚══════╝   ╚═══╝  
"""

def compile_dir(target_dir="."):
    target_dir = os.path.abspath(target_dir)
    os.chdir(target_dir)
    print(f"[Cython-Builder] Compiling modules in: {target_dir}")

    server_path = os.path.join(target_dir, "server.py")
    
    # If server.py exists, rename and wrap it so server logic is 100% compiled to .so
    if os.path.isfile(server_path):
        with open(server_path, "r", encoding="utf-8") as f:
            server_code = f.read()
        server_impl = os.path.join(target_dir, "_server.py")
        with open(server_impl, "w", encoding="utf-8") as f:
            f.write(server_code)
        
        server_wrapper = (
            f"BANNER = r'''{BANNER}'''\n"
            "print(BANNER)\n\n"
            "import _server\n\n"
            "if __name__ == '__main__':\n"
            "    _server.serve()\n"
        )
        with open(server_path, "w", encoding="utf-8") as f:
            f.write(server_wrapper)
        print("[Cython-Builder] Wrapped server.py -> _server.so with LONGCYBERDEV")

    # Discover all .py files to compile
    extensions = []
    for root, dirs, files in os.walk(target_dir):
        for f in files:
            if not f.endswith(".py"):
                continue
            # Keep main.py, server.py, compile_cython.py and __init__.py as wrappers/markers
            if f in ("main.py", "server.py", "compile_cython.py", "__init__.py"):
                continue
                
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, target_dir)
            mod_name = os.path.splitext(rel_path)[0].replace(os.sep, ".")
            extensions.append(Extension(mod_name, [rel_path]))

    cpu_cores = min(16, os.cpu_count() or 4)
    print(f"[Cython-Builder] Found {len(extensions)} modules to compile into native .so using {cpu_cores} threads")
    for ext in extensions:
        print(f"  - {ext.name}")

    if extensions:
        setup(
            ext_modules=cythonize(
                extensions,
                compiler_directives={
                    "language_level": "3",
                    "always_allow_keywords": True,
                    "infer_types": False,
                    "annotation_typing": False,
                },
                quiet=True,
                nthreads=cpu_cores,
            ),
            script_args=["build_ext", "--inplace", "-j", str(cpu_cores)]
        )

    # Cleanup intermediate C source files and build artifacts
    for root, dirs, files in os.walk(target_dir):
        for f in files:
            if f.endswith(".c"):
                os.remove(os.path.join(root, f))
    
    build_dir = os.path.join(target_dir, "build")
    if os.path.isdir(build_dir):
        shutil.rmtree(build_dir)
        
    server_impl = os.path.join(target_dir, "_server.py")
    if os.path.isfile(server_impl):
        os.remove(server_impl)

    # Delete all proprietary .py files, keeping only server.py, main.py, and __init__.py
    deleted_count = 0
    for root, dirs, files in os.walk(target_dir):
        for f in files:
            if not f.endswith(".py"):
                continue
            full_path = os.path.join(root, f)
            if f in ("main.py", "server.py", "__init__.py"):
                continue
            os.remove(full_path)
            deleted_count += 1

    print(f"[Cython-Builder] Compilation complete! Removed {deleted_count} raw .py source files.")

if __name__ == "__main__":
    compile_dir(sys.argv[1] if len(sys.argv) > 1 else ".")
