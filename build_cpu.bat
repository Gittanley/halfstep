@echo off
rem CPU counterpart of the GPU ladder. Needs g++ (MSYS2/MinGW) on PATH.
echo === building CPU scalar build (no auto-vectorization) ===
g++ -O3 -mfma -ffp-contract=fast -fno-tree-vectorize -fno-tree-slp-vectorize -DSCALAR -o cpu_scalar.exe cpu_ops.cpp
if errorlevel 1 goto :end
echo === building CPU AVX2 build ===
g++ -O3 -mavx2 -mfma -ffp-contract=fast -o cpu_vec.exe cpu_ops.cpp
if errorlevel 1 goto :end
echo.
echo ============ CPU, SCALAR UNITS ============
cpu_scalar.exe
echo.
echo ============ CPU, AVX2 256-BIT UNITS ============
cpu_vec.exe
:end
pause
