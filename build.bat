@echo off
set NVCC=nvcc -O3 -use_fast_math -arch=native
echo === building FLOAT tiers 0-4 ===
nvcc -O3 -o flops.exe flops.cu
if errorlevel 1 goto :end
%NVCC% -o flops_tier1.exe flops_tier1.cu
if errorlevel 1 goto :end
%NVCC% -o flops_tier2.exe flops_tier2.cu
if errorlevel 1 goto :end
%NVCC% -o flops_tier3.exe flops_tier3.cu
if errorlevel 1 goto :end
%NVCC% -o flops_tier4.exe flops_tier4.cu
if errorlevel 1 goto :end
echo === building INTEGER tiers 0-4 ===
%NVCC% -o ints.exe ints.cu
if errorlevel 1 goto :end
%NVCC% -o ints_tier1.exe ints_tier1.cu
if errorlevel 1 goto :end
%NVCC% -o ints_tier2.exe ints_tier2.cu
if errorlevel 1 goto :end
%NVCC% -o ints_tier3.exe ints_tier3.cu
if errorlevel 1 goto :end
%NVCC% -o ints_tier4.exe ints_tier4.cu
if errorlevel 1 goto :end
echo.
echo ############ FLOAT: how many FLOPS in one second ############
echo.
echo ============ TIER 0 (naive FP32 SIMT) ============
flops.exe
echo.
echo ============ TIER 1 (tuned FP32 SIMT) ============
flops_tier1.exe
echo.
echo ============ TIER 2 (tensor cores / WMMA) ========
flops_tier2.exe
echo.
echo ============ TIER 3 (packed FP16, half2) =========
flops_tier3.exe
echo.
echo ============ TIER 4 (fp16 + int8, two pipes) =====
flops_tier4.exe
echo.
echo ########## INTEGER: how many MACs in one second ###########
echo.
echo ============ TIER 0 (naive int32) =================
ints.exe
echo.
echo ============ TIER 1 (tuned int32 IMAD) ============
ints_tier1.exe
echo.
echo ============ TIER 2 (tensor cores: not available) ==
ints_tier2.exe
echo.
echo ============ TIER 3 (int8 dp4a) ===================
ints_tier3.exe
echo.
echo ============ TIER 4 (do int streams stack?) =======
ints_tier4.exe
:end
pause
