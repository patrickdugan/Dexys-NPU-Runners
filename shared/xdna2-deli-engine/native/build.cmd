@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if "%FLM_DIR%"=="" set "FLM_DIR=%USERPROFILE%\flm-bin\extracted"
set "NATIVE_DIR=%~dp0"
set "BUILD_DIR=%NATIVE_DIR%build"
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

python "%NATIVE_DIR%gen_import_libs.py" "%FLM_DIR%" "%BUILD_DIR%"
if errorlevel 1 exit /b 1

cl.exe /nologo /LD /O2 /arch:AVX2 /MD /EHsc /std:c++20 ^
    "%NATIVE_DIR%xdna2_deli_npu.cpp" ^
    /Fo"%BUILD_DIR%\xdna2_deli_npu.obj" ^
    /Fe"%BUILD_DIR%\xdna2_deli_npu.dll" ^
    /link /LIBPATH:"%BUILD_DIR%" ^
    xrt_coreutil.lib lm_head.lib nanbeige_npu.lib gemm.lib dequant.lib d3_npu.lib
if errorlevel 1 exit /b 1

echo BUILD OK: %BUILD_DIR%\xdna2_deli_npu.dll
