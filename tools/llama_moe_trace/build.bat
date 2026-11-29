@echo off
rem Build moe_trace.exe against a llama.cpp RELEASE: headers from the matching source tag,
rem import libs generated from the release DLLs (releases ship no .lib).
rem   build.bat <release dir> <source dir>
rem e.g. build.bat <path-to>\llama-cpp-b12816-cuda <path-to>\_dl-b12816\llama.cpp-b12816
setlocal enabledelayedexpansion
set REL=%~1
set SRC=%~2
if "%REL%"=="" goto usage
if "%SRC%"=="" goto usage
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set OUT=%~dp0build
if not exist "%OUT%" mkdir "%OUT%"
for %%D in (llama ggml ggml-base) do (
  dumpbin /nologo /exports "%REL%\%%D.dll" > "%OUT%\%%D.exports.txt" || exit /b 1
  python "%~dp0mkdef.py" "%OUT%\%%D.exports.txt" %%D > "%OUT%\%%D.def" || exit /b 1
  lib /nologo /machine:x64 /def:"%OUT%\%%D.def" /out:"%OUT%\%%D.lib" >nul || exit /b 1
)
cl /nologo /O2 /EHsc /std:c++17 /MD /wd4996 /I"%SRC%\include" /I"%SRC%\ggml\include" "%~dp0moe_trace.cpp" /Fo"%OUT%\\" /Fe"%OUT%\moe_trace.exe" /link "%OUT%\llama.lib" "%OUT%\ggml.lib" "%OUT%\ggml-base.lib" || exit /b 1
copy /y "%OUT%\moe_trace.exe" "%REL%\moe_trace.exe" >nul
echo built %REL%\moe_trace.exe
exit /b 0
:usage
echo usage: build.bat ^<release dir^> ^<source dir^>
exit /b 2
