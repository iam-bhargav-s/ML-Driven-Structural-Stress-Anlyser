@echo off
REM Renders the traffic animation to renders\traffic_demo_0001-XXXX.mp4 without opening the Blender window.
REM Usage: double-click (full HD)   or   run "render_video.bat fast" for a quick half-size test.
REM If Blender stops part way, just run this again - finished frames are kept and it continues.
cd /d "%~dp0"
set "BLENDER="
if exist "%~dp0blender_path.txt" set /p BLENDER=<"%~dp0blender_path.txt"
if not defined BLENDER for /d %%D in ("%ProgramFiles%\Blender Foundation\Blender*") do if exist "%%D\blender.exe" set "BLENDER=%%D\blender.exe"
if not defined BLENDER for /d %%D in ("%ProgramFiles(x86)%\Steam\steamapps\common\Blender*") do if exist "%%D\blender.exe" set "BLENDER=%%D\blender.exe"
if not defined BLENDER (
  echo Could not find blender.exe.
  echo Put the full path of blender.exe on one line in a file named blender_path.txt next to this .bat
  echo e.g.  C:\Program Files\Blender Foundation\Blender 4.2\blender.exe
  pause
  exit /b 1
)
if not exist "bridge_traffic.blend" (
  echo bridge_traffic.blend not found - open Blender, run build_bridges.py once, then run this again.
  pause
  exit /b 1
)
echo Using "%BLENDER%"
"%BLENDER%" -b -y "bridge_traffic.blend" --python "render_video.py" -- %1
echo.
echo Finished. The video is in the renders folder (traffic_demo_0001-1023.mp4).
echo If it says some frames are missing, run render_video.bat again to continue.
pause
