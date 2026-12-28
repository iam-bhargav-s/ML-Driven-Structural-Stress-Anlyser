@echo off
REM One-click run of the whole ML pipeline on Windows.
REM Needs Python 3.10+ (python.org, tick "Add python.exe to PATH" when installing).
cd /d "%~dp0"
echo === Installing Python packages (first time only) ===
python -m pip install -r requirements.txt
if errorlevel 1 goto :error
echo.
echo === Step 1: reading the TrussGraph JSON files ===
python prepare_data.py
if errorlevel 1 goto :error
echo.
echo === Step 2: training Linear, Random Forest, XGBoost and Neural Network models ===
python train_model.py
if errorlevel 1 goto :error
echo.
echo === Step 3: predicting the Pratt vs Howe load stages -> results.json ===
python predict_scenarios.py
if errorlevel 1 goto :error
echo.
echo === Step 4: influence lines for moving vehicles (from the dataset geometries) ===
python generate_influence_data.py
if errorlevel 1 goto :error
echo.
echo === Step 5: training the neural network for moving loads ===
python train_traffic_model.py
if errorlevel 1 goto :error
echo.
echo === Step 6: traffic scenario -> results_traffic.json ===
python predict_traffic.py
if errorlevel 1 goto :error
echo.
echo ALL DONE. Now open Blender and run build_bridges.py (see README.md).
pause
exit /b 0

:error
echo.
echo Something went wrong - scroll up to see the error message.
pause
exit /b 1
