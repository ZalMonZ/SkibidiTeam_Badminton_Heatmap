@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Badminton Motion + Heatmap - Skibidi Team ===
where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    py -3 badminton_heatmap_final.py %*
) else (
    python badminton_heatmap_final.py %*
)
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Chuong trinh ket thuc voi loi (ma %ERRORLEVEL%). Nhan phim bat ky de dong...
    pause >nul
)
