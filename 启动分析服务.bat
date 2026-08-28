@echo off
chcp 65001 >nul
title 点云货物尺寸测量分析服务
cd /d "%~dp0"
echo ============================================
echo   点云货物尺寸测量分析服务 (大港堆场)
echo   http://localhost:8765/
echo ============================================
echo.
echo 启动后会自动打开浏览器...
echo 按 Ctrl+C 停止服务
echo.
start "" http://localhost:8765/
python analyze_server.py 8765
pause
