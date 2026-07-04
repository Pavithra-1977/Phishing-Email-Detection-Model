@echo off
echo ============================================================
echo   Pushing Phishing Email Detection Model to GitHub
echo ============================================================
echo.

cd /d "%~dp0"

if exist ".git" (
    rmdir /s /q .git
)

git init -b main
git config user.email "toxiclikeyou1977@gmail.com"
git config user.name "Pavithra-1977"
git add .
git commit -m "Initial commit: Phishing Email Detection Model"
git remote add origin https://github.com/Pavithra-1977/Phishing-Email-Detection-Model.git
git push -u origin main

echo.
if %ERRORLEVEL% EQU 0 (
    echo SUCCESS! Visit: https://github.com/Pavithra-1977/Phishing-Email-Detection-Model
) else (
    echo Push failed - enter your GitHub credentials when prompted.
)
echo.
pause
