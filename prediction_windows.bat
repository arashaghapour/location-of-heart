@echo off
title Running MONAI Model Inference

if not exist mlenv (
    python -m venv mlenv
)
call mlenv\Scripts\activate
if exist requirements.txt (
    pip install -r requirements.txt -i https://mirror2.chabokan.net/pypi/simple/ --trusted-host mirror2.chabokan.net
)
python "./app.py"

echo.
echo Execution finished. Press any key to exit...
pause