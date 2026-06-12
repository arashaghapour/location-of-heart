@echo off
title training model

if not exist mlenv (
    python -m venv mlenv
)
call mlenv\Scripts\activate
if exist requirements.txt (
    pip install -r requirements.txt -i https://mirror2.chabokan.net/pypi/simple/ --trusted-host mirror2.chabokan.net
)
python "./main.py"