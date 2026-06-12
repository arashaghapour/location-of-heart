#!/bin/bash

echo -ne "\033]0;Running MONAI Model Inference\007"

if [ ! -d "mlenv" ]; then
    python3 -m venv mlenv
fi

source mlenv/bin/activate

if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt -i https://mirror2.chabokan.net/pypi/simple/ --trusted-host mirror2.chabokan.net
fi

python3 "./app.py"

echo ""
read -p "Execution finished. Press [Enter] key to exit..."