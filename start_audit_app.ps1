# 启动阶段 4：C/C++ 静态代码漏洞审计与 CWE 诊断 Web 系统
Write-Host "正在加载改进版 CLeVeR 模型权重并启动 Web 服务 (http://127.0.0.1:7860)..." -ForegroundColor Cyan
Set-Location "D:\pycharmproject\CLeVeR"
Start-Process "http://127.0.0.1:7860"
& "D:\anaconda3\envs\pytorch\python.exe" web_app.py
