$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:OPENAI_API_KEY = "sk-636afa54519c35fd480a954fde934b1560161f3e763e5dd2be6589a08b26541e"

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  启动自动神经架构搜索 (Auto-NAS) 无限循环  " -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan

# 1. 自动创建历史版本备份文件
if (-not (Test-Path "history")) {
    New-Item -ItemType Directory -Path "history" | Out-Null
    Write-Host "[i] 已创建历史代码备份目录 history/" -ForegroundColor Blue
}

# 自动推断当前代数（支持断点续训）
$generation = 1
if (Test-Path "history") {
    $history_files = Get-ChildItem -Path "history" -Filter "train_gen*.py"
    if ($history_files) {
        $max_gen = 0
        foreach ($file in $history_files) {
            if ($file.Name -match "train_gen(\d+)\.py") {
                $num = [int]$matches[1]
                if ($num -gt $max_gen) { $max_gen = $num }
            }
        }
        if ($max_gen -gt 0) {
            $generation = $max_gen + 1
            Write-Host "[i] 检测到历史记录，自动从第 $generation 代继续演化！" -ForegroundColor Blue
        }
    }
}

while ($true) {
    Write-Host "`n[+] 开始执行第 $generation 代演化..." -ForegroundColor Green
    
    # 2. 核心功能：在模型开始胡编乱造前，先把当前完整的源码备份下来
    if (Test-Path "train.py") {
        Copy-Item -Path "train.py" -Destination "history\train_gen${generation}.py" -Force
    }
    
    # 呼叫大语言模型去修改 train.py
    Write-Host "   -> 正在连接 LLM 进行架构突变..." -ForegroundColor Yellow
    python run_agent.py
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "   -> [!] 架构突变失败，重新尝试..." -ForegroundColor Red
        Start-Sleep -Seconds 3
        continue
    }

    # 3. 核心功能：运行代码，并保存至 nas_scores.log
    Write-Host "   -> 正在沙盒中进行模型训练与评估..." -ForegroundColor Yellow
    
    Write-Output "`n[======= 第 $generation 代演化日志=======]" | Out-File -FilePath "nas_scores.log" -Append -Encoding utf8
    
    $global:ErrorActionPreference = "Continue"
    cmd /c "python -u train.py 2>&1" | Tee-Object -FilePath "nas_scores.log" -Append
    $global:ErrorActionPreference = "Stop"
    
    # 结语
    Write-Host "`n   -> 第 $generation 代完成！" -ForegroundColor Green
    Write-Host "   -> 当前代码已安全备份至: history\train_gen${generation}.py" -ForegroundColor Green
    Write-Host "   -> 训练成绩已保存至: nas_scores.log" -ForegroundColor Green
    
    # 4. 早停检测
    $global:ErrorActionPreference = "Continue"
    python check_early_stop.py
    if ($LASTEXITCODE -eq 2) {
        Write-Host "`n[!] 已触发早停机制，演化任务圆满结束！" -ForegroundColor Magenta
        break
    }
    $global:ErrorActionPreference = "Stop"
    
    $generation++
    
    # 设定休眠时间防止 API 速率受限
    Start-Sleep -Seconds 5
}
