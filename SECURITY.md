# 本地配置与安全

## 余额提醒

仅在 AstrBot 管理界面填写密钥和通知会话。管理员命令的答复对所在会话可见，建议在私聊操作。请勿提交收款码、会话配置或冷却记录。

自定义余额接口与 derouter 地址应使用 HTTPS，本地 HTTP 仅支持回环 IP。请填写最终地址，插件不跟随重定向。预算探测每轮会发起一次可能计费的推理请求，新配置默认关闭，已有显式配置保留。HTTP 402 只显示通用提示，具体原因请到服务商控制台核对。

安装 requirements.txt 后，在 Python 3.11 及以上运行 `python -m unittest discover -s tests`。测试模拟 AstrBot 和接口响应。

## 提交前检查

在新副本中安装 Python 3 和 Gitleaks 8.30.1，检查已有钩子后可用 `git config --local core.hooksPath .githooks` 启用。钩子检查暂存路径并脱敏扫描暂存差异。启用后若缺少 Gitleaks 会阻止提交。会话、素材和其他个人数据仍需人工复核。
