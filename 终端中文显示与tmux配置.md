# Linux 终端中文显示异常与 tmux 配置指南

## 一、问题现象与原因

- **现象**：在终端或 `tmux` 中运行程序时，英文、数字和符号显示正常，但所有中文字符显示为连续的下划线 `_`（横线）。
- **原因**：Docker 容器或 Linux 环境默认的语言环境（locale）为 `POSIX` / `C`（仅支持 ASCII）。`tmux` 在非 UTF-8 环境下会将多字节中文字符判定为不可打印字符，从而统一替换为 `_`。

---

## 二、排查步骤

1. **查看当前编码环境**：
   ```bash
   locale
   ```
   若 `LANG`、`LC_ALL` 为空，且各项 `LC_*` 显示为 `"POSIX"` 或 `"C"`，说明未启用 UTF-8。

2. **查看系统已安装的编码**：
   ```bash
   locale -a
   ```
   确认列表中包含 `C.UTF-8` 或 `zh_CN.utf8`。

---

## 三、永久配置 UTF-8 中文支持

将环境变量写入 `~/.bashrc`（以通用性最好的 `C.UTF-8` 为例）：

```bash
echo 'export LANG=C.UTF-8' >> ~/.bashrc
echo 'export LC_ALL=C.UTF-8' >> ~/.bashrc
source ~/.bashrc
```

*(如果系统未安装任何 UTF-8 locale，Debian/Ubuntu 可先执行 `apt-get update && apt-get install -y locales && locale-gen C.UTF-8 zh_CN.UTF-8`。)*

配置完成后，可用以下命令验证：
```bash
echo "测试中文显示"
```

---

## 四、tmux 启用 UTF-8 与常用操作

`tmux` 服务端会沿用**首次启动时的环境变量**。如果 `tmux` 是在 `POSIX` 环境下启动的，仅在窗格内 `source ~/.bashrc` 不会立即生效，需要用 `-u` 参数强制启用 UTF-8：

### 1. UTF-8 相关启动与重连命令

| 命令 | 说明 |
| :--- | :--- |
| `tmux -u` | 强制以 UTF-8 模式新建 `tmux` 会话 |
| `tmux -u a` 或 `tmux -u attach` | 强制以 UTF-8 模式重新连接已有会话（`a` 是子命令 `attach` 的简写，不是 `-a`） |
| `tmux -u a -t <会话名或编号>` | 指定会话名或编号重连，例如 `tmux -u a -t 5` |

> **提示**：如果已在旧会话中，可先按 `Ctrl+b` 再按 `d` 脱离（detach）当前会话，再执行 `tmux -u a` 重新接入即可正常显示中文。

### 2. 常用 tmux 操作速查

- **查看所有会话**：`tmux ls`
- **新建命名会话**：`tmux -u new -s <会话名>`
- **脱离当前会话（后台保持运行）**：先按 `Ctrl+b`，松开后按 `d`
- **关闭所有 tmux 会话（会终止内部进程）**：`tmux kill-server`

---

## 五、补充检查

如果上述设置完成后仍显示乱码，请检查本地 SSH 客户端（如 Xshell、MobaXterm、VS Code 终端、Windows Terminal 等）的字符编码设置是否为 **UTF-8**。
