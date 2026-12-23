# VS Code 远程连接 Google Colab 使用指南

> 本指南总结如何在本地 **VS Code（含 WSL2 环境）** 中使用官方 **`Google Colab`** 插件连接云端 GPU 运行代码，涵盖插件配置、GPU 选型、Server 清理、卡死重载（Reload）、远程终端调用以及常见踩坑排查。

---

## 一、安装并连接 Google Colab 插件

### 1. 安装官方插件
1. 打开 VS Code，按 `Ctrl + Shift + X` 打开扩展商店。
2. 搜索 **`Google Colab`**，认准发布者为 **`Google`**，点击安装。

### 2. 首次连接内核
1. 在工作区打开或新建一个 `.ipynb` 文件。
2. 点击 Notebook 右上角的 **`Select Kernel`（选择内核）** → 选择 **`Colab`**。
3. 弹窗提示登录时，使用浏览器登录你的 Google 账号并完成授权。

### 3. `Auto Connect` 与 `New Colab Server` 的区别
- **`Auto Connect`**：一键自动连接默认实例（通常是 **CPU**）或最近一次活跃的服务器。**不推荐在需要 GPU 时直接使用**。
- **`New Colab Server`**：通过向导手动指定硬件类型（CPU / GPU / TPU）和具体显卡型号，**跑深度学习与模型微调推荐用这个**。

---

## 二、如何选择合适的 GPU 服务器

### 1. 创建 GPU Server 步骤
1. 点击 Notebook 右上角内核名称 → **`Select Another Kernel...`** → **`Colab`**。
2. 选择 **`New Colab Server`**，按提示依次选择：
   - **Variant（计算类型）**：选 **`GPU`**
   - **Accelerator（显卡型号）**：按任务和账号额度选择（见下表）
   - **Runtime Version（运行时版本）**：选 **`Latest`**
   - **Server Alias（服务器别名）**：起一个带显卡标识的名字（如 `colab-t4-gpu`、`colab-a100`），方便后续辨认和复用。

### 2. 常见 GPU 选型参考

| 显卡型号 | 显存 | 权限要求 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **T4** | 16 GB | 免费版 / 付费版 | 日常学习、小模型推理、3B 以下模型微调、7B 模型 **QLoRA（4-bit）** 练手 |
| **L4** | 24 GB | Colab Pro / 计算单元 | 7B/8B 模型常规 LoRA 微调与推理，性价比高 |
| **A100** | 40 GB / 80 GB | Colab Pro / Pro+ | 7B~14B+ 高速微调、较大 Batch Size、vLLM 并发测试 |

### 3. 验证 GPU 是否真正挂载成功
连上之后，先运行下面两段检查代码：

```python
!nvidia-smi
```

如果报 `/bin/bash: line 1: nvidia-smi: command not found`，说明当前连的是 **Colab CPU 实例** 或 **本地 WSL2 内核**，用以下 4 行代码即可一眼定位：

```python
import os
print("当前目录:", os.getcwd())
print("是否在 Colab 上:", os.path.exists("/content"))
try:
    import torch
    print("CUDA 是否可用:", torch.cuda.is_available())
except ImportError:
    print("未安装 PyTorch")
```

- `是否在 Colab 上: False` → 当前连的是本地 Python 内核，需右上角切回 Colab Server。
- `是否在 Colab 上: True` 且 `CUDA 是否可用: False` → 连的是 Colab 的 **CPU 服务器**，需按上面步骤切换/新建 **GPU Server**。

---

## 三、如何 Remove（移除/释放）Server 实例

Colab 对同一个账号同时开启的后台虚拟机数量有上限。频繁新建实例或网页端开着没关，会触发 **Too many servers / Too many sessions** 报错，按以下两种方式清理：

### 方式 1：在 VS Code 内移除 Server（快捷）
1. 按 **`Ctrl + Shift + P`** 打开命令面板。
2. 输入并执行 **`Colab: Remove Server`**。
3. 在弹出的列表中选择不再使用的旧 Server（如多余的 CPU Server），确认移除。

### 方式 2：去 Colab 网页端彻底终止所有后台会话（最彻底）
由于浏览器打开的 Colab 和 VS Code 插件共用同一个账号的并发额度，有时 VS Code 里看不到网页端残留的“幽灵会话”：
1. 浏览器打开 [Google Colab](https://colab.research.google.com/)（随便打开一个 Notebook）。
2. 点击顶部菜单 **`代码执行程序`（Runtime）** → **`管理会话`（Manage sessions）**。
3. 将不需要的活跃会话全部点击 **终止（Terminate / 垃圾桶图标）**。

> **省配额小技巧**：
> - 同一个项目打开多个 `.ipynb` 时，**不要每次都点 `New Colab Server`**，直接复用已经建好的那个 GPU Server 名字。
> - 训练结束后养成习惯执行 `Colab: Remove Server` 释放 GPU，避免白白消耗算力配额。

### 常用 Colab 插件命令速查（`Ctrl + Shift + P`）

| 命令 | 作用 |
| :--- | :--- |
| `Colab: Auto Connect` | 快速连接默认或最近一次的 Colab 服务器 |
| `Colab: Remove Server` | 断开并移除指定的 Colab Server |
| `Colab: Mount Google Drive to Server...` | 自动插入挂载 Google Drive 的代码（持久化权重/数据） |
| `Colab: Sign Out` | 退出当前 Google 账号授权（连接异常时可退出重登） |

---

## 四、点击运行没反应 / 内核卡死如何 Reload 与排查

在删除旧 Server、刚切换 GPU Server 或网络短暂波动后，VS Code 的 Jupyter 扩展容易残留“僵尸连接”，表现为：**点运行后旧输出被清空，按钮一直转圈无任何返回**。

### 标准恢复步骤（由轻到重）
1. **重启当前内核**：点击 Notebook 顶部工具栏的 **`Interrupt`（中断）** 或 **`Restart`（重启）**。
2. **重载 VS Code 窗口（最有效）**：
   - 按 **`Ctrl + Shift + P`** → 输入并执行 **`Developer: Reload Window`**。
   - 窗口重载完成后，重新点击右上角 **`Select Kernel`** → **`Colab`** → 显式选择你的 GPU Server 名称，再跑 `!nvidia-smi` 测试。
3. **重置登录状态**：若仍连不上，执行 `Ctrl + Shift + P` → **`Colab: Sign Out`**，再重新连接并授权 Google 账号。

### WSL2 环境特别排查项
- **检查右下角弹窗**：VS Code 右下角通知栏可能弹出了 Google 授权确认，未点击会一直阻塞。
- **代理问题**：如果访问 Google 需要代理，仅开启 Windows 普通系统代理时，WSL2 中的插件进程可能走不到代理，建议开启代理软件的 **TUN 模式**。
- **查看插件底层日志**：按 **`Ctrl + Shift + U`** 打开底部 **输出（Output）** 面板，在右上角下拉框切换查看 **`Colab`** 和 **`Jupyter`** 的最新日志，即可直接看到是网络超时、认证失败还是 GPU 配额不足。

---

## 五、实用技巧与常见踩坑

### 1. 文件与依赖装在哪里？如何防止数据丢失？
- 连上 Colab 后，Notebook 中执行的 `!git clone`、`!pip install` **全部下载并安装在 Colab 云端（`/content` 目录）**，不会占用本地电脑/WSL2 的磁盘和环境。
- **注意**：Colab 云端磁盘是**临时存储**，一旦移除 Server 或会话超时断开，`/content` 下的代码与训练权重都会清空。重要模型权重建议先挂载 Google Drive 保存：
  ```python
  from google.colab import drive
  drive.mount('/content/drive')
  # 例如把训练输出目录设为 /content/drive/MyDrive/lora_saves
  ```
- **防重复 clone 写法**（避免反复运行安装格导致目录套娃）：
  ```python
  %cd /content
  ![ -d LlamaFactory ] || git clone --depth 1 https://github.com/hiyouga/LlamaFactory.git
  %cd LlamaFactory
  !pip install -e .
  !pip install -r requirements/metrics.txt
  ```

### 2. 单元格魔法命令（`%%capture` / `%%bash`）报错
- 以**两个百分号 `%%`** 开头的单元格魔法命令，**必须写在单元格的第 1 行**，前面不能有任何注释（包括 `# @title`）或空行，否则会报：
  `UsageError: Line magic function '%%capture' not found.`
- 正确写法：把 `%%capture` 放在第一行，或者直接删掉 `%%capture`（安装依赖时建议删掉，方便实时看到进度和报错）。

### 3. 如何快速打开 Colab 远程交互终端？
官方 `Google Colab` 插件只接管 `.ipynb` 内核，VS Code 底部终端默认仍是**本地 WSL2 终端**。需要交互式云端终端（如跑 `nvitop -m auto`、交互对话或起本地 API 服务联调）时，有三种方式：

1. **Colab 网页版原生终端（最稳，Pro/Pro+ 专享）**
   - 直接在浏览器打开 Colab，点击左下角 **`>_`** 图标即可使用原生多标签终端。
2. **Notebook 内嵌终端 `colab-xterm`（免费版可用）**
   ```python
   !pip install -q colab-xterm
   %load_ext colabxterm
   ```
   新建单元格运行 `%xterm` 即可弹出交互终端（在 Colab 网页端体验最好）。
3. **VS Code 完整远程服务器 + 多终端（`Remote - Tunnels`）**
   - 在已连上 GPU 的 Notebook 单元格中运行以下 3 行：
     ```python
     !curl -Lk 'https://code.visualstudio.com/sha/download?build=stable&os=cli-linux-x64' --output vscode_cli.tar.gz
     !tar -xf vscode_cli.tar.gz
     !./code tunnel --accept-server-license-terms --name colab-gpu
     ```
   - 按日志提示完成 GitHub/微软授权（保持该单元格运行）。
   - 在本地新开一个 VS Code 窗口，安装 **`Remote - Tunnels`** 插件 → `Ctrl + Shift + P` → **`Remote-Tunnels: Connect to Tunnel...`** → 选 `colab-gpu`。
   - 连上后在该窗口按 ``Ctrl + ` `` 打开的就是真正的 Colab 远程终端，支持同时开多个终端互访本地端口（如 `127.0.0.1:8000`）。
