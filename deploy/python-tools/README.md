# 本机 WSL Python 工具服务

Windows 上的 INSRC 经 `http://127.0.0.1:8091` 访问 WSL Ubuntu 内的 coordinator；coordinator 使用独立 Python 3.11 环境，并通过本机 Docker 启动隔离 worker。该服务只实现 `code_interpreter` 与 `zoom`，不是搜索服务。本说明提供可复核的本地构建、启动与隔离验收步骤。

## 发布 wheel 与锁定依赖

先完成项目检查。在 Windows PowerShell 的项目根目录执行；输出目录须是新的，避免混入旧包：

```powershell
$releaseOutput = '.tmp/python-tools-package-v1'
if (Test-Path -LiteralPath $releaseOutput) { throw 'Use a new package output directory' }
.\.venv\Scripts\uv.exe build --offline --no-build-isolation --wheel --out-dir $releaseOutput
if ($LASTEXITCODE -ne 0) { throw 'Wheel build failed' }
.\.venv\Scripts\uv.exe export --locked --no-dev --no-emit-project --format requirements.txt --output-file "$releaseOutput/runtime-requirements.txt"
if ($LASTEXITCODE -ne 0) { throw 'Dependency export failed' }
```

coordinator 从这份 wheel 安装，不依赖 editable checkout 或 XSkill 目录。导出的依赖来自当前 `uv.lock`，保留包哈希；以下 Linux 安装可能需要下载对应 Linux wheel。不要用 Windows venv 替代 Linux venv。

## 准备最小镜像构建目录

以下命令在同一个 WSL Bash 会话执行。假定已配置 Docker，并已安装带 `venv` 的 Python 3.11；这里不修改系统 Docker、代理或用户权限。示例工作区设为 `/opt/insrc-tool-service`，请将 `project` 替换为实际的仓库挂载路径。重复部署使用新的 release、runtime、state 和 deployment ID，不覆盖已有部署。

```bash
set -euo pipefail
umask 077
project=/path/to/INSRC
deployment_root=/opt/insrc-tool-service
release_name=python-tools-v1
deployment_id=insrc-python-tools-local-v1
release="$deployment_root/releases/$release_name"
venv="$deployment_root/runtime/$release_name"
state_dir="$deployment_root/state/$release_name"
server_config="$deployment_root/configs/$release_name.json"
test ! -e "$release"
test ! -e "$venv"
test ! -e "$state_dir"
test ! -e "$server_config"
install -d -m 700 "$release/build/deploy/python-tools" "$release/build/src/insrc/tool_server"
install -d -m 700 "$deployment_root/configs" "$deployment_root/runtime" \
  "$deployment_root/state" "$deployment_root/logs" "$deployment_root/evidence"
install -m 644 "$project/deploy/python-tools/Dockerfile" "$release/build/Dockerfile"
install -m 644 "$project/deploy/python-tools/requirements.txt" \
  "$release/build/deploy/python-tools/requirements.txt"
install -m 644 "$project/src/insrc/tool_server/worker.py" \
  "$release/build/src/insrc/tool_server/worker.py"
find "$release/build" -type f -printf '%P\n' | sort
```

输出只能是 `Dockerfile`、`deploy/python-tools/requirements.txt` 和 `src/insrc/tool_server/worker.py` 三个文件。**不得把整个项目仓库作为 Docker build context**；本地模型配置、密钥、数据和 Git 历史无需进入镜像构建器。

替换下面基础镜像占位值为已核验的 `python:3.11-slim@sha256:<64位摘要>`，保留完整 digest，不使用浮动 tag 作为发布依据。构建只接收上述最小目录：

```bash
base_image='python:3.11-slim@sha256:REPLACE_WITH_VERIFIED_64_HEX_DIGEST'
[[ "$base_image" =~ ^python:3\.11-slim@sha256:[0-9a-f]{64}$ ]]
printf '%s\n' "$base_image" > "$release/base-image.txt"
docker build --build-arg "PYTHON_IMAGE=$base_image" \
  --tag "insrc-python-tools:$release_name" "$release/build"
docker image inspect --format '{{.Id}}' "insrc-python-tools:$release_name" \
  > "$release/image-id.txt"
```

`requirements.txt` 固定 worker 的直接包版本，最终不可变 image ID 固定实际构建内容；直接版本清单本身不等于所有传递依赖均已哈希锁定。发布证据同时保存基础 digest、最终 image ID、worker/依赖文件摘要与镜像内实际包清单。

## 安装 coordinator 与新建配置

继续在同一 WSL 会话执行。若机器的 Python 3.11 命令不是 `python3.11`，将其替换为实际解释器绝对路径；不得更改系统 Python 链接。

```bash
install -m 600 "$project/.tmp/python-tools-package-v1/runtime-requirements.txt" \
  "$release/runtime-requirements.txt"
install -m 600 "$project/.tmp/python-tools-package-v1/insrc-0.1.0.dev0-py3-none-any.whl" \
  "$release/insrc-0.1.0.dev0-py3-none-any.whl"
python3.11 -m venv "$venv"
"$venv/bin/python" -m pip install --require-hashes --only-binary=:all: \
  -r "$release/runtime-requirements.txt"
"$venv/bin/python" -m pip install --no-deps "$release/insrc-0.1.0.dev0-py3-none-any.whl"
"$venv/bin/python" -I -m insrc --version
"$venv/bin/python" - "$project/deploy/python-tools/server.example.json" \
  "$server_config" "$release/image-id.txt" "$state_dir" "$deployment_id" <<'PY'
import json
import re
import sys
from pathlib import Path

template, destination, image_file, state_dir, deployment_id = sys.argv[1:]
document = json.loads(Path(template).read_text(encoding="utf-8"))
image_id = Path(image_file).read_text(encoding="ascii").strip()
if re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is None:
    raise SystemExit("Invalid local image ID")
document.update(image_id=image_id, state_dir=state_dir, deployment_id=deployment_id)
with Path(destination).open("x", encoding="utf-8") as stream:
    json.dump(document, stream, indent=2)
    stream.write("\n")
PY
```

[server.example.json](server.example.json) 为新部署选择 `confirmed-reset/v1`、`per_tool`、4 个 session、每次执行 120 秒、容器绝对寿命 1800 秒、1 CPU、每进程累计 CPU 120 秒、2048 MiB 内存和 32 PID。两个工具各有独立持久 Python 变量，同一 run 的两个工具会占用两个 session。绝对寿命不会因成功返回或新请求续期。未指定 `session_recovery` 的旧配置仍使用 `strict`。

state 目录保存执行 receipt 和部署策略。镜像、会话恢复策略或执行/资源限制改变时，使用新 state 与新 deployment ID，并同步 Windows actor 配置；不得删除或编辑旧 state 中的 policy 来绕过配置冲突。已知终态 receipt 不变；未知 receipt 只能在获得停止证据后解析为失败，不能重新执行原请求。

`confirmed-reset/v1` 在工具超时/会话退出后先删除隔离容器，并通过 Docker daemon 查询确认该精确名称不存在，才返回已知失败。反馈说明变量和临时文件已丢失，下一条新工具调用重建会话，只重载原图和已保存图像 artifact。重启同样先清空并核对本部署范围；遗留未知执行随后可查询为已停止失败。此前成功的旧会话会先返回一次重置通知，该次新代码不执行，再由模型生成新调用。`strict` 保留原来的 unknown 阻断语义。

无法确认删除、daemon 不可达或客户端只看到网络超时时仍可能是 unknown，不能根据客户端超时推断服务端停止。actor 的工具 timeout 建议至少比 execution_seconds 多 30 秒，给删除/核对/收据落盘留出余量；已超时的客户端需走已有 receipt query/recover 流程。此策略不保证宿主中断时立即恢复，也不重放旧 Python 以伪造内存状态。

新镜像的源图输入上限为单图及单请求合计 16 MiB、会话累计加载 80 MP（相同 artifact 重传不重复计数）。原图保持原字节；模型展示派生与工具原像素分别记录。输出仍限 16 MP、每张 2 MiB、每次最多 8 张/8 MiB。大图建议至少 2 GiB worker 内存，图像转换或模型代码仍可能超出配额；资源上限不会自动扩张。更新 worker 必须重建不可变镜像，不能仅更新 Windows actor。

## 凭据、启动与验收

工具服务使用独立的 `INSRC_TOOLS_API_KEY`，至少 32 个随机 ASCII 字符；不要共用模型/provider 密钥。WSL coordinator 和 Windows actor 分别在进程环境中设置同一个工具 token，不把值写进 JSON、命令行参数、仓库或日志。以下示例从终端隐藏读取已有的独立 token，并以前台方式启动：

```bash
IFS= read -r -s -p 'Independent tool token (at least 32 URL-safe characters): ' INSRC_TOOLS_API_KEY
printf '\n'
[[ "$INSRC_TOOLS_API_KEY" =~ ^[A-Za-z0-9_-]{32,}$ ]]
export INSRC_TOOLS_API_KEY
service_exit=0
"$venv/bin/python" -I -m insrc.tool_server --config "$server_config" || service_exit=$?
unset INSRC_TOOLS_API_KEY
test "$service_exit" -eq 0
```

按 Ctrl+C 停止前台服务。coordinator 必须有 Docker socket 权限；模型、actor 和 worker 不获得 socket 或 Docker 管理权限。worker 无网络、无宿主目录挂载、无模型凭据，以非 root 运行，根文件系统只读，仅有受限 tmpfs。机器上的 Docker 管理员仍属于受信任部署边界。

Windows actor 设置同一 `deployment_id`、工具密钥环境变量名、loopback URL 与 HTTP 许可。先参照项目的 `scripts/verify_python_tools.py --help` 配置并执行独立验收，再启用 `sandbox_attested`；不要把模板或启动日志当作隔离验收。记录两个工具的变量持久性、跨工具变量分离、原图/历史图像往返、超时、重启后的 receipt 查询、孤儿清理及剩余容器情况，然后运行[固定 benchmark 小批](../../configs/benchmarks/README.md)。

worker 与模型 Python 位于同一容器进程：格式正确的返回、request token 和成功状态都不能证明模型代码已停止或输出真实。宿主 deadline、不可续期绝对寿命、资源限制与容器清理约束残留执行；寿命到期或状态失联后，只有已确认清理且已给出重置观察，才允许后续新调用建立新 session。模型输出始终按不可信数据处理。

## 与 XSkill 的可见行为及差异

原图依照底本输入顺序命名：第 1 张 `original_image`，第 2 张 `original_image_1`，第 3 张 `original_image_2`；code 输出为 `tool_image_1` 起，zoom 输出为 `observation_1` 起。alias 按图像产出工具分配，复传不会重新编号；原始 artifact UUID 也可作为 `image_map` key。默认 `per_tool` 不承诺两个工具共享变量。

worker 预置 `Image`、`np`、`plt`、`sympy`、`display` 和 `image_map`。镜像包含 Pillow、NumPy、Matplotlib、SymPy、SciPy、pandas、scikit-image、scikit-learn、OpenCV headless，准确版本见 [requirements.txt](requirements.txt)。相较底本依赖，Pillow 使用 INSRC 当前版本，OpenCV 使用 headless；没有 Jupyter/IPython、PyTorch/torchvision、qwen-vl-utils 或搜索网页栈。支持的显示/静态图片收集不等于完整 Jupyter kernel 行为，也不支持运行中联网装包。这个差异须保留在 benchmark 证据中；需要新增库时重新构建并发布新的不可变部署。
