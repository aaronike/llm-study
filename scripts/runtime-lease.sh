#!/usr/bin/env bash
# runtime-lease.sh —— 「运行时 owner」租约：把 GPU / 固定端口 / 有状态目录串行化。
#
# 为什么 worktree 不够：worktree 只隔离**文件**。这个仓库还有三样东西是全局唯一的——
#   * 16GB 显存（:8002 + :8003 已占 ~15.9GiB，再起一个必然 OOM）
#   * 固定端口（:8000 网关、:8010 评测、:8080 对话、:8001-8003 模型）
#   * 有状态目录（data/eval_runs/、docs/data/、data/logs/）
# 两个会话同时动这些，轻则端口冲突，重则跑一半的评测被顶掉、快照被覆盖。
#
# 租约文件放在 **git-common-dir**（即主仓库的 .git/）里，所以：
#   - 所有 worktree 共享同一份（放 data/ 里只会在各自 worktree 内可见，等于没用）；
#   - 不进版本库、不会被 git status 看到、不会被导出脚本当成数据。
#
# 用法：
#   bash scripts/runtime-lease.sh acquire [--label <说明>] [--ttl <秒>] [--allow-busy] [--force]
#   bash scripts/runtime-lease.sh renew
#   bash scripts/runtime-lease.sh release [--force]
#   bash scripts/runtime-lease.sh status
#   bash scripts/runtime-lease.sh guard        # 只在「我是 owner 且未过期」时 exit 0，适合脚本前置判断
#
# 默认 TTL 12 小时；过期后可被他人接管（不会因为进程退出就永远占着）。
set -uo pipefail

DEFAULT_TTL=43200
PORTS_CONSOLE="8000 8010 8080"
PORTS_MODEL="8001 8002 8003 8004"

die()  { printf '错误: %s\n' "$*" >&2; exit 1; }
info() { printf '%s\n' "$*"; }
warn() { printf '!  %s\n' "$*" >&2; }
head2() { printf '\n== %s ==\n' "$*"; }

usage() { sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; }

ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || die "当前目录不在 git 仓库里"
GC=$(git rev-parse --git-common-dir 2>/dev/null) || die "无法解析 git-common-dir"
GC_ABS=$(cd "$GC" 2>/dev/null && pwd) || GC_ABS="$GC"
PRIMARY=$(dirname "$GC_ABS")
LEASE="${RUNTIME_LEASE_FILE:-$GC_ABS/runtime-lease}"
BRANCH=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "-")
NOW=$(date +%s)

port_busy() { (echo > "/dev/tcp/127.0.0.1/$1") >/dev/null 2>&1; }
lease_get()  { [ -f "$LEASE" ] && sed -n "s/^$1=//p" "$LEASE" | head -1; }
lease_exists() { [ -f "$LEASE" ]; }
lease_epoch()  { local v; v=$(lease_get acquired_epoch); case "$v" in ''|*[!0-9]*) echo 0 ;; *) echo "$v" ;; esac; }
lease_ttl()    { local v; v=$(lease_get ttl_s);       case "$v" in ''|*[!0-9]*) echo "$DEFAULT_TTL" ;; *) echo "$v" ;; esac; }
lease_age()    { local e; e=$(lease_epoch); echo $(( NOW - e )); }
lease_expired(){ [ "$(lease_age)" -ge "$(lease_ttl)" ]; }
is_mine()      { [ "$(lease_get worktree)" = "$ROOT" ]; }

collect_busy() {
  local out="" p
  for p in $PORTS_CONSOLE $PORTS_MODEL; do
    port_busy "$p" && out="$out $p"
  done
  printf '%s' "${out# }"
}

describe_holder() {
  info "  会话:   $(lease_get session)"
  info "  说明:   $(lease_get label)"
  info "  worktree: $(lease_get worktree)"
  info "  分支:   $(lease_get branch)"
  info "  取得于: $(lease_get acquired_at)（已 $(lease_age)s，TTL $(lease_ttl)s）"
}

# ---------------------------------------------------------------- acquire
cmd_acquire() {
  local label="" ttl="$DEFAULT_TTL" allow_busy="" force=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --label) label="${2:-}"; shift 2 ;;
      --ttl)   ttl="${2:-}";   shift 2 ;;
      --allow-busy) allow_busy="1"; shift ;;
      --force) force="1"; shift ;;
      -h|--help) usage; exit 0 ;;
      *) die "未知参数: $1" ;;
    esac
  done
  case "$ttl" in ''|*[!0-9]*) die "--ttl 需要正整数秒" ;; esac

  head2 "检查现有租约"
  if lease_exists; then
    if is_mine; then
      info "  租约已属于本 worktree → 直接续期"
      write_lease "$label" "$ttl"
      report_ok "续期"
      return 0
    fi
    if lease_expired; then
      warn "  存在他人租约但已过期（$(lease_age)s ≥ TTL $(lease_ttl)s）→ 可接管"
      describe_holder
    elif [ -n "$force" ]; then
      warn "  存在有效的他人租约，--force 强制接管"
      describe_holder
    else
      warn "  已被占用（未过期）："
      describe_holder
      info ""
      info "  选项："
      info "    1) 等它过期，或让对方 release；"
      info "    2) 确认对方已停止服务后：bash $0 acquire --force"
      exit 1
    fi
  else
    info "  无租约"
  fi

  head2 "检查端口（GPU 与固定端口的代表）"
  local busy; busy=$(collect_busy)
  if [ -n "$busy" ]; then
    warn "  端口被占用:$busy"
    if [ -z "$allow_busy" ]; then
      info ""
      info "  说明：有服务/模型正在跑，说明运行时可能仍被上个会话使用。"
      info "  先停掉：bash scripts/stop-services.sh && bash scripts/stop-model.sh <name>"
      info "  确认要接管（例如你自己刚起的）：bash $0 acquire --allow-busy"
      exit 1
    fi
    warn "  已按 --allow-busy 继续"
  else
    info "  :8000 :8010 :8080 :8001-8003 全部空闲"
  fi

  write_lease "$label" "$ttl"
  report_ok "取得"
}

write_lease() {
  local label="$1" ttl="$2" session busy
  session="${SESSION_LABEL:-${DSH_SESSION_ID:-$(whoami)@$(hostname)-$$}}"
  [ -n "$label" ] || label="(未填写 —— 建议用 --label 写清这个会话在做什么)"
  busy=$(collect_busy)
  {
    echo "# llm-study 运行时租约（自动生成，勿手工编辑；释放用 runtime-lease.sh release）"
    echo "session=$session"
    echo "label=$label"
    echo "worktree=$ROOT"
    echo "branch=$BRANCH"
    echo "pid=$$"
    echo "host=$(hostname)"
    echo "acquired_at=$(date -Is)"
    echo "acquired_epoch=$NOW"
    echo "ttl_s=$ttl"
    echo "ports_busy_at_acquire=$busy"
  } > "$LEASE.tmp" && mv "$LEASE.tmp" "$LEASE"
}

report_ok() {
  head2 "$1成功"
  info "  租约文件: $LEASE"
  info "  worktree: $ROOT"
  info "  分支:     $BRANCH"
  info "  有效期:   $(lease_ttl)s（到期后他人可接管；用 renew 续期）"
  cat <<'EOF'

  作为运行时 owner，你负责这些，且只有你该做：
    bash scripts/start-services.sh            # :8000 / :8010 / :8080
    bash scripts/start-model.sh <name>        # :8001-8003（16GB 卡一次只能放一组）
    python3 deploy/export_static.py           # 刷新 docs/data 快照
    git push origin main                      # 单点推送
  收工：
    bash scripts/stop-services.sh
    bash scripts/runtime-lease.sh release
EOF
}

# ---------------------------------------------------------------- renew
cmd_renew() {
  lease_exists || die "没有租约可续"
  is_mine || die "租约不属于本 worktree（$(lease_get worktree)），不能续"
  NOW=$(date +%s)
  write_lease "$(lease_get label)" "$(lease_ttl)"
  info "已续期：$(lease_get acquired_at)，TTL $(lease_ttl)s"
}

# ---------------------------------------------------------------- release
cmd_release() {
  local force=""
  case "${1:-}" in --force) force="1" ;; -h|--help) usage; exit 0 ;; "") ;; *) die "未知参数: $1" ;; esac
  head2 "释放租约"
  if ! lease_exists; then
    info "  没有租约，无需释放"
    return 0
  fi
  if ! is_mine && [ -z "$force" ]; then
    warn "  租约不属于本 worktree："
    describe_holder
    die "确认要强行释放请加 --force"
  fi
  local busy; busy=$(collect_busy)
  [ -n "$busy" ] && warn "  注意：端口仍被占用:$busy —— 别忘了 stop-services.sh / stop-model.sh"
  rm -f "$LEASE" && info "  已删除 $LEASE"
}

# ---------------------------------------------------------------- status
cmd_status() {
  head2 "租约"
  if lease_exists; then
    describe_holder
    if lease_expired; then
      info "  状态:   已过期（可被接管）"
    elif is_mine; then
      info "  状态:   你持有（剩余 $(( $(lease_ttl) - $(lease_age) ))s）"
    else
      info "  状态:   他人持有（剩余 $(( $(lease_ttl) - $(lease_age) ))s）"
    fi
  else
    info "  无租约"
  fi

  head2 "端口"
  local busy; busy=$(collect_busy)
  if [ -n "$busy" ]; then info "  占用:$busy"; else info "  全部空闲"; fi

  head2 "本会话"
  info "  worktree: $ROOT"
  info "  分支:     $BRANCH"
  [ "$ROOT" = "$PRIMARY" ] && info "  角色:     primary" || info "  角色:     linked（primary = $PRIMARY）"

  head2 "建议"
  if lease_exists && is_mine && ! lease_expired; then
    info "  你是 owner：可以起服务/起模型/跑评测/刷快照/推送"
  elif lease_exists && ! lease_expired; then
    info "  不要动运行时；只在 worktree 内改代码，需要后端时找 owner 或回 primary"
  else
    info "  运行时空闲：要做运行时操作先 acquire"
  fi
}

cmd_guard() {
  if lease_exists && is_mine && ! lease_expired; then exit 0; fi
  if ! lease_exists; then
    printf '未取得运行时租约：先 bash scripts/runtime-lease.sh acquire\n' >&2
  elif lease_expired; then
    printf '租约已过期：重新 acquire\n' >&2
  else
    printf '运行时被其他 worktree 占用：%s\n' "$(lease_get worktree)" >&2
  fi
  exit 1
}

# ---------------------------------------------------------------- main
[ $# -gt 0 ] || { usage; exit 2; }
sub="$1"; shift
case "$sub" in
  acquire) cmd_acquire "$@" ;;
  renew)   cmd_renew "$@" ;;
  release) cmd_release "$@" ;;
  status)  cmd_status ;;
  guard)   cmd_guard ;;
  help|-h|--help) usage ;;
  *) die "未知子命令: $sub（可用 acquire / renew / release / status / guard）" ;;
esac
