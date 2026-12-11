#!/usr/bin/env bash
# wt.sh —— 多会话并行开发的 git worktree 助手。
#
# 背景：同一个目录开多个会话时，最危险的不是分支，而是**共享工作区和共享 index**：
#   - A 会话读到的文件可能正被 B 改写（实测遇到过 gateway.py 在 2 分钟内变大 900 字节）；
#   - A 的 `git add -A` 会把 B 未提交的半成品一起提交。
# worktree 给每个会话一份独立检出，但仍共享同一个 .git（分支/远端/推送是全局的）。
#
# 用法（仓库根目录，或任意 worktree 内）：
#   bash scripts/wt.sh add <名称> [--branch <分支>] [--from <ref>]   # 建 worktree，默认分支 feat/<名称>
#   bash scripts/wt.sh list                                          # 列出所有 worktree + 脏净 + 租约持有者
#   bash scripts/wt.sh rm  <名称> [--force] [--delete-branch]         # 删除 worktree
#   bash scripts/wt.sh path <名称>                                    # 只打印路径（用于 cd）
#   bash scripts/wt.sh help
#
# worktree 目录统一放在仓库的**同级**目录：<仓库父目录>/wt-<名称>
#   （不要放进仓库内部，否则会被页面/导出脚本/自检当成项目文件扫到）
set -uo pipefail

die()  { printf '错误: %s\n' "$*" >&2; exit 1; }
info() { printf '%s\n' "$*"; }
warn() { printf '!  %s\n' "$*" >&2; }
head2() { printf '\n== %s ==\n' "$*"; }

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; }

# ---------------------------------------------------------------- 定位
ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || die "当前目录不在 git 仓库里（先 cd 到仓库或某个 worktree）"
GC=$(git rev-parse --git-common-dir 2>/dev/null) || die "无法解析 git-common-dir"
GC_ABS=$(cd "$GC" 2>/dev/null && pwd) || GC_ABS="$GC"
# 主 worktree = git-common-dir（即 .git）的父目录
PRIMARY=$(dirname "$GC_ABS")
PARENT=$(dirname "$PRIMARY")
WT_PREFIX="$PARENT/wt-"
LEASE="$GC_ABS/runtime-lease"

# 端口即「运行时资源」，worktree 无法隔离，只能靠租约串行化
PORTS_CONSOLE="8000 8010 8080"
PORTS_MODEL="8001 8002 8003"

port_busy() { (echo > "/dev/tcp/127.0.0.1/$1") >/dev/null 2>&1; }

lease_holder() {
  [ -f "$LEASE" ] || return 1
  ( . "$LEASE" 2>/dev/null; printf '%s [%s] %s\n' "${session:-?}" "${branch:-?}" "${worktree:-?}" )
}

# 解析 `git worktree list --porcelain` → 每行 "路径<TAB>分支<TAB>HEAD"
worktree_rows() {
  git -C "$PRIMARY" worktree list --porcelain | awk '
    /^worktree /{p=substr($0,10); b="(detached)"; h=""}
    /^HEAD /{h=substr($0,6)}
    /^branch /{b=substr($0,8); sub("refs/heads/","",b)}
    /^$/{printf "%s\t%s\t%s\n", p, b, substr(h,1,7); p="";b="";h=""}
    END{if(p!="")printf "%s\t%s\t%s\n", p, b, substr(h,1,7)}
  '
}

# ---------------------------------------------------------------- add
cmd_add() {
  local name="" branch="" from=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --branch) branch="${2:-}"; [ -n "$branch" ] || die "--branch 需要参数"; shift 2 ;;
      --from)   from="${2:-}";   [ -n "$from" ]   || die "--from 需要参数";   shift 2 ;;
      -h|--help) usage; exit 0 ;;
      -*) die "未知参数: $1" ;;
      *)  [ -z "$name" ] || die "只接受一个名称参数"; name="$1"; shift ;;
    esac
  done
  [ -n "$name" ] || die "用法: wt.sh add <名称> [--branch <分支>] [--from <ref>]"
  case "$name" in
    *[!A-Za-z0-9._-]*) die "名称只能用字母、数字、. _ -（收到: $name）" ;;
  esac
  [ -n "$branch" ] || branch="feat/$name"
  local dir="${WT_PREFIX}${name}"
  [ -e "$dir" ] && die "目录已存在: $dir"

  head2 "创建 worktree"
  info "  路径: $dir"
  info "  分支: $branch"
  if git -C "$PRIMARY" show-ref --verify --quiet "refs/heads/$branch"; then
    warn "分支 $branch 已存在 → 直接检出（不会新建）"
    git -C "$PRIMARY" worktree add "$dir" "$branch" || die "git worktree add 失败"
  else
    local start="${from:-HEAD}"
    info "  起点: $start"
    git -C "$PRIMARY" worktree add "$dir" -b "$branch" "$start" || die "git worktree add 失败"
  fi

  head2 "这个会话能做什么"
  cat <<EOF
  可以：改代码 / 页面 / 脚本 / 文档，跑本会话的静态预览与本地校验
  不要：起服务（:8000 :8010 :8080）、起模型（:8001-8003）、跑评测、刷新 docs/data、git push
        这些属于「运行时 owner」。需要时先执行：
          bash scripts/runtime-lease.sh acquire
EOF

  head2 "下一步"
  cat <<EOF
  cd "$dir"
  # 页面预览（静态模式，不占 GPU / 不抢端口）：
  cd docs && python3 -m http.server 8123     # 然后开 http://localhost:8123/study.html
  # 提交前自检：
  python3 scripts/tools/check_static_site.py
  # 改完回主 worktree 合并：
  cd "$PRIMARY" && git merge --no-ff $branch
EOF
}

# ---------------------------------------------------------------- list
cmd_list() {
  head2 "worktree（primary = $PRIMARY）"
  printf '  %-8s %-24s %-7s %s\n' 角色 分支 状态 路径
  local p b h role st
  while IFS=$'\t' read -r p b h; do
    [ -n "$p" ] || continue
    if [ "$p" = "$PRIMARY" ]; then role="primary"; else role="linked"; fi
    if [ -n "$(git -C "$p" status --porcelain 2>/dev/null | head -1)" ]; then st="dirty"; else st="clean"; fi
    printf '  %-8s %-24s %-7s %s\n' "$role" "$b" "$st" "$p"
  done < <(worktree_rows)

  head2 "运行时租约"
  local h2
  if h2=$(lease_holder); then
    info "  持有者: $h2"
    info "  文件:   $LEASE"
  else
    info "  （无租约）谁都可以抢；抢之前先确认端口空闲"
  fi

  head2 "端口"
  local busy="" p2
  for p2 in $PORTS_CONSOLE $PORTS_MODEL; do
    port_busy "$p2" && busy="$busy $p2"
  done
  if [ -n "$busy" ]; then info "  占用:$busy"; else info "  全部空闲（:8000 :8010 :8080 :8001-8003）"; fi

  head2 "本地 vs 远端"
  local ahead behind
  if ahead=$(git -C "$PRIMARY" rev-list --count origin/main..main 2>/dev/null) \
     && behind=$(git -C "$PRIMARY" rev-list --count main..origin/main 2>/dev/null); then
    info "  领先 $ahead 个提交 / 落后 $behind 个提交"
    # 注意：这里不要写成 `[ ... ] && info ...`——条件为假时整条 && 返回 1，
    # 会成为 cmd_list 的最后一条命令，导致脚本退出码变成 1。
    if [ "$ahead" != "0" ]; then
      info "  → 有未推送提交，只有 owner 应该推"
    fi
  else
    info "  无法比较（origin 不可达或未配置）"
  fi
}

# ---------------------------------------------------------------- rm
cmd_rm() {
  local name="" force="" delbranch=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --force) force="--force" ;;
      --delete-branch) delbranch="1" ;;
      -h|--help) usage; exit 0 ;;
      -*) die "未知参数: $1" ;;
      *)  [ -z "$name" ] || die "只接受一个名称参数"; name="$1" ;;
    esac
    shift
  done
  [ -n "$name" ] || die "用法: wt.sh rm <名称> [--force] [--delete-branch]"
  local dir="${WT_PREFIX}${name}"
  [ -d "$dir" ] || die "worktree 目录不存在: $dir"
  local abs
  abs=$(cd "$dir" && pwd)
  [ "$abs" = "$PRIMARY" ] && die "拒绝删除 primary worktree（$PRIMARY）"

  if [ -z "$force" ] && [ -n "$(git -C "$abs" status --porcelain 2>/dev/null | head -1)" ]; then
    git -C "$abs" status --porcelain | sed 's/^/    /' >&2
    die "worktree 有未提交改动，先提交/丢弃，或加 --force"
  fi

  local branch
  branch=$(git -C "$PRIMARY" worktree list --porcelain | awk -v d="$abs" '
    /^worktree /{p=substr($0,10)}
    /^branch /{if(p==d){b=substr($0,8); sub("refs/heads/","",b); print b}}')

  git -C "$PRIMARY" worktree remove "$dir" ${force:-} || die "git worktree remove 失败（可加 --force）"
  info "已移除 worktree: $dir"

  # 清掉可能残留的元数据
  git -C "$PRIMARY" worktree prune

  if [ -n "$delbranch" ] && [ -n "$branch" ]; then
    if git -C "$PRIMARY" branch -d "$branch" 2>/dev/null; then
      info "已删除已合并分支: $branch"
    elif git -C "$PRIMARY" branch -D "$branch" 2>/dev/null; then
      warn "已强制删除未合并分支: $branch（提交仍在 reflog 里，可用 git reflog 找回）"
    else
      warn "分支 $branch 删除失败（可能不存在或已检出到别处）"
    fi
  elif [ -n "$branch" ]; then
    info "分支 $branch 保留（要删加 --delete-branch）"
  fi
}

# ---------------------------------------------------------------- path
cmd_path() {
  local name="${1:-}"
  [ -n "$name" ] || die "用法: wt.sh path <名称>"
  printf '%s\n' "${WT_PREFIX}${name}"
}

# ---------------------------------------------------------------- main
[ $# -gt 0 ] || { usage; exit 2; }
sub="$1"; shift
case "$sub" in
  add)  cmd_add "$@" ;;
  list|ls|status) cmd_list ;;
  rm|remove) cmd_rm "$@" ;;
  path) cmd_path "$@" ;;
  help|-h|--help) usage ;;
  *) die "未知子命令: $sub（可用 add / list / rm / path / help）" ;;
esac
