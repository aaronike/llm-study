#!/bin/bash
# 脚手架自测：scripts/wt.sh 与 scripts/runtime-lease.sh
#
# 会临时创建并删除 <仓库父目录>/wt-scaffold-selftest 这个 worktree 与分支 feat/scaffold-selftest，
# 并临时占用 127.0.0.1:8000 约 2 秒。只在本地跑，不进 CI。
#
# 用法（仓库根目录）：
#   bash scripts/tools/test_parallel_scaffold.sh      # 全部通过退出码 0
#
# 安全护栏：如果 sandbox 目录已存在（可能是别人的 worktree），直接拒绝运行，不会删任何东西。
set -uo pipefail

REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null) \
  || { echo "错误：不在 git 仓库里" >&2; exit 2; }
cd "$REPO" || exit 2
WT="$REPO/scripts/wt.sh"
LS="$REPO/scripts/runtime-lease.sh"
NAME=scaffold-selftest
BRANCH=feat/$NAME
SB="$(dirname "$REPO")/wt-$NAME"
LEASE="$(git rev-parse --git-common-dir)"
case "$LEASE" in /*) ;; *) LEASE="$REPO/$LEASE" ;; esac
LEASE="$LEASE/runtime-lease"

if [ -d "$SB" ]; then
  echo "错误：$SB 已存在，可能是别人的 worktree。请手动确认并处理后重跑。" >&2
  exit 2
fi

fails=0
ok()  { printf '  OK   %s\n' "$*"; }
bad() { printf '  FAIL %s\n' "$*"; fails=$((fails+1)); }
chk() { if [ "$2" = "$3" ]; then ok "$1 ($2)"; else bad "$1 → got=[$2] want=[$3]"; fi; }

cleanup() {
  bash "$WT" rm "$NAME" --force --delete-branch >/dev/null 2>&1
  bash "$LS" release --force >/dev/null 2>&1
  pkill -f 'http.server 8000' 2>/dev/null
}
trap cleanup EXIT

echo "########## 0. 既有门禁 ##########"
/opt/venv/bin/python scripts/tools/check_static_site.py >/dev/null 2>&1; chk "静态站自检" "$?" "0"
/opt/venv/bin/python scripts/tools/test_official_mapping.py >/dev/null 2>&1; chk "官方分口径回归" "$?" "0"

echo
echo "########## 1. 语法与退出码 ##########"
bash -n "$WT" && ok "wt.sh 语法" || bad "wt.sh 语法"
bash -n "$LS" && ok "lease 语法" || bad "lease 语法"
bash "$WT" list   >/dev/null 2>&1; chk "wt.sh list"   "$?" "0"
bash "$LS" status >/dev/null 2>&1; chk "lease status" "$?" "0"
bash "$LS" guard  >/dev/null 2>&1; chk "无租约 guard=1" "$?" "1"

echo
echo "########## 2. worktree 生命周期 ##########"
before=$(git worktree list | wc -l)
bash "$WT" add "$NAME" >/dev/null 2>&1;      chk "add" "$?" "0"
chk "目录已建" "$([ -d "$SB" ] && echo yes || echo no)" "yes"
chk "分支已建" "$(git show-ref --verify --quiet "refs/heads/$BRANCH" && echo yes || echo no)" "yes"
chk "worktree 数 +1" "$(git worktree list | wc -l)" "$((before + 1))"
(cd "$SB" && bash "$WT" list >/dev/null 2>&1); chk "linked 内 list" "$?" "0"
bash "$WT" add "$NAME" >/dev/null 2>&1;      chk "重名 add 被拒" "$?" "1"
bash "$WT" add 'bad name!' >/dev/null 2>&1;  chk "非法名被拒" "$?" "1"
bash "$WT" rm nosuchworktree >/dev/null 2>&1; chk "删不存在被拒" "$?" "1"
echo x >> "$SB/README.md"
bash "$WT" rm "$NAME" >/dev/null 2>&1;       chk "脏 worktree 被拒" "$?" "1"
git -C "$SB" checkout -- README.md 2>/dev/null

echo
echo "########## 3. 运行时租约 ##########"
bash "$LS" release --force >/dev/null 2>&1
bash "$LS" acquire --label selftest >/dev/null 2>&1; chk "acquire" "$?" "0"
chk "租约在 .git/" "$([ -f "$LEASE" ] && echo yes || echo no)" "yes"
chk "不进 git status" "$(git status --porcelain | grep -c '\.git/runtime-lease')" "0"
chk "owner guard=0" "$(bash "$LS" guard >/dev/null 2>&1; echo $?)" "0"
bash "$LS" acquire >/dev/null 2>&1;          chk "同 worktree 续期" "$?" "0"
(cd "$SB" && bash "$LS" acquire >/dev/null 2>&1); chk "他人 acquire 被拒" "$?" "1"
(cd "$SB" && bash "$LS" release >/dev/null 2>&1); chk "他人 release 被拒" "$?" "1"
sed -i 's/^acquired_epoch=.*/acquired_epoch=1/' "$LEASE"
(cd "$SB" && bash "$LS" acquire >/dev/null 2>&1); chk "过期可接管" "$?" "0"
s=$(date +%s); timeout 20 bash "$LS" acquire --force >/dev/null 2>&1; rc=$?
chk "--force 抢回（且不死循环）" "$rc" "0"
chk "--force 快速返回" "$([ $(( $(date +%s) - s )) -lt 20 ] && echo yes || echo no)" "yes"
python3 -m http.server 8000 --bind 127.0.0.1 >/dev/null 2>&1 & HP=$!; sleep 1.5
bash "$LS" release --force >/dev/null 2>&1
bash "$LS" acquire >/dev/null 2>&1;              chk "端口占用被拒" "$?" "1"
bash "$LS" acquire --allow-busy >/dev/null 2>&1; chk "--allow-busy 放行" "$?" "0"
kill $HP 2>/dev/null; wait $HP 2>/dev/null
bash "$LS" renew >/dev/null 2>&1;   chk "renew" "$?" "0"
bash "$LS" release >/dev/null 2>&1; chk "release" "$?" "0"
chk "租约已删" "$([ -f "$LEASE" ] && echo yes || echo no)" "no"
bash "$LS" release >/dev/null 2>&1; chk "空 release 安全" "$?" "0"

echo
echo "########## 4. 清理 ##########"
bash "$WT" rm "$NAME" --delete-branch >/dev/null 2>&1; chk "rm + 删分支" "$?" "0"
chk "worktree 数复原" "$(git worktree list | wc -l)" "$before"
chk "目录已删" "$([ -d "$SB" ] && echo yes || echo no)" "no"
chk "分支已删" "$(git show-ref --verify --quiet "refs/heads/$BRANCH" && echo yes || echo no)" "no"

echo
if [ "$fails" -gt 0 ]; then
  echo "结果: $fails 个失败"
  exit 1
fi
echo "结果: 全部通过"
