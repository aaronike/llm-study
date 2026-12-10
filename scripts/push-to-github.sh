#!/usr/bin/env bash
# 把本仓库推送到 GitHub 并给出 Pages 配置清单。
#
# 为什么要有这个脚本：接手环境里没有 gh、没有 SSH key、也没有 credential helper，
# 推送认证只能在你自己的终端里完成（会提示输入 GitHub 用户名 + PAT/密码）。
#
# 用法（WSL 或 Git Bash 均可，仓库根目录）：
#   bash scripts/push-to-github.sh <github 用户名/仓库名>            # 例：aaronike/llm-study
#   bash scripts/push-to-github.sh <user/repo> --rewrite-author     # 顺便把 7 个提交的作者改成你的身份
#   bash scripts/push-to-github.sh <user/repo> --dry-run            # 只打印将执行的命令
#
# 前置：
#   1) 已经在 GitHub 上建好一个**空仓库**（不要勾 README / .gitignore / license，否则首推会冲突）；
#   2) 本机 git 身份已设置（见下方 IDENTITY 检查，可先改 git config user.name/email）；
#   3) 有一个有 repo 权限的 PAT（Settings → Developer settings → Personal access tokens），
#      当密码用。
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
ROOT=$(pwd)

TARGET="${1:-}"
shift || true
REWRITE_AUTHOR=0
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --rewrite-author) REWRITE_AUTHOR=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "未知参数：$arg（可用 --rewrite-author / --dry-run）" >&2; exit 2 ;;
  esac
done

if [ -z "$TARGET" ]; then
  echo "用法: bash scripts/push-to-github.sh <github用户名>/<仓库名> [--rewrite-author] [--dry-run]" >&2
  exit 2
fi
case "$TARGET" in
  */*) : ;;
  *) echo "目标必须写成 <用户名>/<仓库名>，例如 aaronike/llm-study" >&2; exit 2 ;;
esac
URL="https://github.com/${TARGET}.git"

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
run() {
  if [ "$DRY_RUN" -eq 1 ]; then echo "  [dry-run] $*"; else echo "  \$ $*"; "$@" || return 1; fi
}

step "0) 前置检查"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
echo "  仓库: $ROOT"
echo "  分支: $BRANCH（脚本只推送 main）"
if [ "$BRANCH" != "main" ]; then
  echo "  当前不在 main，请先 git switch main 再执行" >&2
  exit 1
fi

DIRTY=$(git status --porcelain)
if [ -n "$DIRTY" ]; then
  echo "  工作区不干净，先提交或 stash：" >&2
  echo "$DIRTY" >&2
  exit 1
fi
echo "  工作区干净 ✓"

NAME=$(git config user.name || true)
EMAIL=$(git config user.email || true)
if [ -z "$NAME" ] || [ -z "$EMAIL" ] || [ "$NAME" = "llm-study" ]; then
  echo "  !! git 身份仍是占位值（name='${NAME:-}', email='${EMAIL:-}'）" >&2
  echo "     先执行：" >&2
  echo "       git config user.name  \"你的名字\"" >&2
  echo "       git config user.email \"你的 GitHub 邮箱\"" >&2
  echo "     然后重跑本脚本（或加 --rewrite-author 把历史提交作者一并改掉）。" >&2
  exit 1
fi
echo "  git 身份: $NAME <$EMAIL> ✓"

step "1) 配置 remote origin"
if git remote get-url origin >/dev/null 2>&1; then
  CURRENT=$(git remote get-url origin)
  if [ "$CURRENT" = "$URL" ]; then
    echo "  已指向 $URL"
  else
    echo "  现有 origin=$CURRENT → 改为 $URL"
    run git remote set-url origin "$URL" || exit 1
  fi
else
  run git remote add origin "$URL" || exit 1
fi

if [ "$REWRITE_AUTHOR" -eq 1 ]; then
  step "2) 重写历史提交作者（首推前安全；推送后不要再做）"
  echo "  将把每个提交的 author/committer 改为 $NAME <$EMAIL>"
  if [ "$DRY_RUN" -eq 0 ]; then
    FILTER_BRANCH_SQUELCH_WARNING=1 git filter-branch -f --env-filter "
      export GIT_AUTHOR_NAME='$NAME'; export GIT_AUTHOR_EMAIL='$EMAIL'
      export GIT_COMMITTER_NAME='$NAME'; export GIT_COMMITTER_EMAIL='$EMAIL'
    " -- --all >/dev/null || { echo "  重写失败" >&2; exit 1; }
    rm -rf .git/refs/original
    git reflog expire --expire=now --all && git gc --prune=now -q
    echo "  已重写"; git log --format='  %h %an <%ae> %s' -5
  else
    echo "  [dry-run] git filter-branch --env-filter ...（重写全部提交作者）"
  fi
else
  step "2) 跳过历史作者重写（想要就加 --rewrite-author）"
  echo "  当前提交作者："
  git log --format='  %h %an <%ae> %s' -3
fi

step "3) 推送 main"
echo "  稍后会提示输入 GitHub 用户名与 PAT（当密码用）"
run git push -u origin main || {
  echo
  echo "  推送失败常见原因：" >&2
  echo "   - 仓库还没建：先在 GitHub 建一个空仓库 $TARGET" >&2
  echo "   - 认证失败：密码位置要填 PAT，不是账号密码" >&2
  echo "   - 远端非空：空仓库才能直接推，先删掉远端的 README 或改用 git pull --rebase" >&2
  exit 1
}

step "4) 接下来（只需在网页上点一次）"
cat <<EOF
  1. 打开 https://github.com/${TARGET}/settings/pages
  2. Build and deployment → Source 选 "GitHub Actions"（推荐）
     （工作流 .github/workflows/pages.yml 会先跑静态站自检，再发布 docs/）
  3. 等 Actions 里 "Deploy static site to GitHub Pages" 变绿，访问：
     https://$(echo "$TARGET" | cut -d/ -f1).github.io/$(echo "$TARGET" | cut -d/ -f2)/
  4. 验收重点：右上角徽标应显示 "◐ 静态快照"，评测页 13 行 × 3 模型矩阵有数据。
EOF

step "5) 本地自检（可选，推送前后都能跑）"
echo "  python3 scripts/tools/check_static_site.py"
echo "  python3 scripts/tools/test_official_mapping.py"
