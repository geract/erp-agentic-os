#!/bin/sh
# READMEs (and docs/*.md) of the gems the erp API depends on, at the version Gemfile.lock pins:
# corpus/ is gitignored and index.py indexes every *.md under it as kind "guide".
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
. "$HERE/.env" 2>/dev/null || true
ROOT="${ERP_ROOT:?set ERP_ROOT}"
GEMS="pundit devise devise-jwt devise-jwt-cookie2 rolify jsonapi-serializer ransack pagy audited money-rails discard strong_migrations rack-attack prawn combine_pdf mailgun-ruby rswag factory_bot_rails factory_bot"
for path in $(cd "$ROOT" && bundle list --paths); do
  gem="$(basename "$path")"
  name="${gem%-*}"
  case " $GEMS " in *" $name "*) ;; *) continue ;; esac
  dest="$HERE/corpus/gem-$gem"
  mkdir -p "$dest"
  [ -f "$path/README.md" ] && cp "$path/README.md" "$dest/"
  [ -d "$path/docs" ] && find "$path/docs" -name '*.md' -exec cp {} "$dest/" \;
  echo "$gem: $(ls "$dest" | wc -l | tr -d ' ') files"
done
