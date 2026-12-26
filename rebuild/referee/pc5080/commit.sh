#!/bin/sh
# commit.sh MESSAGE FILES...   (Chad's authorship, for this commit only; no global git settings changed)
m="$1"; shift
export GIT_AUTHOR_NAME=ehti-chad GIT_AUTHOR_EMAIL=chad@ehti.ca GIT_COMMITTER_NAME=ehti-chad GIT_COMMITTER_EMAIL=chad@ehti.ca
git add -- "$@" && git commit -q -m "$m" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" -- "$@" && git log -1 --format='%h %an <%ae> | %cn | %s'
