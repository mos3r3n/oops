#!/bin/bash
# compare_files.sh <prefix A> <prefix B> <suffix> <member> ...: the files
# <prefix A>.<member><suffix> and <prefix B>.<member><suffix> must be identical.
a=$1; b=$2; suffix=$3; shift 3
for m in "$@"; do
  cmp "$a.$m$suffix" "$b.$m$suffix" || exit 1
done
echo "identical: $a.*$suffix and $b.*$suffix, members $*"
