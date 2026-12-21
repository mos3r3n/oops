#!/bin/bash
# compare_files.sh [-t <tolerance>] <prefix A> <prefix B> <suffix> <member> ...: the files
# <prefix A>.<member><suffix> and <prefix B>.<member><suffix> must be identical, or with -t
# have the same words and numbers that differ by at most <tolerance> x (1 + |value|).
tol=""
if [ "$1" = "-t" ]; then tol=$2; shift 2; fi
a=$1; b=$2; suffix=$3; shift 3
for m in "$@"; do
  fa="$a.$m$suffix"; fb="$b.$m$suffix"
  if [ -z "$tol" ]; then
    cmp "$fa" "$fb" || exit 1
  else
    paste -d' ' <(tr -s ' \t' '\n\n' < "$fa" | sed '/^$/d') \
                <(tr -s ' \t' '\n\n' < "$fb" | sed '/^$/d') | \
    awk -v tol="$tol" -v f="$fa" '
      NF != 2 {print "different lengths: " f; bad = 1; exit}
      {
        if ($1 ~ /^[-+]?[0-9.]+([eE][-+]?[0-9]+)?$/ && $2 ~ /^[-+]?[0-9.]+([eE][-+]?[0-9]+)?$/) {
          d = $1 - $2; if (d < 0) d = -d; s = $1; if (s < 0) s = -s
          if (d > tol * (1 + s)) {print f ": " $1 " vs " $2; bad = 1}
          if (d > dmax) dmax = d
        } else if ($1 != $2) {print f ": " $1 " vs " $2; bad = 1}
      }
      END {if (!bad) print f ": largest difference " dmax; exit bad}' || exit 1
  fi
done
echo "match: $a.*$suffix and $b.*$suffix, members $*"
