#!/bin/sh
# Check the effective SSH alias first. Only --remote opens a session.
set -eu

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

usage() {
    printf '%s\n' 'Usage: check-ssh.sh ALIAS' \
        '       check-ssh.sh --remote ALIAS EXPECTED_HOST EXPECTED_USER PROVIDER' >&2
    exit 2
}

if [ "$#" -eq 5 ] && [ "$1" = --remote ]; then
    shift
elif [ "$#" -ne 1 ]; then
    usage
fi

# SSH passes its command to a remote shell. Accept names, never shell fragments.
for name do
    case "$name" in
        ''|-*|*[!a-zA-Z0-9._@-]*) usage ;;
    esac
done
alias_name=$1
case "$alias_name" in *@*) usage ;; esac
command -v sft >/dev/null || fail "Install the approved Okta sft client on this computer."
config=$(ssh -G "$alias_name") || fail "OpenSSH could not resolve the alias."
# Do not display the full proxy command or SSH configuration.
printf '%s\n' "$config" | awk '
    $1 == "hostname" || $1 == "user" { print $1, $2 }
    $1 == "proxycommand" {
        sub(/^[[:space:]]*proxycommand[[:space:]]+/, "")
        # Match the executable without evaluating the proxy command.
        found = /^(sft|[^[:space:]]*\/sft|"([^"]*\/)?sft"|\047([^\047]*\/)?sft\047)[[:space:]]+proxycommand([[:space:]]|$)/
    }
    END { exit !found }
' || fail "Expected sft proxycommand. Review the alias and the output of sft ssh-config."
echo "SSH configuration uses sft proxycommand."
if [ "$#" -eq 1 ]; then
    echo "Configuration only. Remote access has not been checked."
    exit 0
fi

status=0
ssh -T -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes \
    -o ClearAllForwardings=yes "$alias_name" "sh -s -- '$2' '$3' '$4'" <<'REMOTE' || status=$?
set -eu
host=$(hostname)
account=$(whoami)
if [ "$host" != "$1" ] && [ "${host%%.*}" != "$1" ]; then
    echo "Unexpected login node. Check your assigned host." >&2
    exit 1
fi
if [ "$account" != "$2" ]; then
    echo "Unexpected cluster account. Check the SSH user." >&2
    exit 1
fi
printf 'Verified %s on %s. Remote home is %s\n' "$account" "$host" "$HOME"
if ! sh -lc '
    path=$(command -v "$1") || exit 1
    case "$path" in /*) ;; *) exit 1 ;; esac
    [ -f "$path" ] && [ -x "$path" ] || exit 1
    printf "%s\n" "$path"
' check-provider "$3"; then
    echo "Cannot find $3 in the remote login shell. Check its installation and PATH." >&2
    exit 1
fi
echo "Provider command found. Verify sign-in inside T3 Desktop."
REMOTE
if [ "$status" -eq 255 ]; then
    echo "Batch SSH failed. Check your sft sign-in, SSH user and trusted host key." >&2
fi
exit "$status"
